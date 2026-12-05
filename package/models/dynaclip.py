"""DynaCLIP for temporal reasoning and cross-modal retrieval."""

from contextlib import nullcontext

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from package.losses.weighted_contrastive import LossAddition, T2VContraLoss, V2TContraLoss
from .apmoe import APMoE


class DynaCLIP(APMoE):
    """Extend the APMoE adapter with the DynaCLIP batch interface and contrastive loss."""

    def __init__(self, config, model):
        super().__init__(config, model)
        self.config = config
        self.no_reverse = config.get("no_reverse", False)
        self.alpha_same = config.get("alpha_same", 1.0)
        self.alpha_cross = config.get("alpha_cross", 1.0)
        self.beta = config.get("beta", 1.0)
        self.contrastive_lambda = config.contrastive_lambda
        self.train_pair_batch_size = config.get("train_pair_batch_size", 64)
        if self.train_pair_batch_size < 1:
            raise ValueError("train_pair_batch_size must be positive")

        self.batch_size = config.get("batch_size", 32)
        self.contrastive = self._contrastive_for_size(self.batch_size)

    def _contrastive_for_size(self, batch_size):
        sample_weights = torch.ones(2 * batch_size)
        sample_weights[batch_size // 2:] *= self.beta

        alpha_matrix = self.alpha_cross * np.ones((batch_size, batch_size))
        alpha_matrix[np.arange(batch_size), np.arange(batch_size)] = self.alpha_same
        return LossAddition(
            [
                T2VContraLoss(sample_weights, alpha_matrix),
                V2TContraLoss(sample_weights, alpha_matrix),
            ],
        )

    def load_checkpoint_weights(self, checkpoint):
        """Load a full model or a trained APMoE adapter together with its recorded base."""
        if "adapter_state_dict" in checkpoint:
            base = torch.load(checkpoint["base_checkpoint"], map_location="cpu")
            weights = base["model_state_dict"]
            adapter = checkpoint["adapter_state_dict"]
            expected = {name for name, _ in self.named_parameters()
                        if name.split(".")[0] in {"experts", "mapper", "moe_proj", "cross_mlp"}}
            if set(adapter) != expected:
                raise ValueError("Adapter checkpoint contains missing or unexpected parameter names")
            weights.update(adapter)
        else:
            weights = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
        self.load_state_dict(weights, strict=True)

    def normalize(self, x):
        return x / x.norm(dim=-1, keepdim=True)

    def forward(self, batch):
        return self.get_batch_outputs(batch)

    def forward_apmoe(self, video, text, caps, cmasks):
        prompt, scores = super().forward(video, torch.cat((video, text), dim=-1))
        if self.high_layer_prompt:
            prefix = self.model.forward_text_prefix(caps, cmasks)
            return self.model.forward_text_suffix(*prefix, prompt), scores
        adapted = self.model.forward_text(caps=caps, cmasks=cmasks, prompt=prompt)
        return adapted, scores

    def get_batch_outputs(self, batch):
        if self.high_layer_prompt and self.fuse_method == "apmoe":
            return self._upper_layer_outputs(batch)
        outputs = {}
        scores = []
        directions = [("forward", "")] if self.no_reverse else [("forward", ""), ("reverse", "_swapped")]
        for direction, suffix in directions:
            caps, masks = batch["caps" + suffix], batch["cmasks" + suffix]
            video = self.model.forward_video(vfeats=batch["vfeats" + suffix], vmasks=batch["vmasks" + suffix],
                                             caps=batch["caps"], cmasks=batch["cmasks"])
            text = self.model.forward_text(caps=caps, cmasks=masks)
            if self.fuse_method == "apmoe":
                if self.pair_conditioned or not self.training:
                    outputs["context_" + direction] = text
                    outputs["caps" + suffix] = caps
                    outputs["cmasks" + suffix] = masks
                text, expert_scores = self.forward_apmoe(video, text, caps, masks)
                scores.append(expert_scores)
            outputs["z_video_" + direction] = video
            outputs["z_text_" + direction] = text
        if scores:
            outputs["expert_scores"] = torch.cat(scores)
        return outputs

    def _upper_layer_outputs(self, batch):
        directions = [("forward", "")]
        if not self.no_reverse:
            directions.append(("reverse", "_swapped"))
        def combine(key):
            parts = [batch[key + suffix] for _, suffix in directions]
            width = max(p.shape[1] for p in parts)
            return torch.cat([F.pad(p, (0, width - p.shape[1])) for p in parts])

        hidden, mask, pool = self.model.forward_text_prefix(combine("caps"), combine("cmasks"))
        context = self.model.forward_text_suffix(hidden, mask, pool)
        video = torch.cat([self.model.forward_video(vfeats=batch["vfeats"+suffix], vmasks=batch["vmasks"+suffix],
                            caps=batch["caps"], cmasks=batch["cmasks"]) for _, suffix in directions])
        dynamic = self.generate_dynamic_prompt(video)
        static, routing = self.route_static_prompt(video, context)
        adapted = self.model.forward_text_suffix(hidden, mask, pool, self.prompt_scale * (dynamic + static))
        outputs = dict(expert_scores=routing)
        for name, values in (("hidden", hidden), ("mask", mask), ("pool", pool), ("context", context),
                             ("z_text", adapted), ("z_video", video), ("dynamic", dynamic)):
            for (direction, _), part in zip(directions, values.chunk(len(directions))):
                outputs[name + "_" + direction] = part
        if not self.training:
            entropy = -(routing * routing.clamp_min(1e-8).log()).sum(-1)
            diagnostics = dict(pd_token_norm=dynamic.norm(dim=-1).mean(), ps_token_norm=static.norm(dim=-1).mean(),
                               prompt_scale=self.prompt_scale.detach(), routing_entropy_ratio=entropy.mean()/np.log(self.moe_n_experts)
                               if self.moe_n_experts > 1 else entropy.new_ones(()),
                               routing_max_prob=routing.max(-1).values.mean())
            if not self.no_reverse:
                # Change only the caption to isolate temporal sensitivity for a fixed video.
                v, t = outputs["z_video_forward"], outputs["context_reverse"]
                s, r = self.route_static_prompt(v, t)
                rev = self.model.forward_text_suffix(outputs["hidden_reverse"], outputs["mask_reverse"],
                          outputs["pool_reverse"], self.prompt_scale * (outputs["dynamic_forward"] + s))
                outputs["same_video_rev"] = rev
                top = routing[:len(v)].topk(self.moe_top_k).indices
                rev_top = r.topk(self.moe_top_k).indices
                diagnostics.update(fwd_rev_topk_overlap=(top[:,:,None] == rev_top[:,None,:]).any(-1).float().mean(),
                                   cos_fwd_rev_raw=F.cosine_similarity(outputs["context_forward"], t).mean(),
                                   cos_fwd_rev_apmoe=F.cosine_similarity(outputs["z_text_forward"], rev).mean())
            outputs["prompt_diagnostics"] = diagnostics
        return outputs

    def _upper_layer_pair_scores(self, hidden, mask, pool, context, videos, dynamic, pair_batch_size, cosine=True):
        """Condition each caption on its candidate; use dot products for NCE and cosine for retrieval."""
        candidates = len(videos)
        def score_chunk(q, c, h, ctx, v, pd):
            static, _ = self.route_static_prompt(v[c], ctx[q])
            mixed = self.training and h.is_cuda and self.config.get('suffix_bf16', False)
            with torch.cuda.amp.autocast(dtype=torch.bfloat16) if mixed else nullcontext():
                states = h[q].bfloat16() if mixed else h[q]
                adapted = self.model.forward_text_suffix(states, mask[q, :h.size(1)], pool[q, :h.size(1)],
                                                         self.prompt_scale * (pd[c] + static))
            adapted = adapted.to(v.dtype)
            if cosine:
                return F.cosine_similarity(adapted, v[c], dim=-1)
            return (adapted * v[c]).sum(-1)

        chunks = []
        n = len(context) * candidates
        lengths = mask.sum(1).tolist()
        # Keep a bounded number of suffix activations. Recompute subsequent chunks on backward.
        remaining_tokens = self.config.get('saved_pair_tokens', 0)
        for start in range(0, n, pair_batch_size):
            stop = min(start + pair_batch_size, n)
            end = max(lengths[start//candidates:(stop-1)//candidates+1])
            pairs = torch.arange(start, stop, device=videos.device)
            args = (torch.div(pairs, candidates, rounding_mode="floor"), pairs % candidates,
                    hidden[:, :end], context, videos, dynamic)
            tokens = (stop - start) * (end + self.prompt_length)
            if torch.is_grad_enabled() and n > pair_batch_size and tokens > remaining_tokens:
                chunks.append(checkpoint(score_chunk, *args, use_reentrant=any(t.requires_grad for t in args)))
            else:
                chunks.append(score_chunk(*args))
                remaining_tokens -= tokens
        return torch.cat(chunks).view(len(context), candidates)

    def training_pair_logits(self, outputs, video, matched_text):
        """Score (caption i, candidate j) with the prompt for that same pair.

        With reversal, the two off-diagonal blocks include both captions against
        the same video. The diagonal representations were already computed in forward.
        """
        if self.high_layer_prompt:
            def gather(key):
                parts = [outputs[key + "_forward"]]
                if not self.no_reverse:
                    parts.append(outputs[key + "_reverse"])
                return torch.cat(parts)
            return self._upper_layer_pair_scores(gather("hidden"), gather("mask"), gather("pool"), gather("context"),
                                   video, gather("dynamic"), self.train_pair_batch_size, cosine=False)
        caps, masks, context = outputs["caps"], outputs["cmasks"], outputs["context_forward"]
        if not self.no_reverse:
            reverse_caps, reverse_masks = outputs["caps_swapped"], outputs["cmasks_swapped"]
            length = max(caps.size(1), reverse_caps.size(1))
            def pad_concat(a, b):
                return torch.cat([F.pad(a, (0, length-a.size(1))), F.pad(b, (0, length-b.size(1)))])
            caps, masks = pad_concat(caps, reverse_caps), pad_concat(masks, reverse_masks)
            context = torch.cat([context, outputs["context_reverse"]])

        def score(v, t, ids, mask):
            adapted, _ = self.forward_apmoe(v, t, ids, mask)
            return (adapted * v).sum(-1)

        n = len(video)
        matrix = (matched_text * video).sum(-1).diag()
        query, candidate = torch.where(~torch.eye(n, dtype=torch.bool, device=video.device))
        if not query.numel():
            return matrix
        logits = []
        for q, c in zip(query.split(self.train_pair_batch_size), candidate.split(self.train_pair_batch_size)):
            end = int(masks[q].sum(1).max())
            args = video[c], context[q], caps[q, :end], masks[q, :end]
            if torch.is_grad_enabled() and query.numel() > self.train_pair_batch_size:
                # Recompute this chunk on backward, including the same dropout/router noise.
                logits.append(checkpoint(score, *args, use_reentrant=video.requires_grad or context.requires_grad))
            else:
                logits.append(score(*args))
        return matrix.index_put((query, candidate), torch.cat(logits))

    @torch.no_grad()
    def evaluation_scores(self, batches, pair_batch_size=128):
        """Score every query against each candidate. Use the same video for both temporal captions."""
        if not batches or pair_batch_size <= 0:
            raise ValueError("Evaluation requires a non-empty batch list and a positive pair_batch_size")

        def gather(name):
            return torch.cat([batch[name] for batch in batches])

        videos = gather("z_video_forward")
        norm_video = self.normalize(videos)
        if self.fuse_method != "apmoe":
            text = self.normalize(gather("z_text_forward"))
            similarities = text @ norm_video.T
            if self.no_reverse:
                return similarities, None
            reverse = self.normalize(gather("z_text_reverse"))
            pos = torch.bmm(norm_video[:, None], text[:, :, None])
            neg = torch.bmm(norm_video[:, None], reverse[:, :, None])
            return similarities, (pos > neg).flatten()

        if self.high_layer_prompt:
            unique, inverse = torch.unique(videos, dim=0, return_inverse=True)
            def padded(key):
                parts = [b[key + "_forward"] for b in batches]
                width = max(x.size(1) for x in parts)
                return torch.cat([F.pad(x, (0, 0, 0, width-x.size(1)) if x.ndim == 3 else (0, width-x.size(1)))
                                  for x in parts])
            # Remove trailing padding common to every query before candidate expansion.
            mask = padded("mask")
            width = int(mask.sum(-1).max())
            similarities = self._upper_layer_pair_scores(padded("hidden")[:, :width], mask[:, :width], padded("pool")[:, :width],
                          gather("context_forward"), unique, self.generate_dynamic_prompt(unique), pair_batch_size, cosine=True)[:, inverse]
            wins = None if self.no_reverse else (F.cosine_similarity(videos, gather("z_text_forward")) >
                                                  F.cosine_similarity(videos, gather("same_video_rev")))
            return similarities, wins
        caps, masks = gather("caps"), gather("cmasks")
        context = gather("context_forward")
        unique_videos, inverse = torch.unique(videos, dim=0, return_inverse=True)
        candidates = len(unique_videos)
        flat_scores = videos.new_empty(len(caps) * candidates)
        for start in range(0, len(flat_scores), pair_batch_size):
            pairs = torch.arange(start, min(start + pair_batch_size, len(flat_scores)), device=videos.device)
            query, candidate = torch.div(pairs, candidates, rounding_mode="floor"), pairs % candidates
            # Strip only trailing padding from the text selected for this microbatch.
            end = int(masks[query].sum(1).max())
            video = unique_videos[candidate]
            adapted, _ = self.forward_apmoe(video, context[query], caps[query, :end], masks[query, :end])
            flat_scores[start:start + len(pairs)] = (self.normalize(adapted) * self.normalize(video)).sum(-1)
        similarities = flat_scores.reshape(len(caps), candidates)[:, inverse]
        if self.no_reverse:
            return similarities, None

        caps_rev, masks_rev = gather("caps_swapped"), gather("cmasks_swapped")
        reverse_context = gather("context_reverse")
        wins = []
        for start in range(0, len(videos), pair_batch_size):
            rows = slice(start, start + pair_batch_size)
            # Use identical padding and arithmetic for both directions of the time-order check.
            pos, _ = self.forward_apmoe(videos[rows], context[rows], caps[rows], masks[rows])
            neg, _ = self.forward_apmoe(videos[rows], reverse_context[rows], caps_rev[rows], masks_rev[rows])
            wins.append((norm_video[rows] * self.normalize(pos)).sum(-1) >
                        (norm_video[rows] * self.normalize(neg)).sum(-1))
        return similarities, torch.cat(wins)

    def compute_batch_loss(self, outputs):
        # Normalize representations
        if self.no_reverse:
            video = outputs["z_video_forward"]
        else:
            video_forward = outputs["z_video_forward"]
            video_reverse = outputs["z_video_reverse"]
            video = torch.cat([video_forward, video_reverse], dim=0)

        if self.no_reverse:
            text = outputs["z_text_forward"]
        else:
            text_forward = outputs["z_text_forward"]
            text_reverse = outputs["z_text_reverse"]
            text = torch.cat([text_forward, text_reverse], dim=0)

        pair_logits = None
        if self.fuse_method == "apmoe" and self.pair_conditioned:
            pair_logits = self.training_pair_logits(outputs, video, text)
        if self.no_reverse:
            logits = text @ video.T if pair_logits is None else pair_logits
            labels = torch.arange(len(text), device=text.device)
            loss_contrastive = torch.nn.functional.cross_entropy(logits, labels) + torch.nn.functional.cross_entropy(logits.T, labels)
        else:
            size = len(video_forward)
            objective = self.contrastive if size == self.batch_size else self._contrastive_for_size(size)
            loss_contrastive = objective(pooled_video=video, pooled_text=text, pair_logits=pair_logits)

        total_loss = self.contrastive_lambda * loss_contrastive

        losses = {"total": total_loss, "contrastive": loss_contrastive}
        if "expert_scores" in outputs:
            losses["routing"] = self.compute_regularization_loss(outputs["expert_scores"])
            losses["total"] = total_loss + losses["routing"]
        return losses
