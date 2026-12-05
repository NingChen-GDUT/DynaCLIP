"""Adaptive Prompt-based Mixture-of-Experts Module (APMoE), DynaCLIP section III-E."""

import torch
from torch import nn
from torch.nn import functional as F


class APMoE(nn.Module):
    """VideoCLIP adapter with static prompt experts and a dynamic prompt generator."""

    def __init__(self, config, model):
        super().__init__()
        self.model = model
        # Version 1 checkpoints used a linear output and one prompt per matched pair.
        version = config.get("apmoe_version", 2)
        self.register_buffer("apmoe_version", torch.tensor(version, dtype=torch.long))
        self.pair_conditioned = version >= 2
        self.high_layer_prompt = version == 3
        self.register_parameter("prompt_scale", nn.Parameter(torch.tensor(0.1)) if version == 3 else None)
        # APMoE settings
        self.fuse_method = config.get("fuse_method", "apmoe")
        self.moe_n_experts = config.get("moe_n_experts", 8)
        self.moe_top_k = config.get("moe_top_k", 4)
        self.prompt_length = config.get("prompt_length", 10)
        self.d_model = config.get("d_model", 768)
        self.route_per_layer = config.get("route_per_layer", True)
        self.temperature = config.get("temperature", 0.1)
        self.noise_std = config.get("noise_std", 1e-3)
        self.length_adapter = nn.Sequential(
            nn.Linear(2 * self.d_model, self.d_model // 2),
            nn.GELU(),
            nn.Linear(self.d_model // 2, 1),
            nn.Sigmoid()
        )
        # Older checkpoints contain this unused length predictor. Eq. (10) uses fixed-length prompts.
        self.length_adapter.requires_grad_(False)
        if not 1 <= self.moe_top_k <= self.moe_n_experts or self.prompt_length < 1:
            raise ValueError("APMoE requires 1 <= top_k <= num_experts and a positive prompt length")
        if self.temperature <= 0:
            raise ValueError("Routing temperature must be positive")
        self.cross_mlp = nn.Sequential(
            nn.Linear(2 * self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
            nn.LayerNorm(self.d_model)
        )

        self.experts = nn.Parameter(torch.randn(self.moe_n_experts, self.prompt_length, self.d_model))
        nn.init.orthogonal_(self.experts)

        self.mapper = nn.Sequential(
            nn.Linear(self.d_model, self.d_model // 2),
            nn.GELU(),
            nn.Linear(self.d_model // 2, self.prompt_length * self.d_model)
        )

        if self.route_per_layer:
            self.moe_proj = nn.ModuleList([
                nn.Linear(self.d_model, self.moe_n_experts)
                for _ in range(len(model.text_encoder.encoder.layer))
            ])
        else:
            self.moe_proj = nn.Linear(self.d_model, self.moe_n_experts)
        if self.high_layer_prompt:
            if self.moe_n_experts > self.d_model:
                raise ValueError("Per-token orthogonal experts require K <= D")
            with torch.no_grad():
                for position in range(self.prompt_length):
                    nn.init.orthogonal_(self.experts[:, position, :], gain=0.10)
                # Unit-norm inputs; tune the output std to the hidden size.
                nn.init.normal_(self.mapper[-1].weight, std=0.65 / (self.d_model*self.moe_top_k)**0.5)
                nn.init.zeros_(self.mapper[-1].bias)

    # Keep the registered parameter names used in existing experiment checkpoints.
    @property
    def static_prompt_experts_pool(self):
        return self.experts

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        key = prefix + "apmoe_version"
        version = int(state_dict.setdefault(key, torch.tensor(1)))
        if version not in (1, 2, 3):
            error_msgs.append(f"Unsupported APMoE version {version}")
        self.pair_conditioned = version >= 2
        self.high_layer_prompt = version == 3
        if self.high_layer_prompt and self.prompt_scale is None:
            self.prompt_scale = nn.Parameter(self.experts.new_tensor(0.1))
        elif not self.high_layer_prompt:
            self.prompt_scale = None
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    @property
    def dynamic_prompt_generator(self):
        return self.mapper

    @property
    def routing_projection(self):
        return self.moe_proj

    def cross_modal_routing_network(self, routing_features):
        """Compute expert probabilities from joint visual and text features."""
        cross_output = self.cross_mlp(routing_features)  # [B, d_model]
        if self.route_per_layer:
            all_moe_logits = []
            for layer_proj in self.routing_projection:
                layer_logits = layer_proj(cross_output)
                all_moe_logits.append(layer_logits)
            moe_logits = torch.stack(all_moe_logits, dim=1).mean(dim=1)  # [B, n_experts]
        else:
            moe_logits = self.routing_projection(cross_output)  # [B, n_experts]

        if self.training and self.noise_std:
            moe_logits = moe_logits + torch.randn_like(moe_logits) * self.noise_std
        return torch.softmax(moe_logits / self.temperature, dim=-1)

    def forward(self, video_features, routing_features):
        """Fuse the visual prompt with the probability-weighted top-k static experts (Eq. 10)."""
        if self.high_layer_prompt:
            v, t = routing_features.chunk(2, dim=-1)
            dynamic = self.dynamic_v3(video_features)
            static, scores = self.static_v3(v, t)
            return self.prompt_scale * (dynamic + static), scores
        dynamic = self.dynamic_prompt_generator(video_features).reshape(-1, self.prompt_length, self.d_model)
        if self.pair_conditioned:
            dynamic = torch.nn.functional.gelu(dynamic)
        scores = self.cross_modal_routing_network(routing_features)
        weights, indices = scores.topk(self.moe_top_k, dim=-1)
        static = (self.experts[indices] * weights[:, :, None, None]).sum(dim=1)
        return dynamic + static, scores

    def dynamic_v3(self, v):
        return F.gelu(self.mapper(F.normalize(v, dim=-1))).reshape(-1, self.prompt_length, self.d_model)

    def static_v3(self, v, t):
        scores = self.cross_modal_routing_network(torch.cat((F.normalize(v, dim=-1), F.normalize(t, dim=-1)), -1))
        weights, indices = scores.topk(self.moe_top_k, dim=-1)
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
        # Multiplication by the sparse routing weights avoids materializing B x K x L x D.
        mixture = torch.zeros_like(scores).scatter(1, indices, weights)
        return (mixture @ self.experts.flatten(1)).reshape(-1, self.prompt_length, self.d_model), scores

    def compute_regularization_loss(self, scores):
        usage = scores.float().mean(dim=0)
        balance = usage.var(unbiased=False) / usage.mean().clamp_min(1e-8)
        probs = scores.float()
        negative_entropy = (probs * probs.clamp_min(1e-8).log()).sum(dim=-1).mean()
        return 0.01 * balance + (0.001 if self.high_layer_prompt else 0.1) * negative_entropy
