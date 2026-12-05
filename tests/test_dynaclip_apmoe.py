import unittest

import torch
from omegaconf import OmegaConf
from torch import nn
from transformers import BertConfig, BertModel

from external.fairseq.examples.MMPT.mmpt.models.mmfusion import MMFusionSeparate
from package.models import DynaCLIP


class TinyVideoCLIP(MMFusionSeparate):
    def __init__(self, layers=1):
        nn.Module.__init__(self)
        self.text_encoder = BertModel(BertConfig(vocab_size=64, hidden_size=12, num_hidden_layers=layers,
                                                 intermediate_size=24, num_attention_heads=2,
                                                 hidden_dropout_prob=0., attention_probs_dropout_prob=0.))

    def forward_video(self, vfeats, **kwargs):
        return vfeats


class TestAPMoE(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        config = OmegaConf.create({"batch_size": 3, "d_model": 12, "prompt_length": 2,
                                   "moe_n_experts": 3, "moe_top_k": 2, "contrastive_lambda": 1.})
        self.model = DynaCLIP(config, TinyVideoCLIP())
        self.model.model.requires_grad_(False)
        self.batch = {}
        for suffix in ("", "_swapped"):
            caps = torch.randint(1, 64, (3, 8))
            caps[:, :2] = torch.tensor([1, 2])
            caps[0, 5:] = 0
            self.batch["caps" + suffix] = caps
            self.batch["cmasks" + suffix] = caps.ne(0)
            self.batch["vfeats" + suffix] = torch.randn(3, 12)
            self.batch["vmasks" + suffix] = torch.ones(3, 1, dtype=torch.bool)

    def test_contrastive_gradient_reaches_all_prompt_components(self):
        outputs = self.model(self.batch)
        self.model.compute_batch_loss(outputs)["contrastive"].backward()
        for p in (self.model.experts, self.model.mapper[0].weight, self.model.cross_mlp[0].weight,
                  self.model.moe_proj[0].weight):
            self.assertGreater(p.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad is None for p in self.model.model.parameters()))

    def test_train_logits_condition_every_negative_on_its_candidate(self):
        self.model.noise_std = 0.
        self.model.train_pair_batch_size = 4
        for key in ('caps_swapped', 'cmasks_swapped'):
            self.batch[key] = self.batch[key][:, :7]
        out = self.model(self.batch)
        video = torch.cat([out['z_video_forward'], out['z_video_reverse']])
        matched = torch.cat([out['z_text_forward'], out['z_text_reverse']])
        actual = self.model.training_pair_logits(out, video, matched)
        rows = []
        for direction, suffix in [('forward', ''), ('reverse', '_swapped')]:
            for i in range(3):
                adapted, _ = self.model.forward_apmoe(
                    video, out['context_' + direction][i:i+1].expand(len(video), -1),
                    out['caps' + suffix][i:i+1].expand(len(video), -1),
                    out['cmasks' + suffix][i:i+1].expand(len(video), -1))
                rows.append((adapted * video).sum(-1))
        expected = torch.stack(rows)
        torch.testing.assert_close(actual, expected)
        # In particular this compares the reversed caption against the original video.
        parameters = (self.model.experts, self.model.mapper[0].weight)
        ref = torch.autograd.grad(expected[3, 0], parameters, retain_graph=True)
        for p in parameters:
            p.grad = None
        actual[3, 0].backward()
        for p, grad in zip(parameters, ref):
            torch.testing.assert_close(p.grad, grad)

    def test_unversioned_checkpoint_keeps_legacy_evaluation(self):
        state = self.model.state_dict()
        del state['apmoe_version']
        self.model.load_state_dict(state, strict=True)
        self.assertFalse(self.model.pair_conditioned)
        self.model.eval()
        v = self.batch['vfeats']
        t = torch.zeros_like(v)
        prompt, probs = super(DynaCLIP, self.model).forward(v, torch.cat([v, t], -1))
        w, ix = probs.topk(self.model.moe_top_k)
        expected = self.model.mapper(v).reshape_as(prompt) + (self.model.experts[ix] * w[:, :, None, None]).sum(1)
        torch.testing.assert_close(prompt, expected)

    def test_candidates_scored_independently_and_temporal_captions_share_video(self):
        self.model.eval()
        self.batch["vfeats"][2] = self.batch["vfeats"][1]
        with torch.no_grad():
            out = self.model(self.batch)
            scores, wins = self.model.evaluation_scores([out], pair_batch_size=2)
            expected = torch.empty_like(scores)
            reversed_score = []
            for i in range(3):
                for j in range(3):
                    v = out["z_video_forward"][j:j+1]
                    text, _ = self.model.forward_apmoe(v, out["context_forward"][i:i+1],
                                                       self.batch["caps"][i:i+1], self.batch["cmasks"][i:i+1])
                    expected[i, j] = (self.model.normalize(v) * self.model.normalize(text)).sum()
                    if i == j:
                        rev, _ = self.model.forward_apmoe(v, out["context_reverse"][i:i+1],
                                                          self.batch["caps_swapped"][i:i+1],
                                                          self.batch["cmasks_swapped"][i:i+1])
                        reversed_score.append((self.model.normalize(v) * self.model.normalize(rev)).sum())
            torch.testing.assert_close(scores, expected)
            torch.testing.assert_close(scores[:, 1], scores[:, 2], atol=0, rtol=0)
            torch.testing.assert_close(wins, expected.diag() > torch.stack(reversed_score))

    def test_off_preserves_unprompted_embeddings(self):
        self.model.eval()
        self.model.fuse_method = "none"
        out = self.model(self.batch)
        text = self.model.model.forward_text(self.batch["caps"], self.batch["cmasks"])
        torch.testing.assert_close(out["z_text_forward"], text)
        self.assertNotIn("expert_scores", out)
        self.model.no_reverse = True
        out = self.model(self.batch)
        scores, wins = self.model.evaluation_scores([out])
        self.assertIsNone(wins)
        self.assertEqual(scores.shape, (3, 3))
        self.assertTrue(torch.isfinite(self.model.compute_batch_loss(out)["total"]))


class TestHighLayerPrompt(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.config = OmegaConf.create(dict(batch_size=3, d_model=12, prompt_length=3, moe_n_experts=4,
                                           moe_top_k=2, contrastive_lambda=1., apmoe_mode='upper_layer',
                                           noise_std=0., train_pair_batch_size=8))
        self.model = DynaCLIP(self.config, TinyVideoCLIP(12))
        self.batch = {}
        for suffix in ('', '_swapped'):
            caps = torch.randint(1,64,(3,9))
            caps[:, :2] = torch.tensor([1,2])
            caps[0,-2:] = 0
            self.batch['caps'+suffix] = caps
            self.batch['cmasks'+suffix] = caps.ne(0)
            self.batch['vfeats'+suffix] = torch.randn(3,12,requires_grad=True)
            self.batch['vmasks'+suffix] = torch.ones(3,1,dtype=torch.bool)

    def test_upper_layer_prefix_position_and_all_pair_scores(self):
        m = self.model.eval()
        b = self.batch
        with torch.no_grad():
            prefix = m.model.forward_text_prefix(b['caps'], b['cmasks'])
            torch.testing.assert_close(m.model.forward_text_suffix(*prefix), m.model.forward_text(b['caps'],b['cmasks']))
            o = m(b)
            video = torch.cat([o['z_video_forward'],o['z_video_reverse']])
            matched = torch.cat([o['z_text_forward'],o['z_text_reverse']])
            logits = m.training_pair_logits(o,video,matched)
            sim, wins = m.evaluation_scores([o],pair_batch_size=5)
            dot_rows, cosine_rows = [], []
            for direction, suffix in [('forward',''),('reverse','_swapped')]:
                for i in range(3):
                    txt,_ = m.forward_apmoe(video,o['context_'+direction][i:i+1].expand(6,-1),
                                            b['caps'+suffix][i:i+1].expand(6,-1),b['cmasks'+suffix][i:i+1].expand(6,-1))
                    dot_rows.append((txt * video).sum(-1))
                    cosine_rows.append(torch.nn.functional.cosine_similarity(txt, video, dim=-1))
            torch.testing.assert_close(logits, torch.stack(dot_rows))
            cosine = torch.stack(cosine_rows)
            torch.testing.assert_close(sim, cosine[:3, :3])
            torch.testing.assert_close(wins, cosine[:3, :3].diag() > cosine[3:, :3].diag())
            b['vfeats'] = b['vfeats'].roll(1,0)
            moved,_ = m.evaluation_scores([m(b)],pair_batch_size=5)
            torch.testing.assert_close(moved,sim.roll(1,1))

    def test_upper_layer_prompt_scales_and_backward(self):
        m = self.model
        m.model.text_encoder.embeddings.word_embeddings.requires_grad_(False)
        m.model.text_encoder.encoder.layer[:5].requires_grad_(False)
        e = m.experts.transpose(0,1)
        torch.testing.assert_close(e @ e.transpose(1,2),torch.eye(4).expand(3,-1,-1)*0.01)
        m.eval()
        with torch.no_grad():
            d = m(self.batch)['prompt_diagnostics']
            ratio = (d['pd_token_norm']/d['ps_token_norm']).item()
            self.assertTrue(0.4 < ratio < 2.5,ratio)
            self.assertLess(d['cos_fwd_rev_apmoe'].item(),0.995)
            self.assertAlmostEqual(d['prompt_scale'].item(),0.1,places=6)
        m.train()
        m.compute_batch_loss(m(self.batch))['total'].backward()
        for p in (m.experts,m.cross_mlp[0].weight,m.mapper[0].weight,m.prompt_scale,
                  self.batch['vfeats'],*list(m.moe_proj.parameters())):
            self.assertGreater(p.grad.norm().item(),0)
        for i,layer in enumerate(m.model.text_encoder.encoder.layer):
            grad = layer.attention.self.query.weight.grad
            if i < 5:
                self.assertIsNone(grad)
            else:
                self.assertGreater(grad.norm().item(),0)

    def test_strict_load_across_prompt_modes(self):
        for mode in ("matched_pair", "candidate_pair", "upper_layer"):
            self.config.apmoe_mode = mode
            ref = DynaCLIP(self.config,TinyVideoCLIP(12)).eval()
            state = ref.state_dict()
            if mode == "matched_pair":
                del state['apmoe_version']
            self.model.load_state_dict(state,strict=True)
            self.model.eval()
            with torch.no_grad():
                a,b = self.model(self.batch),ref(self.batch)
                torch.testing.assert_close(a['z_text_forward'],b['z_text_forward'],rtol=0,atol=0)
            self.assertEqual(self.model.prompt_scale is None,mode != "upper_layer")


if __name__ == "__main__":
    unittest.main()
