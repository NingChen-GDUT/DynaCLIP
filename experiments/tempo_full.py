"""Paired, 50-epoch TEMPO ablation from the released VideoCLIP checkpoint.

Run once per arm with python -m experiments.tempo_full --arm {none,apmoe} --output DIR.
The two invocations have independent optimizers and a common initialization and protocol.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import logging as transformers_logging

from experiments.tempo_apmoe import tensor_batch
from external.fairseq.examples.MMPT.mmpt.models.mmfusion import MMFusionSeparate
from external.fairseq.examples.MMPT.mmpt.utils import load_config
from package.datasets.tempo import load_dataset
from package.datasets.charades import load_dataset as load_charades
from package.datasets.charadesego import load_dataset as load_charadesego
from package.datasets_CL.tempo_CL import load_dataset as load_scored_dataset
from package.metrics.retrieval import compute_metrics
from package.models import DynaCLIP
from package.models.appo import APPO, PrioritizedReplayBuffer

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'external/requirements/fairseq/runs/retri/videoclip/checkpoint_best.pt'
BATCH, EPOCHS, SEED = 32, 50, 42
BENCHMARKS = {
    'tempo': ('tempo_seed42', (28427, 1000, 1000), 50, load_dataset),
    'charades': ('charades_seed42', (99928, 1000, 1000), 10, load_charades),
    'charadesego': ('charadesego_seed42', (155306, 1000, 420), 10, load_charadesego),
}
PROTOCOL = {
    'initial_checkpoint': str(BASE), 'initial_sha256': 'ca66e20b6cc49b7b11155fefd0dbf812eeb3e85813ebe79f332d2d78e090ab30',
    'epochs': EPOCHS, 'batch_size': BATCH, 'seed': SEED, 'optimizer': 'Adam', 'lr': 5e-6,
    'frozen': 'word embeddings and transformer blocks 1 through 5 of each encoder',
    'experts': 16, 'top_k': 4, 'prompt_length': 10, 'temperature': 0.1, 'routing_noise': 0.001,
    'alpha_same': 1., 'alpha_cross': 1., 'beta': 1., 'reverse': True,
    'scored_train_sha256': '851ef2f9a2d4ac530de6e3877a5c6f88449b15a8ac36e1340bf22756662a9e83',
    'thresholds': [5, 7], 'clr': 0.7, 'dis': 0.1, 'growth_interval_epochs': 1,
    'APPO': {'policy_lr': 1e-4, 'clip': 0.2, 'kl': 0.2, 'entropy': 0.01,
             'replay_alpha': 0.6, 'replay_beta': 0.4, 'gamma': 0.99, 'gae_lambda': 0.95,
             'reward': 'geometric mean of validation R1 and Atime expressed as fractions',
             'actions': 'draw up to 32 remaining examples from an eligible difficulty tier without replacement',
             'policy_updates_per_epoch': 4, 'replay_batch': 32, 'replay_capacity': 1000},
    'precision': 'float32 parameters and Adam, TF32 training matmul, IEEE float32 evaluation matmul',
    'evaluation': 'temporal_1k in dataset order, complete candidate scoring, historical 992 and full split',
    'endpoint': 'fixed epoch 50', 'eval_pair_batch': 128,
}


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(data, path):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def atomic_checkpoint(data, path):
    tmp = path.with_suffix('.pth.tmp')
    torch.save(data, tmp)
    os.replace(tmp, path)


def validation_key(metrics):
    r1, atime = metrics['R1'], metrics['Atime']
    if not (math.isfinite(r1) and math.isfinite(atime)):
        raise ValueError('Non-finite validation metric')
    gm = math.sqrt(r1 * max(0., atime - 50.))
    # Prefer the earliest tied positive-signal epoch. Below chance, use Atime.
    return (int(atime > 50.), gm, 0. if atime > 50. else atime)


def best_epoch(history):
    return max(history, key=lambda row: validation_key(row['validation']))['epoch']


def save_selected(model, history, protocol, out):
    selected = best_epoch(history)
    if selected == history[-1]['epoch']:
        atomic_checkpoint(dict(epoch=selected, best_epoch=selected, protocol=protocol,
                               validation=history[-1]['validation'], model_state_dict=model.state_dict()),
                          out / 'best_model.pth')
    elif not (out / 'best_model.pth').is_file():
        raise FileNotFoundError(f'Missing validation-selected epoch {selected} in {out}')
    return selected


def aligned_optimizer(model, lr, adapter_lr, adapter_decay=0.05):
    backbone, adapter = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (backbone if name.startswith('model.') else adapter).append(p)
    groups = [dict(params=backbone, lr=lr, weight_decay=0.05)]
    if adapter:
        groups.append(dict(params=adapter, lr=adapter_lr, weight_decay=adapter_decay))
    opt = torch.optim.AdamW(groups)
    return opt, torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[20, 30], gamma=0.5)


def build_model(arm, prompt_mode='candidate_pair', device='cuda'):
    cfg = load_config(SimpleNamespace(taskconfig=str(ROOT / 'external/fairseq/examples/MMPT/projects/retri/videoclip/test_vtt_zs.yaml')))
    cfg.dataset.bert_name = str(ROOT / 'bert-base-uncased')
    cfg.moe_n_experts, cfg.moe_top_k, cfg.prompt_length = 16, 4, 10
    cfg.fuse_method, cfg.batch_size, cfg.contrastive_lambda = arm, BATCH, 1.
    cfg.apmoe_mode = prompt_mode
    if prompt_mode == 'upper_layer':
        cfg.train_pair_batch_size = 128
        cfg.suffix_bf16 = True
        cfg.saved_pair_tokens = 32768
    backbone = MMFusionSeparate(cfg)
    raw = torch.load(BASE, map_location='cpu')['model']
    state = {k[len('mmmodel.'):] if k.startswith('mmmodel.') else k: v for k, v in raw.items()}
    backbone.load_state_dict(state, strict=True)
    print('Loaded all', len(state), 'original backbone state entries', flush=True)
    del raw, state
    for encoder in [backbone.video_encoder.bert, backbone.text_encoder]:
        encoder.embeddings.word_embeddings.requires_grad_(False)
        for block in encoder.encoder.layer[:5]:
            block.requires_grad_(False)
    model = DynaCLIP(cfg, backbone)
    if arm == 'none':
        for name, p in model.named_parameters():
            if not name.startswith('model.'):
                p.requires_grad_(False)
    return model.to(device)


class EpochCurriculum:
    gamma, gae_lambda, clip, kl, entropy = 0.99, 0.95, 0.2, 0.2, 0.01

    def __init__(self, seed, growth_interval_epochs=1, shuffle_order=False):
        self.growth_interval_epochs = growth_interval_epochs
        self.shuffle_order = shuffle_order
        self.rng = np.random.RandomState(seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.policy = APPO(None)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=1e-4)
        self.replay = PrioritizedReplayBuffer()
        self.last_metrics = [0., 0.]

    @torch.no_grad()
    def draw(self, epoch, scores, count=None, batch_size=BATCH, epochs=EPOCHS, thresholds=(5., 7.)):
        growth = (epoch - 1) // getattr(self, 'growth_interval_epochs', 1)
        if count is None:
            count = min(len(scores), (7 + growth) * len(scores) // 10)
        # Ties at the cutoff retain the stable order from the scored train annotations.
        assert (np.diff(scores) >= 0).all()
        tiers = np.digitize(scores[:count], thresholds)
        pools = [self.rng.permutation(np.flatnonzero(tiers == i)) for i in range(3)]
        remaining = np.array([len(p) for p in pools])
        order, path = [], []
        wanted = count // batch_size * batch_size
        while len(order) < wanted:
            state = torch.tensor([*self.last_metrics, epoch / epochs, *list(remaining / count)], dtype=torch.float32)
            value, probs = self.policy(state)
            mask = torch.from_numpy(remaining > 0)
            probs = probs * mask
            probs /= probs.sum()
            action = self.rng.choice(3, p=probs.numpy().astype('float64') / float(probs.double().sum()))
            take = min(batch_size, remaining[action], wanted - len(order))
            end = remaining[action]
            order.extend(pools[action][end-take:end].tolist())
            remaining[action] -= take
            path.append((state, mask, probs, int(action), value.item()))
        assert len(set(order)) == wanted
        if getattr(self, 'shuffle_order', False):
            order = self.rng.permutation(order).tolist()
        return order, path, np.bincount(tiers[order], minlength=3).tolist()

    def feedback(self, path, metrics):
        r1, atime = metrics['R1'] / 100, metrics['Atime'] / 100
        reward = math.sqrt(r1 * atime)
        self.last_metrics = [r1, atime]
        # One episode per epoch. Its held-out reward is observed after the last action.
        gae = next_value = 0.
        for i in range(len(path) - 1, -1, -1):
            state, mask, probs, action, value = path[i]
            td = (reward if i == len(path) - 1 else 0.) + self.gamma * next_value - value
            gae = td + self.gamma * self.gae_lambda * gae
            self.replay.push_trajectory((state, mask, probs, action, gae, gae + value), abs(td) + 1e-5)
            next_value = value
        for _ in range(4):
            rows, indices, weights = self.replay.sample_sequential(32, beta=0.4)
            states, masks, olds, actions, advantages, returns = zip(*rows)
            values, probs = self.policy(torch.stack(states))
            probs = probs * torch.stack(masks)
            probs = probs / probs.sum(-1, keepdim=True)
            old = torch.stack(olds)
            logp, logold = probs.clamp_min(1e-12).log(), old.clamp_min(1e-12).log()
            actions = torch.tensor(actions)[:, None]
            ratio = (logp - logold).gather(1, actions).flatten().exp()
            adv = torch.tensor(advantages)
            adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-8)
            policy_loss = -torch.minimum(ratio * adv, ratio.clamp(1-self.clip, 1+self.clip) * adv)
            kl = (old * (logold - logp)).sum(-1)
            entropy = -(probs * logp).sum(-1)
            error = torch.tensor(returns) - values.flatten()
            loss = (weights * (policy_loss + self.kl * kl - self.entropy * entropy + 0.5 * error.square())).mean()
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            self.replay.update_priorities(indices, error.detach().abs().numpy() + 1e-5)
        return reward


def train_collate(rows):
    batch = tensor_batch(rows)
    for suffix in ('', '_swapped'):
        cap, mask = 'caps' + suffix, 'cmasks' + suffix
        end = int(batch[mask].sum(-1).max())
        batch[cap], batch[mask] = batch[cap][:, :end], batch[mask][:, :end]
    return batch


class EpochSampler:
    def __init__(self):
        self.indices = []

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


def validation_signal(data, scores, wins):
    """Caption permutation null on 128 distinct videos; bootstrap time-order wins by video."""
    rng = np.random.RandomState(SEED)
    ids = np.asarray([row['video'] for row in data.data[:len(wins)]])
    shuffled_order = rng.permutation(len(ids))
    _, first = np.unique(ids[shuffled_order], return_index=True)
    selected = shuffled_order[np.sort(first)[:128]]
    matrix = scores.cpu().numpy()[np.ix_(selected, selected)]
    correct = compute_metrics(matrix)['R1']
    null = [compute_metrics(np.roll(matrix, shift, axis=0))['R1'] for shift in range(1, len(matrix))]
    _, inverse = np.unique(ids, return_inverse=True)
    counts = np.bincount(inverse)
    hits = np.bincount(inverse, weights=wins.cpu().numpy())
    draws = rng.randint(len(counts), size=(4096, len(counts)))
    ci = np.percentile(100 * hits[draws].sum(1) / counts[draws].sum(1), [2.5, 97.5])
    return dict(n_videos=len(matrix), correct_R1=float(correct), shuffled_R1=float(np.mean(null)),
                shuffled_R1_p95=float(np.percentile(null, 95)), Atime_video_CI95=ci.tolist(),
                passed=bool(correct > np.percentile(null, 95) and ci[0] > 50.))


def benchmark_loader(data, **options):
    # Keep tokenization and NumPy feature reads in the training/evaluation process.
    return DataLoader(data, batch_size=BATCH, num_workers=0, **options)


@torch.no_grad()
def evaluate(model, data, full, check_signal=False):
    torch.backends.cuda.matmul.allow_tf32 = False
    model.eval()
    loader = benchmark_loader(data, drop_last=not full, collate_fn=tensor_batch)
    device = next(model.parameters()).device
    outputs = [model({k: v.to(device) for k, v in b.items()}) for b in loader]
    scores, wins = model.evaluation_scores(outputs, PROTOCOL['eval_pair_batch'])
    counts = {len(data) // BATCH * BATCH}
    if full:
        counts.add(len(data))
    result = {}
    for n in sorted(counts):
        values = compute_metrics(scores[:n, :n].cpu().numpy())
        result[str(n)] = {**{k: float(v) for k, v in values.items()}, 'Atime': 100 * wins[:n].float().sum().item() / n}
        if check_signal:
            result[str(n)]['diagnostic'] = validation_signal(data, scores[:n, :n], wins[:n])
        if model.high_layer_prompt and not full:
            if model.fuse_method == 'apmoe':
                result[str(n)]['prompt_diagnostics'] = {
                    key: sum(b['prompt_diagnostics'][key].item() * len(b['z_text_forward']) for b in outputs) / n
                    for key in outputs[0]['prompt_diagnostics']}
            else:
                raw = torch.nn.functional.cosine_similarity(torch.cat([b['z_text_forward'] for b in outputs]),
                                                            torch.cat([b['z_text_reverse'] for b in outputs]))
                result[str(n)]['prompt_diagnostics'] = dict.fromkeys(
                    ('pd_token_norm','ps_token_norm','prompt_scale','routing_entropy_ratio','routing_max_prob',
                     'fwd_rev_topk_overlap','cos_fwd_rev_apmoe'))
                result[str(n)]['prompt_diagnostics']['cos_fwd_rev_raw'] = raw.mean().item()
    return result


def training_protocol(args):
    protocol = dict(PROTOCOL, arm=args.arm)
    if args.fixed_epoch or args.validation_selected:
        protocol.update(apmoe_mode='upper_layer', optimizer='AdamW', weight_decay=0.05, adapter_lr=5e-5,
                        adapter_weight_decay=0.01, lr_milestones=[20, 30], lr_gamma=0.5, growth_interval_epochs=12,
                        split_layer=10, train_pairs='all forward/reversed captions x all forward/reversed candidates; raw dot product for NCE, cosine similarity for retrieval and time-order evaluation',
                        regularization=dict(balance=0.01, negative_entropy=0.001),
                        precision='FP32 parameters/AdamW, TF32 training matmul, BF16 candidate suffix matmuls, IEEE FP32 evaluation',
                        validation_signal_epochs=[1,12,20,30,50])
        if args.validation_selected:
            folder, sizes, epochs, _ = BENCHMARKS[args.dataset]
            protocol.update(dataset=args.dataset, run=folder, split_sizes=list(sizes), epochs=epochs,
                            adapter_lr=2e-5, adapter_weight_decay=0.05, growth_interval_epochs=15,
                            sampling='APPO tier draws followed by a seeded permutation',
                            endpoint='validation GM (Atime if all epochs at or below 50) and fixed final epoch',
                            validation_count=992 if args.dataset == 'tempo' else sizes[1])
            if args.dataset != 'tempo':
                for key in ('APPO', 'thresholds', 'clr', 'dis', 'growth_interval_epochs', 'scored_train_sha256'):
                    del protocol[key]
                protocol.update(sampling='full split, shuffle=True, seed+epoch, include partial final batch',
                                validation_signal_epochs=[1,5,10],
                                evaluation='temporal validation and test splits; drop_last and full test',
                                temporal_negative='swap events, preserve before/after')
    elif not args.legacy:
        protocol.update(apmoe_mode='candidate_pair', lr_milestones=[20, 30], lr_gamma=0.5,
                        train_pairs='all forward/reversed captions x all forward/reversed candidates; raw dot product for NCE, cosine for evaluation',
                        validation_gate='At epochs 1, 4, 12: correct-caption R1 above the 95th percentile of cyclic permutations on 128 videos; lower bound of video-cluster 95% CI for Atime above 50%')
    return protocol


def run(args):
    out = args.output.resolve()
    out.mkdir(exist_ok=True, parents=True)
    protocol = training_protocol(args)
    modern = args.fixed_epoch or args.validation_selected
    dataset = protocol.get('dataset', 'tempo')
    _, sizes, epochs, load_split = BENCHMARKS[dataset]
    if (out / 'protocol.json').exists():
        if not args.resume or json.loads((out / 'protocol.json').read_text()) != protocol:
            raise ValueError('Existing experiment requires --resume and an identical protocol')
    if not args.benchmark:
        atomic_json(protocol, out / 'protocol.json')
    if sha256(BASE) != protocol['initial_sha256']:
        raise ValueError('Original VideoCLIP checkpoint hash mismatch')
    data_root = str(ROOT / 'all_datasets')
    if dataset == 'tempo' and sha256(Path(data_root) / 'Tempo/TEMPO/initial_release_data/CL_data/tempoTL+didemo+CL_train.json') != protocol['scored_train_sha256']:
        raise ValueError('Difficulty annotation hash mismatch')
    transformers_logging.set_verbosity_error()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = build_model(args.arm, prompt_mode=protocol.get('apmoe_mode', 'matched_pair'))
    scheduler = None
    if modern:
        opt, scheduler = aligned_optimizer(model, protocol['lr'], protocol['adapter_lr'], protocol['adapter_weight_decay'])
    else:
        opt = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=5e-6)
    cl = sampler = None
    if dataset == 'tempo':
        cl = EpochCurriculum(SEED, protocol['growth_interval_epochs'], shuffle_order=args.validation_selected)
        train = load_scored_dataset(data_root, clr=1., mode='train', train_use_CL=True)
        scores = np.array([r['Total Score'] for r in train.data])
        assert all(abs(r['Total Score'] - 0.5 * (r['similarity_score'] + r['Abstraction_Score'])) < 1e-6 for r in train.data)
        sampler = EpochSampler()
    else:
        train = load_split(data_root, mode='train', subset=None)
    val = load_split(data_root, mode='val', subset='temporal_1k')
    if (len(train), len(val)) != sizes[:2]:
        raise ValueError(f'{dataset} split sizes: {len(train)}, {len(val)}; expected {sizes[:2]}')
    loader = benchmark_loader(train, sampler=sampler, shuffle=cl is None, collate_fn=train_collate,
                              pin_memory=True, generator=torch.Generator().manual_seed(SEED))
    checkpoint = out / 'latest.pth'
    history, audit = [], {}
    if args.resume and checkpoint.exists():
        ck = torch.load(checkpoint, map_location='cpu')
        if ck['protocol'] != protocol:
            raise ValueError('Incompatible resume checkpoint')
        model.load_state_dict(ck['model_state_dict'])
        opt.load_state_dict(ck['optimizer_state_dict'])
        if scheduler is not None:
            scheduler.load_state_dict(ck['scheduler_state_dict'])
        cl, history, audit = ck['curriculum'], ck['history'], ck['first_step']
        np.random.set_state(ck['np_rng'])
        torch.set_rng_state(ck['cpu_rng'])
        torch.cuda.set_rng_state(ck['gpu_rng'])
        del ck
        if args.validation_selected:
            # latest is committed first: recover a best/history write interrupted after that rename.
            save_selected(model, history, protocol, out)
            atomic_json(history, out / 'history.json')
    def passed_pilot():
        return any(h['validation']['diagnostic']['passed'] for h in history if h['epoch'] in (1, 4, 12))

    if 'validation_gate' in protocol and args.arm == 'apmoe' and len(history) >= 12 and not passed_pilot():
        atomic_json(dict(epoch=12, reason='validation gate unmet'), out / 'pilot_end.json')
        return
    print('Starting at epoch', len(history)+1, 'arm', args.arm, flush=True)
    for epoch in range(len(history)+1, epochs+1):
        if not args.legacy and not modern:
            for group in opt.param_groups:
                group['lr'] = protocol['lr'] * protocol['lr_gamma'] ** sum(epoch > m for m in protocol['lr_milestones'])
        t0 = time.monotonic()
        tier_counts = None
        if cl is not None:
            indices, trajectory, tier_counts = cl.draw(epoch, scores)
            sampler.indices = indices
        else:
            # Separate worker seeding from the RandomSampler so a resumed epoch has the same order.
            loader.sampler.generator = torch.Generator().manual_seed(SEED + epoch)
            indices = torch.randperm(len(train), generator=torch.Generator().manual_seed(SEED + epoch)).numpy()
        model.train()
        torch.backends.cuda.matmul.allow_tf32 = True
        loss_sum = 0.
        contrastive_sum = routing_sum = 0.
        for step, batch in enumerate(loader, 1):
            batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            if args.benchmark and step == 1:
                with torch.no_grad():
                    model.eval()
                    initial = {k: v.item() for k,v in model(batch)['prompt_diagnostics'].items()}
                    model.train()
            losses = model.compute_batch_loss(model(batch))
            loss = losses['total']
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError((epoch, step, value))
            loss.backward()
            if epoch == step == 1:
                groups = {'video': 'model.video_encoder.bert.encoder.layer.5.', 'text': 'model.text_encoder.encoder.layer.5.',
                          'experts': 'experts', 'router': 'moe_proj.', 'cross_mlp': 'cross_mlp.', 'mapper': 'mapper.'}
                if modern:
                    groups['prompt_scale'] = 'prompt_scale'
                    groups.update({f'text_layer_{i}': f'model.text_encoder.encoder.layer.{i}.' for i in range(5,12)})
                for name, prefix in groups.items():
                    norms = [p.grad.detach().norm().item() for k, p in model.named_parameters() if k.startswith(prefix) and p.grad is not None]
                    audit[name] = float(sum(norms))
                    expected = name in ('video', 'text') or name.startswith('text_layer_') or args.arm == 'apmoe'
                    assert math.isfinite(audit[name]) and (audit[name] > 0) == expected, (name, audit)
                assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
                if not args.benchmark:
                    atomic_json(audit, out / 'first_step.json')
            opt.step()
            loss_sum += value
            contrastive_sum += losses['contrastive'].item()
            if 'routing' in losses:
                routing_sum += losses['routing'].item()
            if args.benchmark and step in (1,11):
                torch.cuda.synchronize()
                if step == 1:
                    bench_start = time.monotonic()
                else:
                    train_seconds = time.monotonic() - bench_start
                    eval_start = time.monotonic()
                    metrics = evaluate(model, val, full=False, check_signal=True)
                    seconds = time.monotonic()-eval_start
                    atomic_json(dict(measured_batches=10, train_seconds=train_seconds, val_seconds=seconds,
                                     initial=initial, gradients=audit, smoke_validation=metrics,
                                     epoch1_seconds=train_seconds/10*621 + seconds,
                                     full_pool_epoch_seconds=train_seconds/10*888 + seconds), out.parent/'benchmark.json')
                    return
            if step in (1, 10, 30) or step % 100 == 0:
                print(f'epoch {epoch}/{epochs} step {step}/{len(loader)} loss {value:.4f} elapsed {time.monotonic()-t0:.1f}s', flush=True)
                if os.environ.get('BENCHMARK_MEMORY_REPORT'):
                    free, total = torch.cuda.mem_get_info(0)
                    atomic_json(dict(pid=os.getpid(), epoch=epoch, step=step, elapsed=time.monotonic()-t0,
                                     device=os.environ.get('CUDA_VISIBLE_DEVICES'), board_free=free, board_total=total,
                                     reserved=torch.cuda.memory_reserved(),
                                     peak_reserved=torch.cuda.max_memory_reserved()),
                                Path(os.environ['BENCHMARK_MEMORY_REPORT']))
        print(f'epoch {epoch} validating', flush=True)
        signal = epoch in protocol['validation_signal_epochs'] if modern else not args.legacy
        val_counts = evaluate(model, val, full=dataset != 'tempo', check_signal=signal)
        validation = val_counts[str(protocol.get('validation_count', 992))]
        if args.validation_selected:
            validation['GM'] = validation_key(validation)[1]
        reward = cl.feedback(trajectory, validation) if cl is not None else None
        history.append(dict(epoch=epoch, steps=len(loader), tier_counts=tier_counts,
                            order_sha256=hashlib.sha256(np.asarray(indices, dtype='<i4').tobytes()).hexdigest(),
                            train_loss=loss_sum/len(loader), lr=opt.param_groups[0]['lr'], validation=validation, reward=reward,
                            seconds=time.monotonic()-t0))
        if modern:
            history[-1].update(train_total_loss=loss_sum/len(loader), train_contrastive_loss=contrastive_sum/len(loader),
                               train_routing_loss=routing_sum/len(loader), group_lrs=[g['lr'] for g in opt.param_groups])
            scheduler.step()
        if args.validation_selected:
            history[-1]['best_epoch'] = best_epoch(history)
        torch.save(dict(protocol=protocol, epoch=epoch, model_state_dict=model.state_dict(), optimizer_state_dict=opt.state_dict(),
                        scheduler_state_dict=scheduler.state_dict() if scheduler is not None else None,
                        curriculum=cl, history=history, first_step=audit, np_rng=np.random.get_state(),
                        cpu_rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state()), out / 'latest.tmp')
        os.replace(out / 'latest.tmp', checkpoint)
        if args.validation_selected:
            save_selected(model, history, protocol, out)
        atomic_json(history, out / 'history.json')
        print('EPOCH', json.dumps(history[-1]), flush=True)
        if 'validation_gate' in protocol and args.arm == 'apmoe' and epoch == 12:
            if not passed_pilot():
                atomic_json(dict(epoch=epoch, reason='validation gate unmet'), out / 'pilot_end.json')
                return
    if args.train_only:
        return
    if args.validation_selected:
        evaluate_selected(out, model, protocol, history)
        return
    test = load_dataset(data_root, mode='test', subset='temporal_1k')
    evaluated = evaluate(model, test, full=True)
    record = dict(protocol=protocol, epoch=len(history), total_steps=sum(h['steps'] for h in history),
                  first_step=audit, test=evaluated)
    atomic_json(record, out / 'test.json')
    print('FINAL', json.dumps(record), flush=True)


FIXED_EPOCH_ROOT = ROOT / 'results/tempo_fixed_epoch_seed42'


def evaluate_selected(out, model, protocol, history):
    dataset = protocol['dataset']
    _, sizes, epochs, load_split = BENCHMARKS[dataset]
    if [row['epoch'] for row in history] != list(range(1, epochs + 1)):
        raise ValueError('Both endpoints require a complete validation history')
    test = load_split(str(ROOT / 'all_datasets'), mode='test', subset='temporal_1k')
    if len(test) != sizes[2]:
        raise ValueError(f'Unexpected {dataset} test size {len(test)}')
    selected = best_epoch(history)
    record = dict(protocol=protocol, best_epoch=selected, final_epoch=epochs,
                  total_steps=sum(row['steps'] for row in history), test={})
    for label, filename, epoch in [('best', 'best_model.pth', selected), ('final', 'latest.pth', epochs)]:
        ck = torch.load(out / filename, map_location='cpu')
        if ck['epoch'] != epoch or ck['protocol'] != protocol:
            raise ValueError(f'Unexpected endpoint in {out / filename}')
        model.load_state_dict(ck['model_state_dict'], strict=True)
        del ck
        metrics = evaluate(model, test, full=True)
        for row in metrics.values():
            row['GM'] = validation_key(row)[1]
        record['test'][label] = dict(epoch=epoch, metrics=metrics)
    atomic_json(record, out / 'test.json')
    print(dataset, protocol['arm'], 'test endpoints', record['test'], flush=True)


def serial_fixed_epoch():
    """Use a fresh CUDA process per arm; only evaluate after both trainers exit successfully."""
    from experiments.compare_tempo_full import evaluate_endpoints, save_validation_curves
    for arm in ('none', 'apmoe'):
        subprocess.run([sys.executable, '-u', '-m', 'experiments.tempo_full', '--fixed-epoch', '--train-only',
                        '--arm', arm, '--output', str(FIXED_EPOCH_ROOT/arm)], check=True)
    evaluate_endpoints(FIXED_EPOCH_ROOT)
    histories, tests = {}, {}
    for arm in ('none', 'apmoe'):
        folder = FIXED_EPOCH_ROOT / arm
        histories[arm] = json.loads((folder/'history.json').read_text())
        tests[arm] = json.loads((folder/'test.json').read_text())
    assert all([x['epoch'] for x in h] == list(range(1,51)) for h in histories.values())
    assert all(t['total_steps'] == 37992 and set(t['test']) == {'992','1000'} for t in tests.values())
    assert histories['none'][0]['order_sha256'] == histories['apmoe'][0]['order_sha256']
    comparison = {}
    for n in ('992','1000'):
        off, on = (tests[a]['test'][n] for a in ('none','apmoe'))
        comparison[n] = dict(off=off, on=on, on_minus_off={k:on[k]-v for k,v in off.items()})
    save_validation_curves(histories, FIXED_EPOCH_ROOT/'validation.png')
    atomic_json(dict(seed=SEED, epochs=EPOCHS, steps_per_arm=37992, validation=histories,
                     plot='validation.png', test=comparison), FIXED_EPOCH_ROOT/'comparison.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=['apmoe', 'none'])
    parser.add_argument('--output', type=Path)
    parser.add_argument('--fixed-epoch', action='store_true')
    parser.add_argument('--serial-fixed-epoch', action='store_true')
    parser.add_argument('--validation-selected', action='store_true')
    parser.add_argument('--serial-validation-selected', action='store_true')
    parser.add_argument('--benchmark', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--legacy', action='store_true', help='Use matched-pair prompting and constant learning rate.')
    parser.add_argument('--train-only', action='store_true', help='Withhold test evaluation until the paired run is ready.')
    args = parser.parse_args()
    if (args.fixed_epoch or args.serial_fixed_epoch) and os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
        parser.error('The fixed-epoch protocol requires CUDA_VISIBLE_DEVICES=0')
    if args.validation_selected or args.serial_validation_selected:
        device = os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
        if not device or ',' in device or (device != '0' and torch.cuda.mem_get_info(0)[0] < 12_000_000_000):
            parser.error('Select one GPU; secondary devices require at least 12 GB free')
        if args.legacy or args.fixed_epoch or args.serial_fixed_epoch or args.benchmark:
            parser.error('Choose a single training protocol')
        from experiments.run_benchmarks import run_dataset, train_arm, arm_directory
        if args.serial_validation_selected:
            run_dataset('tempo')
        else:
            if not args.arm or (args.output and args.output.resolve() != arm_directory('tempo', args.arm)):
                parser.error('--validation-selected requires --arm and its dedicated output directory')
            train_arm('tempo', args.arm, train_only=args.train_only)
    elif args.serial_fixed_epoch:
        serial_fixed_epoch()
    else:
        if not args.arm or not args.output:
            parser.error('--arm and --output are required')
        if args.fixed_epoch and (args.legacy or args.output.resolve() != FIXED_EPOCH_ROOT/args.arm):
            parser.error('The fixed-epoch protocol requires its dedicated output directory and protocol')
        if args.benchmark and (not args.fixed_epoch or args.arm != 'apmoe' or args.resume):
            parser.error('The benchmark requires fresh --fixed-epoch --arm apmoe')
        run(args)
