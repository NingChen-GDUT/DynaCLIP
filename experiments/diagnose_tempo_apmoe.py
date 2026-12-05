"""Measure whether retrieval follows the caption or the video used to generate its prompt."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from experiments.tempo_apmoe import tensor_batch
from experiments.tempo_full import BATCH, ROOT, SEED, EpochCurriculum, atomic_json, build_model
from package.datasets.tempo import load_dataset
from package.metrics.retrieval import compute_metrics


@torch.no_grad()
def diagnose(checkpoint_path, output):
    torch.backends.cuda.matmul.allow_tf32 = False
    model = build_model('apmoe')
    cp = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(cp['model_state_dict'], strict=True)
    epoch = cp['epoch']
    del cp
    model.eval()
    data = load_dataset(str(ROOT / 'all_datasets'), mode='val', subset='temporal_1k')
    indices, seen = [], set()
    for i in np.random.RandomState(SEED).permutation(len(data)):
        video_id = data.data[i]['video']
        if video_id not in seen:
            indices.append(int(i))
            seen.add(video_id)
        if len(indices) == 128:
            break
    assert len(indices) == 128
    loader = DataLoader(Subset(data, indices), batch_size=BATCH, collate_fn=tensor_batch)
    outputs = [model({k: v.cuda() for k, v in batch.items()}) for batch in loader]

    def gather(key):
        return torch.cat([o[key] for o in outputs])

    video = gather('z_video_forward')
    unit_video = model.normalize(video)
    context, caps, masks = (gather(key) for key in ('context_forward', 'caps', 'cmasks'))
    row = torch.arange(len(indices), device=video.device)
    other = row.roll(1)
    assert (row != other).all()
    assert len(torch.unique(video, dim=0)) == len(indices)

    def with_fixed_prompt_video(video_ids, caption_ids):
        parts = []
        for start in range(0, len(row), BATCH):
            vi, qi = video_ids[start:start+BATCH], caption_ids[start:start+BATCH]
            txt, _ = model.forward_apmoe(video[vi], context[qi], caps[qi], masks[qi])
            parts.append(model.normalize(txt))
        return torch.cat(parts) @ unit_video.T

    def report(scores):
        return {k: float(v) for k, v in compute_metrics(scores.cpu().numpy()).items()}

    paired = with_fixed_prompt_video(row, row)
    wrong_caption = with_fixed_prompt_video(row, other)
    wrong_anchor = with_fixed_prompt_video(other, row)
    candidates, _ = model.evaluation_scores(outputs, pair_batch_size=128)
    result = {
        'checkpoint_epoch': epoch, 'split': 'TEMPO val/temporal_1k', 'seed': SEED,
        'n': len(indices), 'dataset_indices': indices,
        'candidate_set': 'one caption and one candidate per distinct video ID; cosine similarity in every condition',
        'permutation': 'one-position cyclic shift after seeded random sampling',
        'fixed_correct_video_correct_caption': report(paired),
        'fixed_correct_video_shuffled_caption': report(wrong_caption),
        'fixed_shuffled_video_correct_caption': report(wrong_anchor),
        'fixed_shuffled_video_top1_follows_prompt_video_pct':
            100 * (wrong_anchor.argmax(-1) == other).float().mean().item(),
        'per_candidate_correct_caption': report(candidates),
        'per_candidate_shuffled_caption': report(candidates[other]),
    }
    atomic_json(result, output)
    print(json.dumps({k:v for k,v in result.items() if k != 'dataset_indices'}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    diagnose(args.checkpoint, args.output)
