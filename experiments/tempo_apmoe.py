"""Frozen-backbone APMoE comparison on TEMPO. Run from the repo with python -m experiments.tempo_apmoe."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader, Subset

from external.fairseq.examples.MMPT.mmpt.models.mmfusion import MMFusionSeparate
from external.fairseq.examples.MMPT.mmpt.utils import load_config
from package.datasets.tempo import load_dataset
from package.metrics.retrieval import compute_metrics
from package.models import DynaCLIP


def tensor_batch(rows):
    return {key: torch.stack([row[key] for row in rows]) for key in rows[0]
            if isinstance(rows[0][key], torch.Tensor)}


@torch.no_grad()
def evaluate(model, loader, device, pair_batch_size):
    model.eval()
    outputs = [model({k: v.to(device) for k, v in batch.items()}) for batch in loader]
    scores, wins = model.evaluation_scores(outputs, pair_batch_size)
    metrics = compute_metrics(scores.cpu().numpy())
    return {**{k: float(v) for k, v in metrics.items()}, "Atime": 100 * wins.sum().item() / len(wins),
            "samples": len(wins)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", default="all_datasets")
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--pair-batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    config = load_config(SimpleNamespace(taskconfig="external/fairseq/examples/MMPT/projects/retri/videoclip/test_vtt_zs.yaml"))
    config.dataset.bert_name = str(Path("bert-base-uncased").resolve())
    weights = torch.load(args.checkpoint, map_location="cpu")["model_state_dict"]
    config.moe_n_experts, config.prompt_length, config.d_model = weights["experts"].shape
    config.moe_top_k, config.batch_size, config.contrastive_lambda = 4, args.batch_size, 1.
    model = DynaCLIP(config, MMFusionSeparate(config))
    model.load_state_dict(weights, strict=True)
    del weights
    model.to(args.device)
    model.model.requires_grad_(False)
    train = load_dataset(args.data_root, mode="train", subset=None)
    test = load_dataset(args.data_root, mode="test", subset="temporal_1k")
    n = args.steps * args.batch_size
    if not 0 < n <= len(train):
        raise ValueError("Requested training sample count must fit the train split")
    indices = torch.randperm(len(train), generator=torch.Generator().manual_seed(args.seed))[:n].tolist()
    loader_args = dict(batch_size=args.batch_size, num_workers=2, collate_fn=tensor_batch, drop_last=True)
    train_loader = DataLoader(Subset(train, indices), **loader_args)
    test_loader = DataLoader(test, **loader_args)
    record = {"base_checkpoint": str(args.checkpoint.resolve()), "seed": args.seed, "steps": args.steps,
              "batch_size": args.batch_size, "lr": args.lr, "train_samples": n, "split": "test/temporal_1k",
              "pair_batch_size": args.pair_batch_size, "backbone": "frozen", "top_k": config.moe_top_k}
    model.fuse_method = "none"
    record["off"] = evaluate(model, test_loader, args.device, args.pair_batch_size)
    print("APMoE off", record["off"], flush=True)
    model.fuse_method = "apmoe"
    model.train()
    model.model.eval()  # Keep dropout off in the frozen encoder for both conditions.
    trainable = {k: v for k, v in model.named_parameters() if v.requires_grad}
    optimizer = torch.optim.AdamW(trainable.values(), lr=args.lr, weight_decay=0.05)
    checked = ("experts", "mapper", "cross_mlp", "moe_proj")
    for step, batch in enumerate(train_loader, 1):
        batch = {k: v.to(args.device) for k, v in batch.items()}
        optimizer.zero_grad(set_to_none=True)
        loss = model.compute_batch_loss(model(batch))["total"]
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite loss at step {step}")
        loss.backward()
        if step == 1:
            gradients = {name: sum(p.grad.detach().float().norm().item() for k, p in trainable.items()
                                   if k.split(".")[0] == name and p.grad is not None) for name in checked}
            assert all(0 < x < float("inf") for x in gradients.values()), gradients
            assert all(p.grad is None for p in model.model.parameters())
            record["first_step_grad_norms"] = gradients
        optimizer.step()
        if step == 1 or step % 16 == 0:
            print(f"Train step {step}/{args.steps} loss={loss.item():.4f}", flush=True)
    torch.save({"base_checkpoint": record["base_checkpoint"],
                "adapter_state_dict": {k: p.detach().cpu() for k, p in trainable.items()}}, args.output / "apmoe.pth")
    print("Scoring all test query–candidate pairs", flush=True)
    record["on"] = evaluate(model, test_loader, args.device, args.pair_batch_size)
    (args.output / "metrics.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
