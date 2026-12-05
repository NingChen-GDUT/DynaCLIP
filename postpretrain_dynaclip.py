"""Post-pretraining for DynaCLIP with curriculum learning and APPO."""

import os
import torch
from pathlib import Path
from torch.utils.data import DataLoader, Subset
from termcolor import colored
import numpy as np
from tqdm import tqdm
import math
import warnings
from datetime import datetime
import wandb
from external.utils_videoclip import load_videoclip_model
import package.datasets as datasets
import package.datasets_CL as datasets_CL
from package.utils.log import print_update, print_retrieval_metrics_for_csv
from package.curriculum_learning import CurriculumLearningModule
from package.models.apmoe import PromptMode
from package.models.dynaclip import DynaCLIP
from package.metrics.retrieval import compute_metrics
from experiments.tempo_full import (EpochCurriculum, aligned_optimizer, atomic_checkpoint,
                                    train_collate, validation_key)
import random
warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

os.environ['PYTHONHASHSEED'] = str(seed)

def check_args(args):
    """Checks validity of arguments."""
    
    if args.eval_subset is None:
        args.eval_subset = "v2.0" if args.dataset == "synthetic" else "temporal_1k"
    if not args.only_eval and args.eval_split != "val":
        raise ValueError("Training selects checkpoints on val. Use --only_eval for test.")
    if args.use_appo and not args.use_CL:
        raise ValueError("--use_appo requires --use_CL")
    if not (0 < args.clr <= 1 and args.dis >= 0 and args.growth_interval_epochs >= 1):
        raise ValueError("Invalid curriculum schedule")
    if args.only_eval:
        args.only_train = False
    if args.only_train:
        args.only_eval = False
    
    if args.dataset == "synthetic":
        assert args.eval_split == "test", \
            f"Not a valid split(={args.eval_split}) for synthetic dataset."\
    
    if args.dataset == "synthetic" and args.eval_split == "test":
        assert args.eval_subset in ["v2.0"], \
            f"Not a valid subset(={args.eval_subset}) for synthetic dataset."\
                "Only --subset v2.0 is supported."
    
    if args.dataset == "tempo" and args.eval_split in ["val", "test"]:
        assert args.eval_subset in ["temporal_1k"], \
            f"Not a valid subset(={args.eval_subset}) for tempo dataset."\
                "Only --subset temporal_1k is supported."

    if args.dataset in ["activitynet", "charades", "charadesego"]:
        assert args.eval_split in ["val", "test"], f"Invalid split for {args.dataset}"

    return args


def update_config(config, args):
    config.apmoe_mode = args.apmoe_mode
    config.train_pair_batch_size = args.pair_batch_size
    config.suffix_bf16 = True
    config.saved_pair_tokens = 32768
    config.lr = args.lr
    # config.contrastive_lambda = args.w_contrastive
    config.contrastive_lambda = 1.0
    # config.temporal_lambda = args.w_temporal
    config.batch_size = args.batch_size
    config.epoch = args.epochs
    config.freeze_layers = args.freeze_layers
    config.video_freeze_layers = args.video_freeze_layers
    config.text_freeze_layers = args.text_freeze_layers
    # config.no_reverse = args.no_reverse
    config.alpha_same = args.alpha_same
    config.alpha_cross = args.alpha_cross
    config.beta = args.beta

    config.moe_n_experts = args.moe_n_experts
    config.moe_top_k = args.moe_top_k
    config.prompt_length = args.prompt_length
    config.noise_std = args.noise_std
    config.temperature = args.temperature
    config.fuse_method = "apmoe" if args.fuse_method == "mope" else args.fuse_method
    return config


def freeze_required_layers(model, args):

    # freeze layers (these layers are frozen by default)
    modules_to_freeze = [
        model.video_encoder.bert.encoder.layer[:args.video_freeze_layers],
        model.text_encoder.encoder.layer[:args.text_freeze_layers],
        model.video_encoder.bert.embeddings.word_embeddings,
        model.text_encoder.embeddings.word_embeddings,
    ]

    if args.freeze_videomlp:
        print(">>> Freezing video MLP")
        modules_to_freeze += [model.video_encoder.videomlp]

    if args.freeze_pooler:
        print(">>> Freezing pooler for video/text")
        modules_to_freeze += [
            model.video_encoder.bert.pooler,
            model.text_encoder.pooler,
        ]

    if args.freeze_pos_emb:
        print("\n>>> Freezing positional embeddings")
        modules_to_freeze.extend([
            model.video_encoder.bert.embeddings.position_embeddings,
            model.text_encoder.embeddings.position_embeddings,
        ])

        if args.remove_pos_emb:
            print(">>> Removing positional embeddings")
            # also set them to 0
            model.video_encoder.bert.embeddings.position_embeddings.weight.data.fill_(0)
            model.text_encoder.embeddings.position_embeddings.weight.data.fill_(0)
            print(">>> Positional embeddings set to 0")
            print(model.video_encoder.bert.embeddings.position_embeddings.weight.data)

    for module in modules_to_freeze:
        for param in module.parameters():
            param.requires_grad = False
    
    # sanity check
    print(">>> Parameters to train:")
    for name, params in model.named_parameters():
        if params.requires_grad:
            print(name, params.shape)

    return model


# Compatibility with earlier training scripts.
CurriculumManager = CurriculumLearningModule


def collate_fn(batch):
    """Collate sample dictionaries, stacking tensor values by key."""
    collated = {}
    for key in batch[0]:
        samples = [sample[key] for sample in batch]
        if isinstance(samples[0], torch.Tensor):
            collated[key] = torch.stack(samples, dim=0)
        elif isinstance(samples[0], dict):
            collated[key] = {}
            for sub_key in samples[0]:
                sub_samples = [sample[key][sub_key] for sample in batch]
                if isinstance(sub_samples[0], torch.Tensor):
                    collated[key][sub_key] = torch.stack(sub_samples, dim=0)
                else:
                    collated[key][sub_key] = sub_samples
        else:
            collated[key] = samples
    return collated

def move_to_device(batch, device):
    """Move tensors in the batch to the target device."""
    if isinstance(batch, dict):
        return {k: move_to_device(v, device) for k, v in batch.items()}
    elif isinstance(batch, torch.Tensor):
        return batch.to(device)
    else:
        return batch

def build_parser():
    # read arguments
    import argparse
    parser = argparse.ArgumentParser("Train a model")
    
    # Model args
    parser.add_argument(
        "--model", type=str.lower, default="dynaclip",
        choices=["dynaclip", "videoclip"],
    )
    parser.add_argument(
        "--config", type=str,
        default="external/fairseq/examples/MMPT/"\
            "projects/retri/videoclip/test_vtt_zs.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--freeze_videomlp", action="store_true",
        help="Freeze video MLP",
    )
    parser.add_argument(
        "--freeze_pooler", action="store_true",
        help="Freeze pooler for both video/text",
    )
    parser.add_argument(
        "--freeze_pos_emb", action="store_true",
        help="Freeze positional embeddings or not",
    )
    parser.add_argument(
        "--freeze_layers", type=int, default=5,
        help="Number of layers to freeze",
    )
    parser.add_argument(
        "--video_freeze_layers", type=int, default=5,
        help="Number of layers to freeze in video transformer",
    )
    parser.add_argument(
        "--text_freeze_layers", type=int, default=5,
        help="Number of layers to freeze in text transformer",
    )
    parser.add_argument(
        "--alpha_same", type=float, default=1.0,
        help="Alpha for same-sample time-reversal",
    )
    parser.add_argument(
        "--alpha_cross", type=float, default=1.0,
        help="Alpha for cross-sample time-reversal",
    )
    parser.add_argument(
        "--beta", type=float, default=1.0,
        help="Beta for the contrastive loss",
    )
    parser.add_argument(
        "--remove_pos_emb", action="store_true",
        help="Remove positional embeddings at all",
    )
    parser.add_argument(
        "-c","--ckpt_path", type=str,
        default=None,
        help="Path to checkpoint (only used for evaluation)",
    )

    # Dataset args
    parser.add_argument(
        "--dataset", type=str, default="tempo",
        help="Dataset name", 
        choices=["tempo", "synthetic", "activitynet", "charades", "charadesego"]
    )
    parser.add_argument(
        "--data_root", type=str, required=True,
    )
    parser.add_argument(
        "--eval_split", type=str, default="val",
        help="Split name for validation dataset", choices=["val", "test"],
    )
    parser.add_argument(
        "--eval_subset", type=str, default=None,
        help="Subset name for validation dataset",
    )

    # Optimization and other args
    parser.add_argument(
        "--lr", type=float, default=5.0e-06,
        help="Learning rate",
    )
    parser.add_argument(
        "--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu",
    help="Device to use for training (e.g., 'cuda:0', 'cpu')",
    )
    parser.add_argument(
        "--batch_size", type=int, default=32,
        help="Batch size",
    )
    parser.add_argument(
        "--epochs", type=int, default=50,
        help="Number of epochs",
    )
    parser.add_argument(
        "--no_wandb", action="store_true",
        help="Force not to use wandb",
    )
    parser.add_argument(
        "--overfit_batches", type=float, default=0.0,
        help="Overfit batches",
    )
    parser.add_argument(
        "--suffix", type=str, default="",
        help="Suffix to add to the name of the run",
    )
    parser.add_argument(
        "--save_every", type=int, default=5,
        help="Save every n epochs",
    )
    parser.add_argument(
        "--only_eval", action="store_true",
        help="Only evaluate the model",
    )
    parser.add_argument(
        "--only_train", action="store_true",
        help="Only train the model",
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Debug mode",
    )
    parser.add_argument(
        "--use_CL", action="store_true",
        help="Determine whether to use curriculum learning",
    )
    parser.add_argument(
        "--clr", type=float, default=0.7,
        help="Curriculum learning_rate",
    )
    parser.add_argument(
        "--dis", type=float, default=0.1,
        help="Data increment rate",
    )
    parser.add_argument(
        '--policy_lr', type=float, default=1e-4, 
        help='Policy network learning rate'
    )
    parser.add_argument(
        '--gae_lambda', type=float, default=0.95,
        help='GAE discount factor'
    )
    parser.add_argument(
        '--entropy_coef', type=float, default=0.01,
        help='Policy entropy regularization coefficient'
    )
    parser.add_argument(
        '--use_appo', action='store_true',
        help='Enable APPO optimization'
    )
    parser.add_argument(
        '--appo_beta', type=float, default=0.2,
        help='KL penalty coefficient for APPO'
    )
    parser.add_argument(
        '--gamma', type=float, default=0.99
    )
    parser.add_argument(
        '--validate-interval',type=int,default=10,  
        help='Number of steps between policy updates based on validation metrics'
    )
    parser.add_argument(
        '--clip_epsilon', type=float, default=0.2,
        help='PPO clipped ratio range'
    )
    parser.add_argument(
        '--kl_beta', type=float, default=0.2,
        help='KL divergence penalty coefficient'
    )
    parser.add_argument(
        "--moe_n_experts", type=int, default=16
    )
    parser.add_argument(
        "--moe_top_k", type=int, default=4
    )
    parser.add_argument(
        "--prompt_length", type=int, default=10
    )
    parser.add_argument(
        "--temperature", type=float, default=0.1
    )
    parser.add_argument(
        "--noise_std", type=float, default=1e-3
    )
    parser.add_argument(
        "--fuse_method", type=str.lower, default="apmoe", choices=["apmoe", "none", "mope", "late_concat"]
    )
    parser.add_argument("--pair_batch_size", type=int, default=128,
                        help="Number of query-video pairs per forward pass during APMoE retrieval evaluation")
    parser.add_argument("--apmoe-mode", choices=[mode.name.lower() for mode in PromptMode],
                        default="upper_layer", help="Where and how to condition text on the video")
    parser.add_argument("--apmoe_lr", type=float, default=2e-5)
    parser.add_argument("--growth_interval_epochs", type=int, default=15)
    return parser


def epoch_train_loader(dataset, args, epoch, curriculum=None, scores=None, workers=4):
    """Create the shuffled loader for exactly this epoch's eligible samples."""
    trajectory = None
    if args.use_CL:
        growth = (epoch - 1) // args.growth_interval_epochs
        count = min(len(dataset), int(round(args.clr + args.dis * growth, 10) * len(dataset)))
        if curriculum is not None:
            thresholds = (4., 6.) if args.dataset in ('charades', 'charadesego') else (5., 7.)
            indices, trajectory, _ = curriculum.draw(epoch, scores, count, args.batch_size, args.epochs, thresholds)
        else:
            indices = range(count)
        dataset = Subset(dataset, indices)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=args.use_CL,
                        collate_fn=train_collate, num_workers=workers,
                        generator=torch.Generator().manual_seed(seed + epoch))
    if not len(loader):
        raise ValueError("The current training pool cannot form a batch")
    return loader, trajectory


@torch.no_grad()
def evaluate_epoch(model, loader, device, pair_batch_size):
    model.eval()
    torch.backends.cuda.matmul.allow_tf32 = False
    outputs, loss_sum, count = [], 0., 0
    for batch in tqdm(loader, desc="Validation", unit="batch"):
        result = model(move_to_device(batch, device))
        size = len(batch['caps'])
        loss_sum += model.compute_batch_loss(result)['total'].item() * size
        count += size
        outputs.append(result)
    scores, wins = model.evaluation_scores(outputs, pair_batch_size)
    metrics = {k: float(v) for k, v in compute_metrics(scores.cpu().numpy()).items()}
    metrics['Atime'] = 100 * wins.sum().item() / count if wins is not None else 0.
    metrics['GM'] = validation_key(metrics)[1]
    print_retrieval_metrics_for_csv(metrics, scale=1.)
    print_update(f"Validation loss {loss_sum/count:.4f}, Atime {metrics['Atime']:.3f}, GM {metrics['GM']:.4f}")
    return metrics, loss_sum/count


def main(argv=None):
    args = check_args(build_parser().parse_args(argv))
    timestamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    if not args.no_wandb:
        wandb.init(project="testoftime", config=vars(args), name=f"CL-{args.dataset}-{timestamp}")
    load_dataset = getattr(datasets, f"load_{args.dataset}_dataset")
    val = load_dataset(args.data_root, mode=args.eval_split, subset=args.eval_subset)
    if args.debug:
        val = Subset(val, range(min(500, len(val))))
    valid_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False, drop_last=True,
                              collate_fn=collate_fn, num_workers=4)
    config, backbone = load_videoclip_model(cfg_path=args.config)
    model = DynaCLIP(update_config(config, args), freeze_required_layers(backbone, args))
    ck = {}
    if args.ckpt_path:
        ck = torch.load(args.ckpt_path, map_location='cpu')
        model.load_checkpoint_weights(ck)
    device = torch.device(args.device)
    model.to(device)
    if model.fuse_method != 'apmoe':
        for name, p in model.named_parameters():
            if not name.startswith('model.'):
                p.requires_grad_(False)
    if args.only_eval:
        metrics, _ = evaluate_epoch(model, valid_loader, device, args.pair_batch_size)
        if not args.no_wandb:
            wandb.log(metrics)
            wandb.finish()
        return

    scores = None
    curriculum = None
    if args.use_CL:
        load_scored = getattr(datasets_CL, f"load_{args.dataset}_dataset")
        train = load_scored(args.data_root, mode='train', subset=None, train_use_CL=True, clr=1.)
        if args.debug:
            train.data = train.data[:1000]
        scores = np.array([row['Total Score'] for row in train.data])
        if args.use_appo:
            curriculum = EpochCurriculum(seed, args.growth_interval_epochs)
            curriculum.optimizer.param_groups[0]['lr'] = args.policy_lr
            curriculum.gamma, curriculum.gae_lambda = args.gamma, args.gae_lambda
            curriculum.clip, curriculum.kl, curriculum.entropy = args.clip_epsilon, args.appo_beta, args.entropy_coef
    else:
        train = load_dataset(args.data_root, mode='train', subset=None)
        if args.debug:
            train = Subset(train, range(min(1000, len(train))))
    optimizer, scheduler = aligned_optimizer(model, args.lr, args.apmoe_lr)
    base = Path(__file__).resolve().parent / 'results' / 'postpretrain'
    folder = base / f'{args.dataset}_{model.fuse_method}_{timestamp}'
    start_epoch, best = 1, None
    if ck.get('postpretrain_format') == 3:
        previous = Path(args.ckpt_path).resolve().parent
        # Resume our own run in place. Copied checkpoints start a new selection history.
        if previous.parent == base:
            folder = previous
            best = ck['best_key']
        start_epoch = ck['epoch'] + 1
        optimizer.load_state_dict(ck['optimizer_state_dict'])
        scheduler.load_state_dict(ck['scheduler_state_dict'])
        curriculum = ck['curriculum']
        np.random.set_state(ck['np_rng'])
        torch.set_rng_state(ck['cpu_rng'])
        if device.type == 'cuda' and ck['gpu_rng'] is not None:
            torch.cuda.set_rng_state(ck['gpu_rng'], device)
    elif args.ckpt_path:
        print_update("Loaded historical weights; initialized the aligned AdamW parameter groups")
    del ck
    folder.mkdir(parents=True, exist_ok=True)
    print_update(f"Checkpoints: {folder}")
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        torch.backends.cuda.matmul.allow_tf32 = True
        loader, trajectory = epoch_train_loader(train, args, epoch, curriculum, scores)
        sums = dict(total=0., contrastive=0., routing=0.)
        count = 0
        progress = tqdm(loader, desc=f"Epoch [{epoch}/{args.epochs}] Training", unit="batch")
        for batch in progress:
            optimizer.zero_grad(set_to_none=True)
            losses = model.compute_batch_loss(model(move_to_device(batch, device)))
            if not torch.isfinite(losses['total']):
                raise FloatingPointError(f'Non-finite training loss in epoch {epoch}')
            losses['total'].backward()
            optimizer.step()
            size = len(batch['caps'])
            count += size
            for key, value in losses.items():
                sums[key] += value.item() * size
            progress.set_postfix(contrastive=losses['contrastive'].item(), routing=float(losses.get('routing', 0.)))
        train_log = {'train_' + key + '_loss': val/count for key, val in sums.items()}
        print_update(f"Epoch {epoch}: {train_log}")
        metrics, val_loss = evaluate_epoch(model, valid_loader, device, args.pair_batch_size)
        if curriculum is not None:
            curriculum.feedback(trajectory, metrics)
        if not args.no_wandb:
            wandb.log(dict(train_log, epoch=epoch, val_loss=val_loss,
                           **{'epoch/val/metric_' + k: v for k, v in metrics.items()}))
        scheduler.step()
        key = validation_key(metrics)
        improved = best is None or key > best
        if improved:
            best = key
        if improved or epoch % args.save_every == 0:
            state = dict(postpretrain_format=3, epoch=epoch, best_key=best, val_loss=val_loss,
                         validation=metrics, model_state_dict=model.state_dict(), curriculum=curriculum,
                         optimizer_state_dict=optimizer.state_dict(), scheduler_state_dict=scheduler.state_dict(),
                         cpu_rng=torch.get_rng_state(), np_rng=np.random.get_state(),
                         gpu_rng=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None)
            if improved:
                atomic_checkpoint(state, folder / 'best_model.pth')
                print_update(f"Best validation GM {metrics['GM']:.4f} at epoch {epoch}")
            if epoch % args.save_every == 0:
                atomic_checkpoint(state, folder / f'model_epoch_{epoch}.pth')
                print_update(f"Saved periodic checkpoint at epoch {epoch}")
    if not args.no_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
