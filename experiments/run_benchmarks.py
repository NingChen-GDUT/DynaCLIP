"""Run paired TEMPO, Charades and CharadesEgo experiments serially or within GPU memory budgets."""

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import NamedTuple

import torch

from experiments.tempo_full import (
    BENCHMARKS, ROOT, SEED, atomic_json, best_epoch, build_model, evaluate_selected,
    run, training_protocol,
)

ARMS = ('none', 'apmoe')


def arm_directory(dataset, arm):
    return ROOT / 'results' / BENCHMARKS[dataset][0] / arm


def arguments(dataset, arm, train_only=True):
    return SimpleNamespace(dataset=dataset, arm=arm, output=arm_directory(dataset, arm), validation_selected=True,
                           fixed_epoch=False, legacy=False, resume=True, train_only=train_only, benchmark=False)


@contextmanager
def stage_lock(path):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'Another process is running this stage: {path.parent}') from exc
        yield


def completed_history(args):
    out = args.output
    if not (out / 'history.json').is_file():
        return None
    protocol = training_protocol(args)
    if json.loads((out / 'protocol.json').read_text()) != protocol:
        raise ValueError(f'Existing protocol differs in {out}')
    history = json.loads((out / 'history.json').read_text())
    epochs = [row['epoch'] for row in history]
    if epochs != list(range(1, len(history) + 1)) or len(history) > protocol['epochs']:
        raise ValueError(f'Invalid history in {out}')
    if len(history) == protocol['epochs'] and all((out / key).is_file() for key in ('latest.pth', 'best_model.pth')):
        return history
    return None


def train_arm(dataset, arm, train_only=True):
    args = arguments(dataset, arm, train_only)
    with stage_lock(args.output / '.stage.lock'):
        history = completed_history(args)
        if history is None:
            run(args)
        elif not train_only:
            test_arm(args, history)
        else:
            print('Training complete, skipping', dataset, arm, flush=True)


def completed_test(args, history):
    path = args.output / 'test.json'
    if not path.is_file():
        return False
    result = json.loads(path.read_text())
    protocol = training_protocol(args)
    n = BENCHMARKS[args.dataset][1][2]
    endpoints = {'best': best_epoch(history), 'final': protocol['epochs']}
    if (result['protocol'] != protocol or result['best_epoch'] != endpoints['best']
            or result['final_epoch'] != endpoints['final']
            or any(result['test'][k]['epoch'] != e or set(result['test'][k]['metrics']) != {str(n//32*32), str(n)}
                   for k, e in endpoints.items())):
        raise ValueError(f'Incompatible endpoint file {path}')
    return True


def test_arm(args, history):
    protocol = training_protocol(args)
    if completed_test(args, history):
        print('Test complete, skipping', args.dataset, args.arm, flush=True)
        return
    evaluate_selected(args.output, build_model(args.arm, prompt_mode='upper_layer'), protocol, history)


def subprocess_stage(dataset, arm, stage):
    cmd = [sys.executable, '-u', '-m', 'experiments.run_benchmarks',
           '--dataset', dataset, '--arm', arm, '--stage', stage]
    print('Starting', dataset, arm, stage, flush=True)
    subprocess.run(cmd, check=True, cwd=str(ROOT))


def run_dataset(dataset):
    root = arm_directory(dataset, 'none').parent
    with stage_lock(root / '.serial.lock'):
        for arm in ARMS:
            subprocess_stage(dataset, arm, 'train')
        for arm in ARMS:
            subprocess_stage(dataset, arm, 'test')

        return summarize_dataset(dataset)


def summarize_dataset(dataset):
    root = arm_directory(dataset, 'none').parent
    histories, tests = {}, {}
    for arm in ARMS:
        args = arguments(dataset, arm)
        histories[arm] = completed_history(args)
        tests[arm] = json.loads((args.output / 'test.json').read_text())
    if histories['none'][0]['order_sha256'] != histories['apmoe'][0]['order_sha256']:
        raise ValueError('First-epoch sampling differs between arms')
    if dataset != 'tempo' and ([r['order_sha256'] for r in histories['none']] !=
                               [r['order_sha256'] for r in histories['apmoe']]):
        raise ValueError('Full-split epoch orders differ between arms')
    comparison = {}
    for endpoint in ('best', 'final'):
        off, on = (tests[arm]['test'][endpoint]['metrics'] for arm in ARMS)
        comparison[endpoint] = {
            n: dict(none=row, apmoe=on[n], apmoe_minus_none={k: on[n][k] - v for k, v in row.items()})
            for n, row in off.items()
        }
    summary = dict(dataset=dataset, seed=SEED, best_epoch={arm: t['best_epoch'] for arm,t in tests.items()},
                   final_epoch=BENCHMARKS[dataset][2], test=comparison)
    atomic_json(dict(summary, validation=histories), root / 'comparison.json')
    return summary


# Decimal GB, matching the board measurements. The driver context, cuBLAS and
# non-PyTorch allocations are outside set_per_process_memory_fraction.
GB = 10**9
LIMIT = 21 * GB
# The measured board footprint also includes ~1.7 GB outside the first
# APMoE allocator. Reserve that headroom before admitting a co-resident arm.
ALLOCATOR = {'apmoe': 11 * GB, 'none': 5600_000_000}
NEW_CONTEXT = 1400_000_000
ACTIVE_MARGIN = 750_000_000
RETRY_SOLO = 75
LIGHT_MIN_FREE = 4500_000_000
LIGHT_CAP = 3200_000_000
LIGHT_HEADROOM = 1800_000_000


class Job(NamedTuple):
    dataset: str
    arm: str
    stage: str


@dataclass
class Worker:
    job: Job
    process: subprocess.Popen
    device: str
    cap: int
    report: Path

    def reserved_after_warmup(self):
        if self.job.stage != 'train' or not self.report.is_file():
            return None
        sample = json.loads(self.report.read_text())
        if sample['pid'] != self.process.pid or sample['step'] < 10:
            return None
        return sample['reserved']


def ready_jobs(done, running):
    ready = []
    for stage in ('test', 'train'):
        for ds in BENCHMARKS:
            if stage == 'test' and any(Job(ds, arm, 'train') not in done for arm in ARMS):
                continue
            for arm in ARMS:
                job = Job(ds, arm, stage)
                if job not in done and job not in running:
                    ready.append(job)
    return ready


def primary_queue(done, running, fallback):
    """Finish each dataset's two tests before moving the heavy lane to the next dataset."""
    dataset = next((ds for ds in BENCHMARKS if any(Job(ds, a, 'test') not in done for a in ARMS)), None)
    return [j for j in ready_jobs(done, running) if j.dataset == dataset
            and (j.stage == 'test' or j.arm == 'apmoe' or j in fallback)]


def secondary_slot(device, index, done, active, fallback, workers, log_memory):
    peer = next((w for w in active.values() if w.device == device), None)
    pending = [Job(ds, 'none', 'train') for ds in BENCHMARKS]
    job = peer.job if peer else next((j for j in pending if j not in done and j not in active
                                      and j not in fallback), None)
    if job is None or (not peer and len(active) >= workers):
        return
    try:
        free, total = torch.cuda.mem_get_info(index)
        if log_memory:
            print(f'GPU {device} used={(total-free)/GB:.2f} GB free={free/GB:.2f} GB '
                  f'PIDs={[peer.process.pid] if peer else []}', flush=True)
        if peer and free >= 600_000_000:
            return
        if not peer and free >= LIGHT_MIN_FREE:
            cap = min(LIGHT_CAP, free - LIGHT_HEADROOM)
            print(f'ADMIT {job} GPU={device} measured free={free/GB:.2f} GB', flush=True)
            active[job] = launch(job, device, cap)
            return
        reason = f'free={free/GB:.2f} GB'
    except (OSError, RuntimeError) as exc:
        reason = str(exc)
    if peer:
        stop_worker(peer)
        del active[job]
    fallback.add(job)
    print(f'FALLBACK {job} from GPU {device} to primary queue: {reason}', flush=True)


def admission(device, used, total, job, cap, peers, exclusive, idle_used):
    """Project board usage up to every worker's allocator ceiling using actual GPU-wide usage."""
    if len(peers) >= 2 or (peers and (exclusive or any(p.job.arm == job.arm == 'apmoe' for p in peers))):
        return False
    if device != '0' and total - used < 12 * GB:
        return False
    projected = used + cap + NEW_CONTEXT
    for peer in peers:
        reserved = peer.reserved_after_warmup()
        if reserved is None:
            return False
        projected += max(0, peer.cap - reserved) + ACTIVE_MARGIN
    ceiling = idle_used + cap + NEW_CONTEXT + sum(p.cap + NEW_CONTEXT for p in peers)
    return max(projected, ceiling) <= min(LIMIT - 250_000_000, total - GB)


def launch(job, device, cap):
    folder = arm_directory(job.dataset, job.arm)
    folder.mkdir(exist_ok=True, parents=True)
    report = folder / 'parallel_memory.json'
    path = folder.parent / (job.arm + '.log')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, BENCHMARK_ALLOCATOR_BYTES=str(cap),
               BENCHMARK_MEMORY_REPORT=str(report))
    cmd = [sys.executable, '-u', '-m', 'experiments.run_benchmarks',
           '--dataset', job.dataset, '--arm', job.arm, '--stage', job.stage]
    with path.open('a', buffering=1) as log:
        print(f'\n{time.strftime("%F %T")} {job.stage} GPU {device}, allocator limit {cap/GB:.2f} GB', file=log)
        child = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True, stdin=subprocess.DEVNULL)
    print(f'START {job.dataset}/{job.arm} {job.stage} PID={child.pid} GPU={device} log={path}', flush=True)
    return Worker(job, child, device, cap, report)


def stop_worker(worker):
    if worker.process.poll() is None:
        try:
            os.killpg(worker.process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        worker.process.wait()


def stage_done(job):
    args = arguments(job.dataset, job.arm)
    history = completed_history(args)
    return history is not None and (job.stage == 'train' or completed_test(args, history))


def parallel_run(devices, workers):
    with ExitStack() as locks:
        locks.enter_context(stage_lock(ROOT / 'results/.all_benchmarks.lock'))
        for ds in BENCHMARKS:
            locks.enter_context(stage_lock(arm_directory(ds, 'none').parent / '.serial.lock'))
        run_slots(devices, workers)


def run_slots(devices, workers):
    if torch.cuda.device_count() != len(devices):
        raise ValueError(f'CUDA cannot resolve all requested devices {devices}')
    local_index = {token: i for i, token in enumerate(devices)}
    preferred = sorted(devices, key=lambda token: token != '0')
    dedicated = len(preferred) == 2
    done = {Job(ds, arm, st) for ds in BENCHMARKS for arm in ARMS for st in ('train', 'test')
            if stage_done(Job(ds, arm, st))}
    for job in sorted(done):
        print('SKIP', *job, flush=True)
    active, exclusive, summaries, idle_used = {}, set(), {}, {}
    fallback = set()
    last_report = 0.
    try:
        while True:
            for job, worker in list(active.items()):
                status = worker.process.poll()
                if status is None:
                    continue
                del active[job]
                if dedicated and worker.device == preferred[1]:
                    try:
                        if status or not stage_done(job):
                            raise RuntimeError(f'exit status {status}, training stage incomplete')
                    except (ValueError, KeyError, OSError, RuntimeError) as exc:
                        fallback.add(job)
                        print(f'FALLBACK {job} from GPU {worker.device} to primary queue: {exc}', flush=True)
                        continue
                    done.add(job)
                    print('DONE', *job, flush=True)
                    continue
                if status == RETRY_SOLO and job not in exclusive:
                    exclusive.add(job)
                    print('Retry alone from latest committed epoch:', job, flush=True)
                    continue
                if status or not stage_done(job):
                    raise RuntimeError(f'{job} ended with status {status}; see its arm log')
                done.add(job)
                print('DONE', *job, flush=True)
            for ds in BENCHMARKS:
                if ds not in summaries and all(Job(ds, a, 'test') in done for a in ARMS):
                    summaries[ds] = summarize_dataset(ds)
                    print('COMPARISON', ds, flush=True)
            if len(summaries) == len(BENCHMARKS):
                atomic_json(summaries, ROOT / 'results/all_benchmarks_summary.json')
                return
            now = time.monotonic()
            for device in preferred:
                if dedicated and device == preferred[1]:
                    secondary_slot(device, local_index[device], done, active, fallback, workers,
                                   now - last_report >= 30)
                    continue
                free, total = torch.cuda.mem_get_info(local_index[device])
                used = total - free
                peers = [w for w in active.values() if w.device == device]
                if not peers:
                    idle_used[device] = used
                if now - last_report >= 30:
                    pids = [w.process.pid for w in peers]
                    print(f'GPU {device} used={used/GB:.2f} GB free={free/GB:.2f} GB PIDs={pids}', flush=True)
                # External allocations are beyond our allocator caps. Give back our last slot if they grow.
                if peers and used >= LIMIT - 100_000_000:
                    victim = peers[-1]
                    stop_worker(victim)
                    del active[victim.job]
                    exclusive.add(victim.job)
                    print('Released slot for board headroom; will resume', victim.job, flush=True)
                    continue
                if len(active) >= workers or (dedicated and peers) or any(w.job in exclusive for w in peers):
                    continue
                queue = primary_queue(done, active, fallback) if dedicated else ready_jobs(done, active)
                for job in queue:
                    cap = 16 * GB if job in exclusive else ALLOCATOR[job.arm]
                    if admission(device, used, total, job, cap, peers, job in exclusive, idle_used[device]):
                        print(f'ADMIT {job} GPU={device}, measured {used/GB:.2f}/{total/GB:.2f} GB used',
                              flush=True)
                        active[job] = launch(job, device, cap)
                        break
            if now - last_report >= 30:
                last_report = now
            time.sleep(1)
    finally:
        for worker in active.values():
            stop_worker(worker)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument('--run-all', action='store_true')
    choice.add_argument('--dataset', choices=BENCHMARKS)
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--stage', choices=['train', 'test'], default='train')
    parser.add_argument('--parallel', action='store_true', help='Schedule all three datasets within per-GPU limits')
    parser.add_argument('--devices', help='Visible CUDA devices, e.g. 0,1 for dedicated heavy/light lanes')
    parser.add_argument('--workers', type=int, default=2, help='Maximum total concurrent workers in parallel mode')
    args = parser.parse_args()
    if args.devices is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.devices
    devices = os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0').split(',')
    if not all(devices) or len(set(devices)) != len(devices):
        parser.error('Select distinct CUDA devices')
    if args.parallel:
        if args.dataset or args.arm or args.stage != 'train' or args.workers < 1:
            parser.error('--parallel requires the full suite and a positive worker count')
        def shutdown(signum, frame):
            raise SystemExit(128 + signum)
        signal.signal(signal.SIGTERM, shutdown)
        parallel_run(devices, args.workers)
        return
    if len(devices) != 1 or not (args.run_all or args.dataset):
        parser.error('Select one CUDA device and --dataset or --run-all, or use --parallel')
    secondary_light = devices[0] != '0' and args.arm == 'none' and args.stage == 'train'
    if devices[0] != '0':
        free, _ = torch.cuda.mem_get_info(0)
        minimum = LIGHT_MIN_FREE if secondary_light else 12 * GB
        if free < minimum:
            parser.error(f'The selected GPU has {free/GB:.2f} GB free; this stage requires {minimum/GB:g} GB')
    if 'BENCHMARK_ALLOCATOR_BYTES' in os.environ:
        cap = int(os.environ['BENCHMARK_ALLOCATOR_BYTES'])
        _, total = torch.cuda.mem_get_info(0)
        if secondary_light:
            cap = min(cap, LIGHT_CAP, free - LIGHT_HEADROOM)
        torch.cuda.set_per_process_memory_fraction(cap / total, 0)
    if args.run_all:
        if args.arm or args.stage != 'train':
            parser.error('--run-all runs both arms and both stages')
        with stage_lock(ROOT / 'results/.all_benchmarks.lock'):
            summaries = {ds: run_dataset(ds) for ds in BENCHMARKS}
            atomic_json(summaries, ROOT / 'results/all_benchmarks_summary.json')
    elif not args.arm:
        run_dataset(args.dataset)
    elif args.stage == 'train':
        train_arm(args.dataset, args.arm)
    else:
        options = arguments(args.dataset, args.arm)
        with stage_lock(options.output / '.stage.lock'):
            history = completed_history(options)
            if history is None:
                parser.error('Train all epochs before evaluating endpoints')
            test_arm(options, history)


if __name__ == '__main__':
    try:
        main()
    except RuntimeError as exc:
        if 'BENCHMARK_ALLOCATOR_BYTES' in os.environ and 'out of memory' in str(exc).lower():
            print(f'Worker exhausted its slot allocation: {exc}', file=sys.stderr, flush=True)
            sys.exit(RETRY_SOLO)
        raise
