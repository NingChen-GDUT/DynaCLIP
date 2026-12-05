"""Verify both fixed-epoch TEMPO endpoints and write their paired test comparison."""
import argparse
import json
import os
from pathlib import Path

import torch

# The training command saves its resumable policy object with the __main__ module.
from experiments.tempo_full import BATCH, EPOCHS, ROOT, EpochCurriculum, atomic_json, build_model, evaluate
from package.models.apmoe import PromptMode
from package.datasets.tempo import load_dataset


def save_validation_curves(histories, path):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(9, 3.5), constrained_layout=True)
    panels = fig.subplots(1, 2)
    for ax, (metric, title) in zip(panels, [('R1', 'Retrieval R@1 (%)'), ('Atime', 'Time-order accuracy (%)')]):
        for arm, label, color in [('none', 'APMoE off', '#215e88'), ('apmoe', 'APMoE on', '#ad5121')]:
            rows = histories[arm]
            ax.plot([r['epoch'] for r in rows], [r['validation'][metric] for r in rows],
                    color=color, lw=1.8, label=label)
        ax.set(title=title, xlabel='Epoch', xlim=(1, EPOCHS), xticks=[1, 10, 20, 30, 40, 50])
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=0.2)
    panels[0].set_ylim(bottom=0)
    panels[0].legend(frameon=False)
    fig.suptitle('TEMPO validation · 992 examples')
    fig.savefig(path, dpi=160)


def evaluate_endpoints(root):
    histories = {arm: json.loads((root / arm / 'history.json').read_text()) for arm in ('none', 'apmoe')}
    if any(len(rows) != EPOCHS for rows in histories.values()):
        raise ValueError('Both fixed-epoch endpoints must exist before opening the test split')
    protocol = json.loads((root / 'apmoe' / 'protocol.json').read_text())
    if 'validation_gate' in protocol and not any(
            r['validation']['diagnostic']['passed'] for r in histories['apmoe'] if r['epoch'] in (1, 4, 12)):
        raise ValueError('The predeclared validation checks did not pass')
    test = load_dataset(str(ROOT / 'all_datasets'), mode='test', subset='temporal_1k')
    for arm, rows in histories.items():
        out = root / arm
        ck = torch.load(out / 'latest.pth', map_location='cpu')
        assert ck['epoch'] == EPOCHS and ck['protocol']['arm'] == arm and ck['history'] == rows
        model = build_model(arm, PromptMode.from_config(ck['protocol'], PromptMode.MATCHED_PAIR).name.lower())
        model.load_state_dict(ck['model_state_dict'], strict=True)
        record = dict(protocol=ck['protocol'], epoch=EPOCHS, first_step=ck['first_step'],
                      total_steps=sum(r['steps'] for r in rows))
        del ck
        record['test'] = evaluate(model, test, full=True)
        atomic_json(record, out / 'test.json')
        del model


def compare(root):
    arms, histories = {}, {}
    for arm in ('none', 'apmoe'):
        folder = root / arm
        arms[arm] = json.loads((folder / 'test.json').read_text())
        histories[arm] = json.loads((folder / 'history.json').read_text())
        assert arms[arm]['epoch'] == EPOCHS and arms[arm]['protocol']['arm'] == arm
        assert [r['epoch'] for r in histories[arm]] == list(range(1, EPOCHS + 1))
        assert sum(r['steps'] for r in histories[arm]) == arms[arm]['total_steps']
    off, on = arms['none'], arms['apmoe']
    assert {k: v for k, v in off['protocol'].items() if k != 'arm'} == {k: v for k, v in on['protocol'].items() if k != 'arm'}
    assert off['total_steps'] == on['total_steps']
    assert histories['none'][0]['order_sha256'] == histories['apmoe'][0]['order_sha256']
    assert [(r['steps']) for r in histories['none']] == [(r['steps']) for r in histories['apmoe']]
    assert all(v == 0 for k, v in off['first_step'].items() if k not in ('video', 'text'))
    assert all(v > 0 for v in on['first_step'].values())
    assert set(on['test']) == set(off['test']) == {'992', '1000'}
    comparison = {}
    for n, metrics in on['test'].items():
        previous = off['test'][n]
        comparison[n] = {'off': previous, 'on': metrics,
                         'on_minus_off': {k: round(v - previous[k], 8) for k, v in metrics.items()}}
    mode = PromptMode.from_config(on['protocol'], PromptMode.MATCHED_PAIR)
    pair_conditioned = mode != PromptMode.MATCHED_PAIR
    result = dict(epochs=EPOCHS, steps_per_arm=on['total_steps'],
                  training_examples_seen_per_arm=BATCH * on['total_steps'],
                  seed=on['protocol']['seed'], base_sha256=on['protocol']['initial_sha256'],
                  test=comparison,
                  adapter_implementation={
                      'dynamic_prompt': 'Linear, GELU, Linear, GELU' if pair_conditioned else 'Linear, GELU, Linear',
                      'training': ('Candidate-specific prompt for every positive and negative, including reversals'
                                   if pair_conditioned else 'One prompt per matched pair, reused for negatives'),
                      'evaluation': 'Recompute prompted text for each candidate video, including negatives',
                      'regularization': f'0.01 * importance variance/mean - {0.001 if mode == PromptMode.UPPER_LAYER else 0.1} * routing entropy',
                  })
    save_validation_curves(histories, root / 'validation.png')
    # Export standalone weight files which do not require the curriculum or its optimizer.
    for arm in arms:
        folder = root / arm
        state = torch.load(folder / 'latest.pth', map_location='cpu')
        assert state['epoch'] == EPOCHS and state['protocol'] == arms[arm]['protocol']
        torch.save(dict(epoch=EPOCHS, model_state_dict=state['model_state_dict'], protocol=state['protocol']),
                   folder / 'model_epoch_50.tmp')
        os.replace(folder / 'model_epoch_50.tmp', folder / 'model_epoch_50.pth')
        del state
    atomic_json(result, root / 'comparison.json')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--evaluate', action='store_true', help='Evaluate both completed arms on the fixed test split')
    args = parser.parse_args()
    if args.evaluate:
        evaluate_endpoints(args.root)
    compare(args.root)
