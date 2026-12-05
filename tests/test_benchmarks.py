import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

import numpy as np
from omegaconf import OmegaConf
import torch
from torch.utils.data import RandomSampler, Subset

import postpretrain_dynaclip as main_entry
from experiments import tempo_full as trainer
from experiments.run_benchmarks import arguments, completed_history
from package.datasets import charades, charadesego


class TestBenchmarkProtocol(unittest.TestCase):
    def test_main_defaults_and_epoch_loader(self):
        args = main_entry.build_parser().parse_args(['--data_root', 'unused', '--use_CL'])
        cfg = main_entry.update_config(OmegaConf.create(), args)
        self.assertEqual((cfg.fuse_method, cfg.apmoe_mode, cfg.lr, args.apmoe_lr), ('apmoe', 'upper_layer', 5e-6, 2e-5))
        args.batch_size = 8
        data = [{'index': torch.tensor(i), 'caps': torch.tensor([i]), 'cmasks': torch.ones(1),
                 'caps_swapped': torch.tensor([i]), 'cmasks_swapped': torch.ones(1)} for i in range(160)]
        for epoch, count in [(1,112), (16,128), (31,144), (46,160)]:
            loader, _ = main_entry.epoch_train_loader(data, args, epoch, workers=0)
            self.assertIsInstance(loader.sampler, RandomSampler)
            actual = torch.cat([b['index'] for b in loader]).tolist()
            self.assertEqual(sorted(actual), list(range(count)))
            self.assertNotEqual(actual, sorted(actual))
        with patch.object(main_entry, 'train_collate', lambda rows: rows):
            cl = trainer.EpochCurriculum(42, 15)
            loader, path = main_entry.epoch_train_loader(data, args, 1, cl, np.linspace(0, 10, 160), workers=0)
            self.assertTrue(path)
            self.assertEqual(sorted(r['index'].item() for b in loader for r in b), list(range(112)))

    def test_shuffled_curriculum_draw_mixes_the_same_eligible_pool(self):
        scores = np.linspace(0, 10, 3200)
        ordered = trainer.EpochCurriculum(42, 15)
        mixed = trainer.EpochCurriculum(42, 15, shuffle_order=True)
        replica = trainer.EpochCurriculum(42, 15, shuffle_order=True)
        original, path, counts = ordered.draw(1, scores)
        indices, trajectory, counts_mixed = mixed.draw(1, scores)
        self.assertEqual(set(indices), set(original))
        self.assertEqual(counts, counts_mixed)
        self.assertEqual([r[3] for r in path], [r[3] for r in trajectory])
        self.assertEqual(indices, replica.draw(1, scores)[0])
        tiers = np.digitize(scores[indices], [5, 7]).reshape(-1, 32)
        self.assertTrue((tiers.max(1) > tiers.min(1)).all())
        for epoch, count in [(15,2240), (16,2560), (30,2560), (31,2880), (45,2880), (46,3200), (50,3200)]:
            self.assertEqual(len(mixed.draw(epoch, scores)[0]), count)

    def test_best_checkpoint_fallback_recovery_and_endpoints(self):
        model = torch.nn.Linear(1, 1)
        metrics = [(10., 45.), (4., 49.), (4., 54.), (12., 51.), (8., 52.)]
        expected = [1,2,3,3,3]
        args = arguments('charades', 'none')
        with TemporaryDirectory() as temp, patch.dict(trainer.BENCHMARKS, {'charades': (
                'suite', (32, 64, 35), len(metrics), lambda root, mode, subset: range(35))}):
            out = args.output = Path(temp)
            protocol = trainer.training_protocol(args)
            trainer.atomic_json(protocol, out/'protocol.json')
            history = []
            for epoch, (r1, atime) in enumerate(metrics, 1):
                model.weight.data.fill_(epoch)
                history.append(dict(epoch=epoch, steps=1, validation=dict(R1=r1, Atime=atime)))
                selected = trainer.save_selected(model, history, protocol, out)
                self.assertEqual(selected, expected[epoch-1])
                ck = torch.load(out/'best_model.pth')
                self.assertEqual((ck['epoch'], ck['model_state_dict']['weight'].item()), (selected, selected))
                if epoch == 3:  # Recover when only latest was committed.
                    (out/'best_model.pth').unlink()
                    trainer.save_selected(model, history, protocol, out)
            trainer.atomic_json(history, out/'history.json')
            self.assertIsNone(completed_history(args))
            trainer.atomic_checkpoint(dict(epoch=5, protocol=protocol, model_state_dict=model.state_dict()), out/'latest.pth')
            self.assertEqual(completed_history(args), history)
            def fake_scores(m, data, full):
                self.assertTrue(full)
                return {str(n): dict(R1=m.weight.item(), Atime=60.) for n in (32,35)}
            with patch.object(trainer, 'evaluate', side_effect=fake_scores):
                trainer.evaluate_selected(out, model, protocol, history)
            endpoints = json.loads((out/'test.json').read_text())['test']
            for name, epoch in [('best',3), ('final',5)]:
                self.assertEqual(endpoints[name]['epoch'], epoch)
                self.assertEqual(set(endpoints[name]['metrics']), {'32','35'})
                for x in endpoints[name]['metrics'].values():
                    self.assertEqual(x['R1'], epoch)

    def test_optimizer_groups_and_scheduler(self):
        m = torch.nn.Module()
        m.model = torch.nn.Linear(1, 1)
        m.model.bias.requires_grad_(False)
        m.experts = torch.nn.Parameter(torch.ones(1))
        opt, scheduler = trainer.aligned_optimizer(m, 5e-6, 2e-5)
        self.assertEqual([[id(p) for p in g['params']] for g in opt.param_groups], [[id(m.model.weight)], [id(m.experts)]])
        self.assertEqual([g['weight_decay'] for g in opt.param_groups], [0.05,0.05])
        for epoch in range(1,32):
            factor = .5 ** sum(epoch > n for n in (20,30))
            self.assertEqual([g['lr'] for g in opt.param_groups], [5e-6*factor,2e-5*factor])
            opt.step()
            scheduler.step()

    def test_charades_temporal_negatives(self):
        for ds in (charades, charadesego):
            for tau in ('before', 'after'):
                self.assertEqual(ds.swap_event_descriptions('sit '+tau+' stand', 'sit', 'stand', tau),
                                 'stand '+tau+' sit')


@unittest.skipUnless((trainer.ROOT/'all_datasets/Charades').exists(), 'requires local benchmark data')
class TestCharadesIntegration(unittest.TestCase):
    def test_real_train_and_validation_batch(self):
        device = 'cuda' if os.environ.get('CUDA_VISIBLE_DEVICES') == '0' and torch.cuda.is_available() else 'cpu'
        for ds in ('charades', 'charadesego'):
            _, sizes, _, load = trainer.BENCHMARKS[ds]
            data_root = str(trainer.ROOT/'all_datasets')
            train = load(data_root, mode='train', subset=None)
            val = load(data_root, mode='val', subset='temporal_1k')
            test = load(data_root, mode='test', subset='temporal_1k')
            self.assertEqual((len(train), len(val), len(test)), sizes)
            ids = [{r['video'] for r in split.data} for split in (train,val,test)]
            self.assertFalse((ids[0] & ids[1]) | (ids[0] & ids[2]) | (ids[1] & ids[2]))
            self.assertGreaterEqual(len(ids[1]), 128)
            rng = np.random.RandomState(42)
            idx = rng.choice(len(train), 32, replace=False)
            batch = {k: v.to(device) for k,v in trainer.train_collate([train[i] for i in idx]).items()}
            valid = Subset(val, rng.choice(len(val), 32, replace=False).tolist())
            for arm in ('none','apmoe'):
                with self.subTest(dataset=ds, arm=arm):
                    torch.manual_seed(42)
                    model = trainer.build_model(arm, prompt_mode='upper_layer', device=device)
                    opt, _ = trainer.aligned_optimizer(model, 5e-6, 2e-5)
                    torch.backends.cuda.matmul.allow_tf32 = True
                    for size in (32, len(train) % 32):
                        model.train()
                        opt.zero_grad(set_to_none=True)
                        start = time.monotonic()
                        losses = model.compute_batch_loss(model({k:v[:size] for k,v in batch.items()}))
                        self.assertTrue(torch.isfinite(losses['total']))
                        losses['total'].backward()
                        opt.step()
                        if device == 'cuda':
                            torch.cuda.synchronize()
                        print(f'SMOKE {ds} {arm} n={size} loss={losses["total"].item():.4f} train_s={time.monotonic()-start:.3f}', flush=True)
                    result = trainer.evaluate(model, valid, full=True)['32']
                    self.assertEqual(set(result), {'R1','R5','R10','MR','Atime'})
                    self.assertTrue(all(np.isfinite(list(result.values()))))
                    print('SMOKE validation', ds, arm, result, flush=True)
                    del model, opt, losses
