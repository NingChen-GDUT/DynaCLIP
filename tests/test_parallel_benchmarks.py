import unittest
from unittest.mock import Mock, patch

from experiments import run_benchmarks_v3 as runner
from experiments.run_benchmarks_v3 import ALLOCATOR, GB, Job, admission, ready_jobs


class TestParallelScheduler(unittest.TestCase):
    def setUp(self):
        self.apmoe = Job('tempo', 'apmoe', 'train')
        self.none = Job('charades', 'none', 'train')
        self.peer = Mock(job=self.apmoe, cap=ALLOCATOR['apmoe'])
        self.peer.reserved_after_warmup.return_value = 8 * GB

    def admits(self, job, peers, used, device='0', idle=400_000_000):
        return admission(device, used, 25 * GB, job, ALLOCATOR[job.arm], peers, False, idle)

    def test_waits_for_measured_warmup_and_limits_board_usage(self):
        self.assertTrue(self.admits(self.none, [self.peer], 9.8 * GB))
        self.peer.reserved_after_warmup.return_value = None
        self.assertFalse(self.admits(self.none, [self.peer], 2 * GB))
        self.peer.reserved_after_warmup.return_value = 8 * GB
        self.assertFalse(self.admits(self.none, [self.peer], 12 * GB))
        self.assertFalse(self.admits(self.none, [self.peer], 9.8 * GB, idle=2 * GB))

    def test_pairing_and_secondary_device_headroom(self):
        self.assertFalse(self.admits(Job('charades', 'apmoe', 'train'), [self.peer], 9 * GB))
        self.assertFalse(self.admits(self.none, [self.peer, self.peer], 9 * GB))
        self.assertFalse(self.admits(self.none, [], 14 * GB, device='1'))
        self.assertTrue(self.admits(self.none, [], 6 * GB, device='1'))
        self.assertFalse(admission('0', 9*GB, 25*GB, self.none, 16*GB, [self.peer], True, 0))

    def test_tests_wait_for_both_arms_then_take_priority(self):
        done = {Job('tempo', 'none', 'train')}
        pending = ready_jobs(done, [self.apmoe])
        self.assertEqual(pending[0], self.none)
        self.assertFalse(any(job.stage == 'test' for job in pending))
        done.add(self.apmoe)
        self.assertEqual(ready_jobs(done, [])[:2], [Job('tempo', a, 'test') for a in runner.ARMS])

    def test_all_stages_complete_and_compare_independently(self):
        done = {Job('tempo', 'none', 'train')}
        children, summaries, slot_counts = {}, [], []

        def spawn(job, device, cap):
            self.assertNotIn(job, done)
            if job.stage == 'test':
                self.assertTrue(all(Job(job.dataset, a, 'train') in done for a in runner.ARMS))
            worker = Mock(job=job, device=device, cap=cap)
            worker.reserved_after_warmup.return_value = cap
            polling = iter([None, None, 0])
            def poll():
                status = next(polling)
                if status == 0:
                    done.add(job)
                return status
            worker.process.poll.side_effect = poll
            children[job] = worker
            active = [j for j in children if j not in done]
            slot_counts.append(len(active))
            self.assertLessEqual(sum(j.arm == 'apmoe' for j in active), 1)
            return worker

        def summarize(ds):
            self.assertTrue(all(Job(ds, a, 'test') in done for a in runner.ARMS))
            summaries.append((ds, len(done)))
            return {'dataset': ds}

        with patch.object(runner.torch.cuda, 'device_count', return_value=1), \
                patch.object(runner.torch.cuda, 'mem_get_info', return_value=(25*GB,25*GB)), \
                patch.object(runner, 'stage_done', side_effect=lambda job: job in done), \
                patch.object(runner, 'launch', side_effect=spawn), \
                patch.object(runner, 'summarize_dataset', side_effect=summarize), \
                patch.object(runner.time, 'sleep'), patch.object(runner, 'atomic_json') as save:
            runner.run_slots(['0'], 2)
        self.assertEqual(len(children), 11)
        self.assertEqual(max(slot_counts), 2)
        self.assertEqual(len(summaries), 3)
        self.assertLess(summaries[0][1], len(done))
        self.assertEqual(set(save.call_args.args[0]), set(runner.BENCHMARKS))


class TestDedicatedScheduler(unittest.TestCase):
    def test_benchmark_loader_keeps_data_reads_in_the_caller(self):
        import os
        from experiments.tempo_full import benchmark_loader
        for shuffle in (True, False):
            loader = benchmark_loader(range(35), shuffle=shuffle, collate_fn=lambda rows: (os.getpid(), rows))
            self.assertEqual(loader.num_workers, 0)
            self.assertFalse(loader.persistent_workers)
            self.assertEqual([pid for pid, rows in loader], [os.getpid(), os.getpid()])

    def test_secondary_boundary_and_memory_pressure_only_requeue_light_job(self):
        done = {Job('tempo', 'none', 'train')}
        job = Job('charades', 'none', 'train')
        ap = Job('tempo', 'apmoe', 'train')
        primary = Mock(job=ap, device='0')
        light = Mock(job=job, device='1')
        active, fallback = {ap: primary}, set()
        with patch.object(runner.torch.cuda, 'mem_get_info', side_effect=[
                (runner.LIGHT_MIN_FREE-1, 25*GB), (runner.LIGHT_MIN_FREE, 25*GB),
                (3*GB, 25*GB), (500_000_000, 25*GB)]), \
                patch.object(runner, 'launch', return_value=light) as launch, \
                patch.object(runner, 'stop_worker') as stop:
            runner.secondary_slot('1', 1, done, active, fallback, 2, False)
            self.assertEqual(fallback, {job})
            launch.assert_not_called()
            fallback.clear()
            runner.secondary_slot('1', 1, done, active, fallback, 2, False)
            launch.assert_called_once_with(job, '1', runner.LIGHT_MIN_FREE-runner.LIGHT_HEADROOM)
            runner.secondary_slot('1', 1, done, active, fallback, 2, False)
            self.assertEqual(active, {ap: primary, job: light})
            runner.secondary_slot('1', 1, done, active, fallback, 2, False)
            self.assertEqual(active, {ap: primary})
            self.assertEqual(fallback, {job})
            stop.assert_called_once_with(light)

    def test_cross_card_failures_finish_from_primary_without_stopping_peer(self):
        for failure in (None, 1, runner.RETRY_SOLO):
            with self.subTest(secondary_exit=failure):
                self.exercise_lanes(failure)

    def exercise_lanes(self, failure):
        done = {Job('tempo', 'none', 'train')}
        active, runs, compared = {}, [], []
        target = Job('charades', 'none', 'train')
        first_heavy = Job('tempo', 'apmoe', 'train')

        def spawn(job, card, cap):
            self.assertNotIn(card, active)
            self.assertNotIn(job, done)
            self.assertTrue(card == '0' or (job.stage == 'train' and job.arm == 'none'))
            if job.stage == 'test':
                self.assertTrue(all(Job(job.dataset, arm, 'train') in done for arm in runner.ARMS))
            active[card] = job
            runs.append((job, card))
            attempts = iter([None] * (5 if job == first_heavy else 1) + [0])
            def poll():
                if next(attempts) is None:
                    return None
                del active[card]
                if job == target and card == '1' and failure is not None:
                    self.assertEqual(active.get('0'), first_heavy)
                    return failure
                done.add(job)
                return 0
            worker = Mock(job=job, device=card, cap=cap)
            worker.process.poll.side_effect = poll
            return worker

        def memory(index):
            # GPU 1 is heavily occupied externally even before our light process starts.
            return (24*GB if index == 0 else (3*GB if '1' in active else 7*GB), 25*GB)

        with patch.object(runner.torch.cuda, 'device_count', return_value=2), \
                patch.object(runner.torch.cuda, 'mem_get_info', side_effect=memory), \
                patch.object(runner, 'stage_done', side_effect=lambda j: j in done), \
                patch.object(runner, 'launch', side_effect=spawn), \
                patch.object(runner, 'stop_worker') as stop, \
                patch.object(runner, 'summarize_dataset', side_effect=lambda ds: compared.append(ds)), \
                patch.object(runner.time, 'sleep'), patch.object(runner, 'atomic_json') as save:
            runner.run_slots(['0','1'], 2)
        self.assertEqual(runs[:2], [(first_heavy, '0'), (target, '1')])
        self.assertEqual([d for j, d in runs if j == target], ['1'] if failure is None else ['1','0'])
        self.assertEqual([j.dataset for j, _ in runs if j.arm == 'apmoe' and j.stage == 'train'],
                         list(runner.BENCHMARKS))
        self.assertEqual(compared, list(runner.BENCHMARKS))
        self.assertFalse(active)
        stop.assert_not_called()
        save.assert_called_once()
