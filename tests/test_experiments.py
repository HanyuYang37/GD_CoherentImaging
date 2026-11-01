"""Tiny trajectory/metric equivalence checks for the dataset runner."""

import csv
from copy import deepcopy
from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from sim import experiments as exp
from sim import plot_results as plots
from sim.solvers import run_pgd


class TestExperiments(unittest.TestCase):
    def test_main_applies_cpu_limits_around_the_dataset_runner(self):
        for cpus in ('16', '6'):
            events = []

            @contextmanager
            def limited(limits):
                events.append(('enter', limits))
                yield
                events.append(('exit', limits))

            def dataset(*args, **kwargs):
                events.append(('run', args[4], kwargs['resume']))
                return {'status': 'completed'}

            argv = ['experiments', 'config.yaml', '--phase', 'calibration',
                    '--dataset-index', '0', '--run-id', 'test', '--resume']
            with self.subTest(cpus=cpus), patch('sys.argv', argv), \
                 patch.dict(os.environ, {'SLURM_CPUS_PER_TASK': cpus}), \
                 patch.object(exp, 'load_config', return_value={}), \
                 patch.object(exp, 'threadpool_limits', side_effect=limited), \
                 patch.object(exp, 'run_dataset', side_effect=dataset):
                exp.main()
            self.assertEqual(events, [('enter', int(cpus)), ('run', 0, True), ('exit', int(cpus))])

    def test_resume_matches_uninterrupted_run_and_preserves_completed_files(self):
        repository = Path(__file__).resolve().parents[1]
        for regime in ('tall', 'fat'):
            for phase, alpha in [('calibration', None), ('evaluation', .3)]:
                config = exp.load_config(repository / f'configs/ginsburg_{regime}.yaml')
                config.update(n=6, m=12 if regime == 'tall' else 3, L=2, k=3)
                config[phase].update(updates=3, datasets=1, repeat_indices=config[phase]['repeat_indices'][:1])
                config['calibration']['alpha_candidates'] = [.1, .3]
                options = dict(alpha=alpha, calibration_run='manual' if phase == 'evaluation' else None)
                original_record = exp.record_trajectory
                calls = 0

                def interrupt(*args, **kwargs):
                    nonlocal calls
                    calls += 1
                    if calls == 4:
                        raise KeyboardInterrupt('simulate Slurm termination')
                    return original_record(*args, **kwargs)

                with self.subTest(regime=regime, phase=phase), tempfile.TemporaryDirectory() as directory, \
                     patch('sys.stdout', new_callable=io.StringIO):
                    with patch.object(exp, 'run_pgd', wraps=exp.run_pgd) as reference_solve:
                        exp.run_dataset(config, directory, 'reference', phase, 0, **options)
                    with patch.object(exp, 'record_trajectory', side_effect=interrupt):
                        with self.assertRaises(KeyboardInterrupt):
                            exp.run_dataset(config, directory, 'recover', phase, 0, **options)
                    leaf = Path(directory) / 'recover' / phase / regime / 'dataset_000'
                    outcome_path = leaf / 'outcome.json'
                    outcome = json.loads(outcome_path.read_text())
                    self.assertEqual((outcome['status'], outcome['completed']), ('running', 3))
                    # A trajectory can be saved just before its counter is checkpointed.
                    outcome['completed'] = 2
                    outcome_path.write_text(json.dumps(outcome))
                    preserved = {path: (path.read_bytes(), path.stat().st_mtime_ns)
                                 for folder in ('datasets', 'trajectories') for path in (leaf / folder).glob('*.npz')}
                    preserved[leaf / 'settings.json'] = ((leaf / 'settings.json').read_bytes(),
                                                       (leaf / 'settings.json').stat().st_mtime_ns)
                    prefixes = {name: (leaf / name).read_bytes() for name in ('trajectories.csv', 'iterations.csv')}
                    repeat = config[phase]['repeat_indices'][0]
                    method = exp.trajectory_pairs(config, phase, alpha)[0][0]
                    pending = f'{phase}_r{repeat}_0_{method}_nonconstant'
                    # Orphan NPZ and torn CSV tails from an uncommitted trajectory are replaceable.
                    np.savez_compressed(leaf / f'trajectories/{pending}.npz', s=np.zeros((1, 6)))
                    for name in prefixes:
                        with (leaf / name).open('a') as handle:
                            handle.write(f'{pending},{phase},{repeat},{method},nonconstant,')
                    with patch.object(exp, 'generate_dataset', wraps=exp.generate_dataset) as generate, \
                         patch.object(exp, 'prepare_tall_likelihood', wraps=exp.prepare_tall_likelihood) as prepare, \
                         patch.object(exp, 'run_pgd', wraps=exp.run_pgd) as solve, \
                         patch('numpy.linalg.qr', wraps=np.linalg.qr) as qr:
                        result = exp.run_dataset(config, directory, 'recover', phase, 0, resume=True, **options)
                    self.assertEqual((result['status'], result['completed'], result['expected']), ('completed', 8, 8))
                    self.assertIn('runtime', result['resume'])
                    self.assertEqual(generate.call_count, 1)
                    self.assertEqual(prepare.call_count, 1 if regime == 'tall' else 0)
                    self.assertEqual(qr.call_count, 2 if regime == 'tall' else 0)
                    self.assertEqual(solve.call_count, 5)
                    for call in solve.call_args_list:
                        self.assertIs(call.kwargs['prepared_tall'], solve.call_args.kwargs['prepared_tall'])
                        self.assertIs(call.args[1], solve.call_args.args[1])
                        np.testing.assert_array_equal(call.args[1], reference_solve.call_args.args[1])
                        np.testing.assert_array_equal(call.args[2], reference_solve.call_args.args[2])
                    for path, (contents, modified) in preserved.items():
                        self.assertEqual(path.read_bytes(), contents)
                        self.assertEqual(path.stat().st_mtime_ns, modified)
                    for name, prefix in prefixes.items():
                        self.assertTrue((leaf / name).read_bytes().startswith(prefix))
                    reference_leaf = Path(directory) / 'reference' / phase / regime / 'dataset_000'
                    for path in (reference_leaf / 'trajectories').glob('*.npz'):
                        with np.load(path) as reference, np.load(leaf / 'trajectories' / path.name) as resumed:
                            np.testing.assert_array_equal(resumed['s'], reference['s'])
                    expected = plots.load_datasets(reference_leaf.parent, phase)
                    actual = plots.load_datasets(leaf.parent, phase)
                    self.assertEqual(actual['means'].keys(), expected['means'].keys())
                    for key in actual['means']:
                        np.testing.assert_allclose(actual['means'][key], expected['means'][key], equal_nan=True, rtol=0, atol=0)
                    csv_bytes = {name: (leaf / name).read_bytes() for name in prefixes}
                    with patch.object(exp, 'generate_dataset') as generate, \
                         patch.object(exp, 'prepare_tall_likelihood') as prepare:
                        exp.run_dataset(config, directory, 'recover', phase, 0, resume=True, **options)
                    generate.assert_not_called()
                    prepare.assert_not_called()
                    for name, contents in csv_bytes.items():
                        self.assertEqual((leaf / name).read_bytes(), contents)

    def test_resume_rejects_changed_settings_without_touching_results(self):
        repository = Path(__file__).resolve().parents[1]
        config = exp.load_config(repository / 'configs/ginsburg_fat.yaml')
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(exp, 'generate_dataset', side_effect=OSError('interrupted')):
                with self.assertRaises(OSError):
                    exp.run_dataset(config, directory, 'recover', 'evaluation', 0, alpha=.3, calibration_run='manual')
            leaf = Path(directory) / 'recover/evaluation/fat/dataset_000'
            before = {path: path.read_bytes() for path in leaf.rglob('*') if path.is_file()}
            changed = deepcopy(config)
            changed['seed'] += 1
            cases = [(changed, .3, 'manual', False), (config, .4, 'manual', False),
                     (config, .3, 'other', False), (config, .3, 'manual', True)]
            with patch.object(exp, 'generate_dataset') as generate:
                for settings, alpha, reference, optional in cases:
                    with self.assertRaisesRegex(ValueError, 'original configuration'):
                        exp.run_dataset(settings, directory, 'recover', 'evaluation', 0, alpha=alpha,
                                        calibration_run=reference, include_pgd_g=optional, resume=True)
            generate.assert_not_called()
            self.assertEqual({path: path.read_bytes() for path in leaf.rglob('*') if path.is_file()}, before)

    def test_resume_rejects_incomplete_or_duplicate_completed_records(self):
        for problem in ('duplicate_summary', 'missing_trace', 'missing_iteration', 'duplicate_iteration'):
            with self.subTest(problem=problem), tempfile.TemporaryDirectory() as directory:
                output = Path(directory)
                (output / 'saved.npz').write_bytes(b'fixture: trace existence only')
                summary = dict.fromkeys(exp.SUMMARY_FIELDS, '')
                summary.update(trajectory='saved', status='completed', recorded_states=3, trace_file='saved.npz')
                with (output / 'trajectories.csv').open('w', newline='') as handle:
                    writer = csv.DictWriter(handle, fieldnames=exp.SUMMARY_FIELDS)
                    writer.writeheader()
                    writer.writerows([summary] * (2 if problem == 'duplicate_summary' else 1))
                indices = [0, 1] if problem == 'missing_iteration' else [0, 1, 2]
                if problem == 'duplicate_iteration':
                    indices.append(2)
                with (output / 'iterations.csv').open('w', newline='') as handle:
                    writer = csv.DictWriter(handle, fieldnames=exp.IDENTIFIERS + ['iteration'] + exp.METRICS)
                    writer.writeheader()
                    for index in indices:
                        writer.writerow(dict(trajectory='saved', iteration=index))
                if problem == 'missing_trace':
                    (output / 'saved.npz').unlink()
                before = {path: path.read_bytes() for path in output.iterdir()}
                with self.assertRaises(ValueError):
                    exp.resume_trajectories(output, {'saved', 'pending'}, 2)
                self.assertEqual({path: path.read_bytes() for path in output.iterdir()}, before)

    def test_tiny_dataset_matches_direct_solver_and_metrics(self):
        repository = Path(__file__).resolve().parents[1]
        for regime in ('tall', 'fat'):
            config = exp.load_config(repository / f'configs/ginsburg_{regime}.yaml')
            config.update(n=6, m=12 if regime == 'tall' else 3, L=2, k=3)
            for phase in ('calibration', 'evaluation'):
                config[phase]['updates'] = 3
            config['calibration']['alpha_candidates'] = [.1, .3]
            for phase, alpha in [('calibration', None), ('evaluation', .3)]:
                with self.subTest(regime=regime, phase=phase), tempfile.TemporaryDirectory() as directory:
                    with patch('sys.stdout', new_callable=io.StringIO):
                        result = exp.run_dataset(config, directory, 'tiny', phase, 0, alpha=alpha,
                                                 calibration_run='inspected-manually' if phase == 'evaluation' else None)
                    leaf = Path(directory) / 'tiny' / phase / regime / 'dataset_000'
                    self.assertEqual(result['status'], 'completed')
                    # Evaluation records the reference without requiring a plotting artifact.
                    self.assertFalse((Path(directory) / 'inspected-manually').exists())
                    repeat = config[phase]['repeat_indices'][0]
                    truth, A, y = exp.generate_dataset(**{key: config[key] for key in
                        ('x_min','x_max','n','m','L','k','sigma_z2','seed')}, repeat_index=repeat)
                    starts = exp.make_initializations(config, repeat)
                    with (leaf / 'trajectories.csv').open() as handle:
                        summaries = list(csv.DictReader(handle))
                    with (leaf / 'iterations.csv').open() as handle:
                        iterations = list(csv.DictReader(handle))
                    self.assertEqual(len(summaries), len(exp.trajectory_pairs(config, phase, alpha)) * 4)
                    for row in summaries:
                        expected = run_pgd(starts[row['initialization']], A, y,
                                           sigma_z2=config['sigma_z2'], k=config['k'],
                                           x_min=config['x_min'], x_max=config['x_max'], T=3,
                                           method=row['method'], alpha=float(row['alpha']) if row['alpha'] else None)
                        metrics = exp.trajectory_metrics(expected, truth, .25, 2.25)
                        with np.load(leaf / row['trace_file']) as saved:
                            np.testing.assert_allclose(saved['s'], expected['s'], rtol=1e-12, atol=1e-12)
                        recorded = [r for r in iterations if r['trajectory'] == row['trajectory']]
                        self.assertEqual([int(r['iteration']) for r in recorded], list(range(4)))
                        self.assertEqual(recorded[0]['rms_change'], '')
                        for metric in exp.METRICS:
                            actual = [float(r[metric]) if r[metric] else np.nan for r in recorded]
                            np.testing.assert_allclose(actual, metrics[metric], rtol=1e-12, atol=1e-12, equal_nan=True)
                            self.assertAlmostEqual(float(row[f'final_{metric}']), metrics[metric][-1], places=11)
                    settings = json.loads((leaf / 'settings.json').read_text())
                    self.assertEqual(settings['seed_entropy'], [config['seed'], repeat])
                    self.assertEqual(settings['selected_alpha'], alpha)

    def test_generation_failure_is_reported_and_output_is_preserved(self):
        repository = Path(__file__).resolve().parents[1]
        config = exp.load_config(repository / 'configs/ginsburg_tall.yaml')
        config.update(n=6, m=12, L=2, k=3)
        config['calibration'].update(updates=2, alpha_candidates=[.1])
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(exp, 'generate_dataset', side_effect=OSError('test failure')):
                with self.assertRaisesRegex(OSError, 'test failure'):
                    exp.run_dataset(config, directory, 'failed', 'calibration', 0)
            leaf = Path(directory) / 'failed/calibration/tall/dataset_000'
            outcome = json.loads((leaf / 'outcome.json').read_text())
            self.assertEqual(outcome['status'], 'failed')
            self.assertIn('OSError', outcome['error'])
            with self.assertRaises(FileExistsError):
                exp.run_dataset(config, directory, 'failed', 'calibration', 0)
            # No CSVs exist yet when generation fails; --resume can start that work.
            with patch('sys.stdout', new_callable=io.StringIO):
                result = exp.run_dataset(config, directory, 'failed', 'calibration', 0, resume=True)
            self.assertEqual((result['status'], result['completed']), ('completed', 4))


if __name__ == '__main__':
    unittest.main()
