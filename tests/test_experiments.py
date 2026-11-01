"""Tiny trajectory/metric equivalence checks for the dataset runner."""

import csv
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
                events.append(('run', args[4]))
                return {'status': 'completed'}

            argv = ['experiments', 'config.yaml', '--phase', 'calibration',
                    '--dataset-index', '0', '--run-id', 'test']
            with self.subTest(cpus=cpus), patch('sys.argv', argv), \
                 patch.dict(os.environ, {'SLURM_CPUS_PER_TASK': cpus}), \
                 patch.object(exp, 'load_config', return_value={}), \
                 patch.object(exp, 'threadpool_limits', side_effect=limited), \
                 patch.object(exp, 'run_dataset', side_effect=dataset):
                exp.main()
            self.assertEqual(events, [('enter', int(cpus)), ('run', 0), ('exit', int(cpus))])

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
        with tempfile.TemporaryDirectory() as directory, patch.object(exp, 'generate_dataset', side_effect=OSError('test failure')):
            with self.assertRaisesRegex(OSError, 'test failure'):
                exp.run_dataset(config, directory, 'failed', 'calibration', 0)
            leaf = Path(directory) / 'failed/calibration/tall/dataset_000'
            outcome = json.loads((leaf / 'outcome.json').read_text())
            self.assertEqual(outcome['status'], 'failed')
            self.assertIn('OSError', outcome['error'])
            with self.assertRaises(FileExistsError):
                exp.run_dataset(config, directory, 'failed', 'calibration', 0)


if __name__ == '__main__':
    unittest.main()
