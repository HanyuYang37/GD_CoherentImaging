"""Synthetic saved-result fixtures only: no observations, solvers or benchmarks."""

import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np

from sim import plot_results as plots


STARTS = list(plots.COLORS)


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fixture(root, regime='tall', phase='evaluation', optional=False):
    """Two datasets with known, unequal MSE scales and a nonminimal final iterate."""
    config = dict(regime=regime, n=6, m=12 if regime == 'tall' else 3, initializations=STARTS,
                  calibration=dict(repeat_indices=[0, 1], updates=3, alpha_candidates=[.1, .4]),
                  evaluation=dict(repeat_indices=[100, 101], updates=3,
                                  methods=['alg1' if regime == 'tall' else 'alg2', 'pgd']))
    settings = dict(configuration=config, phase=phase, run_id='run', selected_alpha=.25 if phase == 'evaluation' else None,
                    calibration_run='cal' if phase == 'evaluation' else None, include_pgd_g=optional)
    pairs = plots.trajectory_pairs(settings)
    expected = {}
    for index, repeat in enumerate(config[phase]['repeat_indices']):
        leaf = root / 'run' / phase / regime / f'dataset_{index:03d}'
        (leaf / 'trajectories').mkdir(parents=True)
        (leaf / 'settings.json').write_text(json.dumps(dict(settings, dataset_index=index, repeat_index=repeat)))
        (leaf / 'outcome.json').write_text(json.dumps(dict(status='completed', completed=len(pairs) * 4)))
        iterations, summaries = [], []
        for pair_index, (method, alpha) in enumerate(pairs):
            for start_index, start in enumerate(STARTS):
                trajectory = f'{phase}_r{repeat}_{pair_index}_{method}_{start}'
                scale = (1 if index == 0 else 9) * (1 + pair_index + start_index)
                mse = scale * np.array([4., 1., .25, 2.])
                values = np.column_stack([mse, 100 + mse, mse / 10, [np.nan, .2 * scale, .3 * scale, .1 * scale]])
                key = (method, alpha, start)
                expected.setdefault(key, []).append(values)
                trace_file = f'trajectories/{trajectory}.npz'
                (leaf / trace_file).write_bytes(b'not read by metric aggregation')
                summaries.append(dict(trajectory=trajectory, status='completed', recorded_states=4, trace_file=trace_file))
                for t in range(4):
                    row = dict(trajectory=trajectory, phase=phase, repeat=repeat, method=method,
                               alpha=alpha, initialization=start, iteration=t)
                    row.update({metric: '' if metric == 'rms_change' and t == 0 else values[t, column]
                                for column, metric in enumerate(plots.METRICS)})
                    iterations.append(row)
        write_csv(leaf / 'iterations.csv', iterations)
        write_csv(leaf / 'trajectories.csv', summaries)
    return {key: np.mean(values, axis=0) for key, values in expected.items()}


def hashes(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*') if p.is_file()}


class TestPlotResults(unittest.TestCase):
    def tearDown(self):
        plt.close('all')

    def test_arithmetic_means_final_iterate_and_aggregate_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            expected = fixture(root, phase='calibration')
            phase = root / 'run/calibration/tall'
            before = hashes(phase)
            result = plots.load_datasets(phase, 'calibration')
            for key, values in expected.items():
                np.testing.assert_array_equal(result['means'][key], values)
            self.assertEqual(result['means'][('pgd', .1, 'lower')][-1, 0], 10.)
            plots.save_aggregate(result, phase / 'aggregate')
            with (phase / 'aggregate/final_mse_by_alpha.csv').open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 8)
            for row in rows:
                key = ('pgd', float(row['alpha']), row['initialization'])
                self.assertEqual(float(row['mean_final_amplitude_mse']), expected[key][-1, 0])
                self.assertEqual(row['final_iteration'], '3')
            with patch.object(plots, 'average_curves', side_effect=AssertionError('Reaveraging saved means')):
                saved = plots.load_aggregate(phase / 'aggregate')
            for key in expected:
                np.testing.assert_array_equal(saved['means'][key], expected[key])
            self.assertEqual(before, {p: h for p, h in hashes(phase).items() if not p.startswith('aggregate/')})
            with self.assertRaises(FileExistsError):
                plots.save_aggregate(result, phase / 'aggregate')

    def test_completeness_duplicates_and_mixed_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture(root / 'base')
            for kind in ('missing_dataset', 'duplicate_dataset', 'missing_trajectory', 'duplicate_trajectory',
                         'missing_iteration', 'duplicate_iteration', 'failed_dataset', 'mixed_alpha'):
                with self.subTest(kind=kind):
                    target = root / kind
                    shutil.copytree(root / 'base', target)
                    phase = target / 'run/evaluation/tall'
                    leaf = phase / 'dataset_000'
                    if kind == 'missing_dataset':
                        shutil.rmtree(phase / 'dataset_001')
                    elif kind == 'duplicate_dataset':
                        shutil.copytree(leaf, phase / 'dataset_copy')
                    elif 'trajectory' in kind or 'iteration' in kind:
                        path = leaf / ('trajectories.csv' if 'trajectory' in kind else 'iterations.csv')
                        lines = path.read_text().splitlines(keepends=True)
                        path.write_text(''.join(lines[:-1] if kind.startswith('missing') else lines + [lines[-1]]))
                    elif kind == 'failed_dataset':
                        (leaf / 'outcome.json').write_text(json.dumps(dict(status='running', completed=1)))
                    else:
                        path = leaf / 'settings.json'
                        settings = json.loads(path.read_text())
                        settings['selected_alpha'] = .75
                        path.write_text(json.dumps(settings))
                    before = hashes(target)
                    with self.assertRaises(ValueError):
                        plots.load_datasets(phase, 'evaluation')
                    self.assertEqual(before, hashes(target))

    def test_calibration_plot_series(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            expected = fixture(root, phase='calibration')
            result = plots.load_datasets(root / 'run/calibration/tall', 'calibration')
            figures = plots.plot_calibration(result)
            self.assertEqual(set(figures), {'final_mse_vs_alpha', 'final_mse_vs_alpha_mean',
                                           *(f'iterations_{m}' for m in plots.METRICS)})
            for line, start in zip(figures['final_mse_vs_alpha'].axes[0].lines, STARTS):
                np.testing.assert_array_equal(line.get_xdata(), [.1, .4])
                np.testing.assert_array_equal(line.get_ydata(), [expected[('pgd', a, start)][-1, 0] for a in (.1, .4)])
            mean_ax = figures['final_mse_vs_alpha_mean'].axes[0]
            self.assertEqual(len(mean_ax.lines), 1)
            self.assertEqual((mean_ax.get_xscale(), mean_ax.get_yscale()), ('log', 'log'))
            np.testing.assert_array_equal(mean_ax.lines[0].get_xdata(), [.1, .4])
            # Arithmetic mean over both datasets and all four starts, at the final iterate.
            np.testing.assert_array_equal(mean_ax.lines[0].get_ydata(), [25., 35.])
            for column, metric in enumerate(plots.METRICS):
                for ax, alpha in zip(figures[f'iterations_{metric}'].axes, (.1, .4)):
                    self.assertEqual(len(ax.lines), 4)
                    for line, start in zip(ax.lines, STARTS):
                        np.testing.assert_array_equal(line.get_xdata(), np.arange(4))
                        np.testing.assert_array_equal(line.get_ydata(), expected[('pgd', alpha, start)][:, column])

    def test_two_panel_evaluation_and_actual_method_legends(self):
        for optional in (False, True):
            with self.subTest(optional=optional), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                results = {}
                for regime in ('tall', 'fat'):
                    fixture(root, regime, optional=optional and regime == 'fat')
                    results[regime] = plots.load_datasets(root / 'run/evaluation' / regime, 'evaluation')
                fig = plots.plot_mean(results)
                self.assertEqual(len(fig.axes), 2)
                for ax, regime in zip(fig.axes, ('tall', 'fat')):
                    self.assertEqual(len(ax.lines), 12 if optional and regime == 'fat' else 8)
                    self.assertEqual(ax.get_yscale(), 'log')
                    for line in ax.lines:
                        _, method, start, _ = line.get_gid().split('|')
                        alpha = .25 if method in ('pgd', 'pgd_g') else None
                        np.testing.assert_array_equal(line.get_ydata(), results[regime]['means'][(method, alpha, start)][:, 0])
                labels = [text.get_text() for legend in fig.legends for text in legend.get_texts()]
                self.assertEqual('PGD G-projection' in labels, optional)
                self.assertIn('Algorithm 1', labels)
                self.assertIn('Algorithm 2', labels)

    def test_calibration_alpha_ticks_label_both_endpoints(self):
        for regime, bounds, ticks in [('tall', (.0625, 4), [.0625, .1, 1, 4]),
                                      ('fat', (.5, 32), [.5, 1, 10, 32])]:
            with self.subTest(regime=regime), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                fixture(root, regime=regime, phase='calibration')
                result = plots.load_datasets(root / 'run/calibration' / regime, 'calibration')
                config = result['settings']['configuration']
                replacement = dict(zip(config['calibration']['alpha_candidates'], bounds))
                config['calibration']['alpha_candidates'] = list(bounds)
                result['means'] = {(method, replacement[alpha], start): values
                                   for (method, alpha, start), values in result['means'].items()}
                figures = plots.plot_calibration(result)
                for name in ('final_mse_vs_alpha', 'final_mse_vs_alpha_mean'):
                    fig = figures[name]
                    fig.canvas.draw()
                    ax = fig.axes[0]
                    np.testing.assert_array_equal(ax.get_xticks(), ticks)
                    labels = ax.get_xticklabels()
                    self.assertEqual([label.get_text() for label in labels], [str(tick).removesuffix('.0') for tick in ticks])
                    self.assertTrue(all(label.get_visible() for label in labels))
                    boxes = [label.get_window_extent() for label in labels]
                    self.assertFalse(any(left.overlaps(right) for left, right in zip(boxes, boxes[1:])))
                plt.close('all')

    def test_evaluation_averages_four_starts_for_each_method_and_metric(self):
        expected = {'alg1': [50., 12.5, 3.125, 25.], 'alg2': [50., 12.5, 3.125, 25.],
                    'pgd': [70., 17.5, 4.375, 35.], 'pgd_g': [90., 22.5, 5.625, 45.]}
        for optional in (False, True):
            with self.subTest(optional=optional), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                results = {}
                for regime in ('tall', 'fat'):
                    fixture(root, regime, optional=optional and regime == 'fat')
                    phase = root / 'run/evaluation' / regime
                    plots.save_aggregate(plots.load_datasets(phase, 'evaluation'), phase / 'aggregate')
                    results[regime] = plots.load_aggregate(phase / 'aggregate')
                before = hashes(root)
                for metric, offset in [('amplitude_mse', 0), ('loss', 100)]:
                    with self.subTest(metric=metric):
                        fig = plots.plot_mean(results, average_starts=True, metric=metric)
                        self.assertEqual(len(fig.axes), 2)
                        self.assertEqual(len(fig.legends), 0)
                        self.assertEqual(fig.axes[0].get_shared_y_axes().joined(*fig.axes), metric == 'amplitude_mse')
                        for ax, regime in zip(fig.axes, ('tall', 'fat')):
                            methods = ['alg1' if regime == 'tall' else 'alg2', 'pgd']
                            if optional and regime == 'fat':
                                methods.append('pgd_g')
                            self.assertEqual(len(ax.lines), len(methods))
                            self.assertEqual(ax.get_yscale(), 'linear' if metric == 'loss' else 'log')
                            if metric == 'loss':
                                self.assertEqual(ax.get_ylabel(), 'Mean likelihood loss')
                            self.assertEqual(len({line.get_color() for line in ax.lines}), len(methods))
                            labels = [text.get_text() for text in ax.get_legend().get_texts()]
                            self.assertEqual(labels, [plots.METHOD_LABELS[method] for method in methods])
                            for line, method in zip(ax.lines, methods):
                                self.assertEqual(line.get_gid(), f'{regime}|{method}|mean|{metric}')
                                np.testing.assert_array_equal(line.get_xdata(), np.arange(4))
                                # Known arithmetic means over both datasets and all four starts.
                                np.testing.assert_array_equal(line.get_ydata(), np.array(expected[method]) + offset)
                self.assertEqual(before, hashes(root))

    def test_cli_honors_output_and_replots_saved_aggregates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for regime in ('tall', 'fat'):
                fixture(root, regime)
            for folder in ('figures-a', 'figures-b'):
                argv = ['plot_results', '--results', str(root), '--run-id', 'run', '--phase', 'evaluation', '--output', str(root / folder)]
                with patch('sys.argv', argv), patch('sys.stdout', new_callable=io.StringIO):
                    if folder == 'figures-b':
                        before = hashes(root / 'run')
                        with patch.object(plots, 'load_datasets', side_effect=AssertionError('Rereading raw results')):
                            plots.main()
                        self.assertEqual(before, hashes(root / 'run'))
                    else:
                        plots.main()
                self.assertTrue((root / folder / 'optimization_mean.png').is_file())
                self.assertTrue((root / folder / 'optimization_mean.pdf').is_file())
                self.assertTrue((root / folder / 'optimization_mean_over_starts.png').is_file())
                self.assertTrue((root / folder / 'optimization_mean_over_starts.pdf').is_file())
                self.assertTrue((root / folder / 'likelihood_mean_over_starts.png').is_file())
                self.assertTrue((root / folder / 'likelihood_mean_over_starts.pdf').is_file())

    def test_small_historical_reader_uses_the_same_evaluation_plot(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for regime in ('tall', 'fat'):
                expected = fixture(root, regime)
                source = root / 'run/evaluation' / regime
                old = root / 'historical' / regime
                old.mkdir(parents=True)
                settings = json.loads((source / 'dataset_000/settings.json').read_text())
                (old / 'settings.json').write_text(json.dumps(settings))
                rows = []
                for index in range(2):
                    with (source / f'dataset_{index:03d}/iterations.csv').open() as handle:
                        rows.extend(csv.DictReader(handle))
                write_csv(old / 'iterations.csv', rows)
                if regime == 'tall':
                    tall_expected = expected
            results = plots.load_results(root / 'historical')
            for key, values in tall_expected.items():
                np.testing.assert_array_equal(results['tall']['means'][key], values)
            fig = plots.plot_mean(results)
            self.assertEqual([len(ax.lines) for ax in fig.axes], [8, 8])

    def test_earlier_aggregate_with_optional_method_flag_omitted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            expected = fixture(root, 'fat', optional=True)
            phase = root / 'run/evaluation/fat'
            result = plots.load_datasets(phase, 'evaluation')
            plots.save_aggregate(result, phase / 'aggregate')
            path = phase / 'aggregate/settings.json'
            settings = json.loads(path.read_text())
            del settings['include_pgd_g']
            path.write_text(json.dumps(settings))
            before = hashes(phase)
            loaded = plots.load_aggregate(phase / 'aggregate')
            for key in expected:
                np.testing.assert_array_equal(loaded['means'][key], expected[key])
            self.assertEqual(before, hashes(phase))

    def test_calibration_cli_plots_saved_aggregates_into_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture(root, phase='calibration')
            phase = root / 'run/calibration/tall'
            plots.save_aggregate(plots.load_datasets(phase, 'calibration'), phase / 'aggregate')
            output = root / 'chosen-figures'
            saved = []

            def capture(fig, destination, name):
                saved.append((destination, name))
                plt.close(fig)

            argv = ['plot_results', '--results', str(root), '--run-id', 'run',
                    '--phase', 'calibration', '--regime', 'tall', '--output', str(output)]
            before = hashes(phase)
            with patch('sys.argv', argv), patch('sys.stdout', new_callable=io.StringIO), \
                 patch.object(plots, 'load_datasets', side_effect=AssertionError('Rereading raw results')), \
                 patch.object(plots, 'save_array_figure', side_effect=capture):
                plots.main()
            self.assertEqual(len(saved), 6)
            self.assertIn((output, 'tall_final_mse_vs_alpha_mean'), saved)
            self.assertTrue(all(path == output for path, _ in saved))
            self.assertEqual(before, hashes(phase))

    def test_calibration_cli_combines_tall_and_fat_saved_means(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for regime in ('tall', 'fat'):
                fixture(root, regime=regime, phase='calibration')
                phase = root / 'run/calibration' / regime
                result = plots.load_datasets(phase, 'calibration')
                if regime == 'fat':
                    # Distinct saved means check that each panel uses the right aggregate.
                    for values in result['means'].values():
                        values[:, 0] *= 2
                plots.save_aggregate(result, phase / 'aggregate')
            before = hashes(root / 'run')
            output = root / 'chosen-figures'
            saved = {}
            save_figure = plots.save_array_figure

            def capture(fig, destination, name):
                saved[name] = fig
                self.assertEqual(destination, output)
                if name == 'final_mse_vs_alpha_mean':
                    save_figure(fig, destination, name)
                else:
                    plt.close(fig)

            argv = ['plot_results', '--results', str(root), '--run-id', 'run',
                    '--phase', 'calibration', '--output', str(output)]
            with patch('sys.argv', argv), patch('sys.stdout', new_callable=io.StringIO), \
                 patch.object(plots, 'load_datasets', side_effect=AssertionError('Rereading raw results')), \
                 patch.object(plots, 'save_array_figure', side_effect=capture):
                plots.main()
            fig = saved['final_mse_vs_alpha_mean']
            self.assertEqual(len(fig.axes), 2)
            for ax, regime, expected in zip(fig.axes, ('Tall', 'Fat'), ([25., 35.], [50., 70.])):
                self.assertTrue(ax.get_title().startswith(regime))
                self.assertEqual(len(ax.lines), 1)
                self.assertEqual((ax.get_xscale(), ax.get_yscale()), ('log', 'log'))
                np.testing.assert_array_equal(ax.lines[0].get_xdata(), [.1, .4])
                np.testing.assert_array_equal(ax.lines[0].get_ydata(), expected)
                self.assertEqual([label.get_text() for label in ax.get_xticklabels()], ['0.1', '0.4'])
            self.assertTrue(fig.axes[0].get_shared_y_axes().joined(*fig.axes))
            self.assertTrue((output / 'final_mse_vs_alpha_mean.png').is_file())
            self.assertTrue((output / 'final_mse_vs_alpha_mean.pdf').is_file())
            self.assertEqual(before, hashes(root / 'run'))


if __name__ == '__main__':
    unittest.main()
