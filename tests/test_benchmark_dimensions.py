"""Revised benchmark checks using tiny datasets and mocked worker launches."""

import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from sim import benchmark_figure1 as benchmark


class TestBenchmarkDimensions(unittest.TestCase):
    def test_revised_configurations_and_payloads_without_large_allocations(self):
        self.assertEqual(benchmark.SHARED, dict(k=24, L=32, x_min=0.5, x_max=1.5,
                                              sigma_z2=16.0, repeat_index=0))
        for regime, m, seed, mib, methods in (
            ("tall", 1920, 2026102801, 225.0, [("alg1", None), ("pgd", 0.125)]),
            ("fat", 120, 2026102802, 14.0625, [("alg2", None), ("pgd", 4.0), ("pgd_g", 4.0)]),
        ):
            with self.subTest(regime=regime):
                config = benchmark.configuration(regime)
                self.assertEqual(config, dict(benchmark.SHARED, n=480, m=m, seed=seed))
                self.assertEqual(config["n"] // config["k"], 20)
                self.assertEqual(config["n"] % config["k"], 0)
                self.assertEqual(benchmark.CONFIGS[regime]["methods"], methods)
                memory = benchmark.memory_estimate(config, reduced_tall=regime == "tall")
                # Broadcast views expose the full logical shapes/payloads, backed by one scalar.
                A = np.broadcast_to(np.float64(0), (config["L"], m, config["n"]))
                self.assertEqual(memory["sensing_bytes"], A.nbytes)
                self.assertEqual(memory["sensing_MiB"], mib)
                if regime == "tall":
                    u = np.broadcast_to(np.float64(0), (config["L"], config["n"]))
                    B = np.broadcast_to(np.float64(0), (config["L"], config["n"], config["n"]))
                    self.assertEqual(u.shape, (32, 480))
                    self.assertEqual(B.shape, (32, 480, 480))
                    self.assertEqual(memory["expected_prepared_bytes"], u.nbytes + B.nbytes + 8)
                    self.assertEqual(memory["one_reduced_covariance_bytes"], 480 * 480 * 8)
                else:
                    self.assertEqual(memory["one_covariance_bytes"], 120 * 120 * 8)
                    self.assertEqual(memory["one_rectangular_temporary_bytes"], 120 * 480 * 8)

    def tiny_worker(self, regime):
        configs = {name: dict(config, n=6, m=12 if name == "tall" else 3)
                   for name, config in benchmark.CONFIGS.items()}
        # Vary bounds/repeat too, so fixed values cannot silently bypass configuration.
        shared = dict(benchmark.SHARED, k=3, x_min=0.4, x_max=1.6, repeat_index=2)
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(benchmark, "CONFIGS", configs), \
             patch.object(benchmark, "SHARED", shared), \
             patch.object(benchmark, "generate_dataset", wraps=benchmark.generate_dataset) as generate, \
             patch.object(benchmark, "make_initializations", wraps=benchmark.make_initializations) as starts, \
             patch.object(benchmark, "prepare_tall_likelihood", wraps=benchmark.prepare_tall_likelihood) as prepare, \
             patch.object(benchmark, "tall_loss_and_grad", wraps=benchmark.tall_loss_and_grad) as reduced, \
             patch.object(benchmark, "loss_and_grad", wraps=benchmark.loss_and_grad) as full, \
             patch.object(benchmark, "run_pgd", wraps=benchmark.run_pgd) as solve, \
             patch.object(benchmark, "project_euclidean", wraps=benchmark.project_euclidean) as project, \
             patch("sys.stdout", new_callable=io.StringIO):
            output = Path(directory)
            config = benchmark.configuration(regime)
            benchmark.worker(regime, output, float("inf"), reduced_tall=regime == "tall")
            report = json.loads((output / f"{regime}.json").read_text())
            self.assertEqual(report["status"], "completed")
            self.assertEqual(report["configuration"], config)
            generate.assert_called_once_with(**config)
            self.assertEqual(starts.call_args.args[1], config["repeat_index"])
            self.assertEqual(report["array_payload_bytes"]["A"], 32 * config["m"] * 6 * 8)
            self.assertEqual(solve.call_count, len(configs[regime]["methods"]))
            self.assertEqual(project.call_count, 4 * solve.call_count)
            A, y = solve.call_args_list[0].args[1:3]
            self.assertFalse(A.flags.writeable)
            self.assertFalse(y.flags.writeable)
            midpoint = (config["x_min"]**2 + config["x_max"]**2) / 2
            prepared = solve.call_args.kwargs["prepared_tall"]
            for call, (method, alpha) in zip(solve.call_args_list, configs[regime]["methods"]):
                s0, sensing, observations, variance, k, x_min, x_max = call.args
                np.testing.assert_array_equal(s0, np.full(6, midpoint, dtype=np.float64))
                self.assertIs(sensing, A)
                self.assertIs(observations, y)
                self.assertEqual((variance, k, x_min, x_max), (16.0, 3, 0.4, 1.6))
                self.assertEqual(call.kwargs, dict(T=3, method=method, alpha=alpha,
                                                   prepared_tall=prepared))
                measurement = report["methods"][method]
                self.assertEqual(measurement["alpha"], alpha)
                self.assertEqual(measurement["updates"], 3)
                self.assertEqual(measurement["recorded_states"], 4)
                self.assertEqual(measurement["likelihood_gradient_evaluations"], 4)
                self.assertEqual(len(measurement["evaluations"]), 4)
                with np.load(output / f"{regime}_{method}.npz") as saved:
                    self.assertEqual(saved["s"].shape, (4, 6))
                    self.assertEqual(saved["s"].dtype, np.dtype(np.float64))
            for call in project.call_args_list:
                self.assertEqual(call.args[1:], (3, 0.4, 1.6))
            self.assertEqual(report["warmup"]["evaluations"], 1)
            if regime == "tall":
                prepare.assert_called_once()
                self.assertIs(prepare.call_args.args[0], A)
                self.assertIs(prepare.call_args.args[1], y)
                self.assertEqual(prepare.call_args.args[2], 16.0)
                self.assertEqual(report["preparation_calls"], 1)
                self.assertEqual(report["preparation_qr_calls"], 32)
                self.assertEqual(report["prepared_shapes"], dict(u=[32, 6], B=[32, 6, 6], constant=[]))
                self.assertIn("32 thin QR", report["preprocessing_note"])
                self.assertEqual(sum(report["prepared_payload_bytes"].values()),
                                 report["memory_estimate"]["expected_prepared_bytes"])
                self.assertEqual(reduced.call_count, 1 + 2 * 4)
                for call in reduced.call_args_list:
                    self.assertIs(call.args[1], prepared)
                self.assertFalse(prepared[0].flags.writeable)
                self.assertFalse(prepared[1].flags.writeable)
                full.assert_not_called()
            else:
                prepare.assert_not_called()
                reduced.assert_not_called()
                self.assertIsNone(prepared)
                self.assertEqual(full.call_count, 1 + 3 * 4)
            return report

    def test_tall_worker_prepares_once_and_reuses_32_looks(self):
        self.tiny_worker("tall")

    def test_fat_worker_propagates_parameters_to_all_three_methods(self):
        self.tiny_worker("fat")

    def test_forecast_keeps_workload_and_charges_dataset_costs_once(self):
        measured = dict(evaluations=[dict(wall_seconds=2.0)] * 4,
                        evaluation_seconds_range=[2.0, 2.0], non_likelihood_seconds=0.3,
                        output=dict(seconds=0.4, sizes=dict(trace_npz_bytes=100,
                                                          iterations_csv_bytes=200,
                                                          summary_csv_bytes=50)))
        for regime, paper in (("tall", "alg1"), ("fat", "alg2")):
            with self.subTest(regime=regime):
                report = dict(configuration=benchmark.configuration(regime),
                              methods={method: measured for method, _ in benchmark.CONFIGS[regime]["methods"]},
                              data_generation_seconds=3.0, preprocessing_seconds=5.0,
                              four_start_construction_seconds=7.0, dataset_write_seconds=11.0,
                              dataset_npz_bytes=100)
                forecast = benchmark.forecast(report, regime)
                for stage, datasets, counts in (
                    ("calibration", 10, {"pgd": 10 * 20 * 4}),
                    ("evaluation", 100, {paper: 100 * 4, "pgd": 100 * 4}),
                ):
                    result = forecast[stage]
                    self.assertEqual(result["datasets"], datasets)
                    self.assertEqual(result["trajectories"], sum(counts.values()))
                    self.assertEqual(result["evaluations"], sum(counts.values()) * 101)
                    self.assertEqual(result["data_generation_seconds"], datasets * 3.0)
                    self.assertEqual(result["reusable_preprocessing_seconds"], datasets * 5.0)
                    self.assertEqual(result["start_and_dataset_write_seconds"], datasets * 18.0)
                    self.assertEqual(result["solver_seconds_by_method"],
                                     {method: count * (101 * 2.0 + 100 / 3 * 0.3)
                                      for method, count in counts.items()})
                self.assertEqual(forecast["disk"]["uncompressed_state_payload_bytes"],
                                 1600 * 101 * 480 * 8)
                self.assertEqual(forecast["disk"]["uncompressed_dataset_payload_bytes"],
                                 110 * 5 * 480 * 8)
                if regime == "fat":
                    self.assertEqual(forecast["optional_fat_pgd_g"]["datasets"], 0)
                    self.assertEqual(forecast["optional_fat_pgd_g"]["data_generation_seconds"], 0)
                    self.assertEqual(forecast["optional_fat_pgd_g"]["reusable_preprocessing_seconds"], 0)
                else:
                    self.assertNotIn("optional_fat_pgd_g", forecast)

    def test_fresh_both_reporting_and_sequential_worker_dispatch(self):
        calls = []
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "job_123"

            def launch(args, **kwargs):
                regime = args[args.index("--worker") + 1]
                calls.append((regime, args))
                benchmark.save_json(output / f"{regime}.json", dict(status="completed", methods={}))
                return subprocess.CompletedProcess(args, 0)

            stage = dict(total_seconds=1, trajectories=800, evaluations=80800,
                         datasets=10, observed_call_range_sensitivity_seconds=[1, 1])
            forecast = dict(calibration=stage, evaluation=dict(stage, datasets=100),
                            optional_fat_pgd_g={})
            with patch("sys.argv", ["benchmark", "--fresh-both", "--output", str(output)]), \
                 patch.object(benchmark, "REFERENCE", Path(directory) / "absent_history"), \
                 patch.object(benchmark, "command", return_value={}), \
                 patch.object(benchmark, "environment", return_value={}), \
                 patch.object(benchmark, "preservation_hashes", return_value={}), \
                 patch.object(benchmark, "forecast", return_value=forecast), \
                 patch.object(benchmark.subprocess, "run", side_effect=launch), \
                 patch("sys.stdout", new_callable=io.StringIO):
                benchmark.main()
                # The same job directory must never overwrite existing measurements.
                with self.assertRaises(FileExistsError):
                    benchmark.main()
            summary = json.loads((output / "summary.json").read_text())
        self.assertEqual([regime for regime, _ in calls], ["tall", "fat"])
        self.assertIn("--reduced-tall", calls[0][1])
        self.assertNotIn("--reduced-tall", calls[1][1])
        self.assertEqual(summary["status"], "completed")
        self.assertNotIn("historical_source", summary)
        protocol = summary["protocol"]
        self.assertEqual((protocol["L"], protocol["k"], protocol["dtype"]), (32, 24, "float64"))
        self.assertEqual(protocol["configurations"],
                         {regime: benchmark.configuration(regime) for regime in ("tall", "fat")})
        self.assertEqual(protocol["block_sizes"], dict(tall=20, fat=20))
        self.assertEqual(protocol["initialization"], "s0[j] = 1.25")
        self.assertEqual(protocol["forecast_workload"], dict(calibration_datasets=10, alphas=20,
                                                           starts=4, updates=100,
                                                           evaluation_datasets=100))
        self.assertIn("timing placeholders", protocol["selection"])


if __name__ == "__main__":
    unittest.main()
