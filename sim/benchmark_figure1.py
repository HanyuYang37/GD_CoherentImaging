"""Short cost benchmark only: no calibration or stepsize selection.

Run from the repository root with .venv/bin/python -m sim.benchmark_figure1.
Add --reduced-tall to benchmark only the prepared tall likelihood and reuse
the original report's fat timings in a separate results directory.
Use --fresh-both --output PATH to newly measure reduced tall and full fat,
without reading historical results (the mode used by the Slurm script).
Each regime runs in a fresh, sequential subprocess. Only existing numerical
functions are used; the likelihood wrapper measures calls without changing them.
"""

import argparse
import contextlib
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import tempfile
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np
import scipy

from sim.data import generate_dataset
from sim.experiments import IDENTIFIERS, METRICS, make_initializations, trajectory_metrics
from sim.likelihood import loss_and_grad, prepare_tall_likelihood, tall_loss_and_grad
from sim.projections import project_euclidean
from sim.solvers import run_pgd


CONFIGS = {
    "tall": dict(n=480, m=1920, seed=2026102801, methods=[("alg1", None), ("pgd", 0.125)]),
    "fat": dict(n=480, m=120, seed=2026102802,
                methods=[("alg2", None), ("pgd", 4.0), ("pgd_g", 4.0)]),
}
SHARED = dict(k=24, L=32, x_min=0.5, x_max=1.5, sigma_z2=16.0, repeat_index=0)
FLOAT64_BYTES = np.dtype(np.float64).itemsize
MIB = 2**20
REFERENCE = Path("results/benchmark_figure1")


def configuration(regime):
    return {**SHARED, **{key: value for key, value in CONFIGS[regime].items() if key != "methods"}}


def command(args):
    try:
        result = subprocess.run(args, capture_output=True, text=True, check=False)
    except OSError as exc:
        return dict(command=args, returncode=None, stdout="", stderr=str(exc))
    return dict(command=args, returncode=result.returncode,
                stdout=result.stdout.strip(), stderr=result.stderr.strip())


def peak_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def save_json(path, value):
    """Publish a completed write atomically, preserving the previous checkpoint."""
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(value, handle, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, path)  # The completed temporary file is closed first.
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def preservation_hashes(include_reference=False):
    """Include ignored pilot NPZs and the user's pre-existing untracked tests."""
    roots = ("sim", "configs", "tests", "results/pilot")
    if include_reference:
        roots += (str(REFERENCE),)
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for root in roots
            for p in sorted(Path(root).rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts
            and p.name != "benchmark_figure1.py"}
    hashes["README.md"] = hashlib.sha256(Path("README.md").read_bytes()).hexdigest()
    return hashes


def environment():
    builds = {}
    for name, module in (("numpy", np), ("scipy", scipy)):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            module.show_config()
        builds[name] = buffer.getvalue()
    thread_names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                    "OMP_DYNAMIC", "MKL_DYNAMIC", "OMP_PROC_BIND", "OMP_PLACES")
    slurm_names = ("SLURM_JOB_ID", "SLURM_JOB_NODELIST", "SLURM_JOB_ACCOUNT",
                   "SLURM_JOB_PARTITION", "SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE",
                   "SLURM_NTASKS", "SLURM_NNODES", "SLURM_MEM_PER_NODE",
                   "SLURM_CPU_BIND_TYPE", "SLURM_CPU_BIND_LIST")
    if sys.platform == "darwin":
        hardware = command(["sysctl", "hw.memsize", "hw.physicalcpu", "hw.logicalcpu",
                            "hw.ncpu", "hw.model", "machdep.cpu.brand_string"])
        memory = command(["vm_stat"])
    else:
        hardware = command(["lscpu"])
        memory = command(["free", "-b"])
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    return dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                numpy=np.__version__, scipy=scipy.__version__, logical_cpus=os.cpu_count(),
                hostname=platform.node(), hardware=hardware, host_memory=memory, builds=builds,
                cpu_affinity=affinity, slurm={name: os.environ.get(name) for name in slurm_names},
                allocation_note="Host CPU/RAM totals differ from Slurm allocation; affinity is the controller's allowed CPU set, inherited by workers.",
                thread_environment={name: os.environ.get(name) for name in thread_names},
                active_blas_threads=None,
                thread_note="Thread variables are requested limits, not observed active threads. Active BLAS thread count is not measured.")


def memory_estimate(config, reduced_tall=False):
    n, m, L = (config[key] for key in ("n", "m", "L"))
    sensing = FLOAT64_BYTES * L * m * n
    square, rectangular = FLOAT64_BYTES * m * m, FLOAT64_BYTES * m * n
    if reduced_tall:
        return dict(sensing_bytes=sensing, sensing_MiB=sensing / MIB,
                    expected_prepared_bytes=FLOAT64_BYTES * (L * n + L * n * n + 1),
                    one_reduced_covariance_bytes=FLOAT64_BYTES * n * n,
                    note="A/y retained throughout; QR/LAPACK workspaces and allocator retention "
                         "not estimated. Measured worker peak includes preparation and solves.")
    # Tall: noise, old covariance/cholesky/B, and new product plus sum.
    # Fat: also allow rectangular temporaries and triangular-solve copies.
    temporary = max(5 * square + rectangular, 4 * square + 3 * rectangular)
    return dict(sensing_bytes=sensing, sensing_MiB=sensing / MIB,
                one_covariance_bytes=square, one_rectangular_temporary_bytes=rectangular,
                estimated_likelihood_temporary_bytes=temporary,
                estimated_A_plus_temporary_bytes=sensing + temporary,
                note="Conservative live-array estimate, not measured peak. Excludes interpreter, "
                     "small vectors/histories, allocator retention and BLAS/LAPACK workspaces. "
                     "Looks are processed sequentially; temporary cost is not multiplied by L.")


def write_trace(path, trace, truth, method, alpha, regime, config):
    """Measure the current NPZ+CSV representation, without invoking run_pilot."""
    start = perf_counter()
    metrics = trajectory_metrics(trace, truth, config["x_min"]**2, config["x_max"]**2)
    np.savez_compressed(path / f"{regime}_{method}.npz", s=trace["s"])
    # CSVs are sizing probes only; metrics are retained in the compact JSON.
    with tempfile.TemporaryDirectory(dir=path) as tmp:
        iteration_path = Path(tmp) / "iterations.csv"
        summary_path = Path(tmp) / "trajectories.csv"
        identifiers = dict(trajectory=f"evaluation_r100_1_{method}_nonconstant",
                           phase="evaluation", repeat=100, method=method,
                           initialization="nonconstant", alpha=alpha)
        with iteration_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=IDENTIFIERS + ["iteration"] + METRICS)
            writer.writeheader()
            for t in range(len(trace["s"])):
                row = dict(identifiers, iteration=t)
                row.update({name: float(values[t]) for name, values in metrics.items()})
                row["rms_change"] = "" if t == 0 else row["rms_change"]
                writer.writerow(row)
        row = dict(identifiers, requested_updates=3, recorded_states=4, status="completed",
                   error="", solver_seconds=0.0, tail_loss_mean="",
                   trace_file=f"trajectories/{identifiers['trajectory']}.npz",
                   dataset_file="datasets/repeat_100.npz")
        row.update({f"final_{name}": float(values[-1]) for name, values in metrics.items()})
        with summary_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        sizes = dict(trace_npz_bytes=(path / f"{regime}_{method}.npz").stat().st_size,
                     iterations_csv_bytes=iteration_path.stat().st_size,
                     summary_csv_bytes=summary_path.stat().st_size)
    elapsed = perf_counter() - start
    serial_metrics = {name: [None if not np.isfinite(v) else float(v) for v in values]
                      for name, values in metrics.items()}
    return dict(seconds=elapsed, sizes=sizes, metrics=serial_metrics,
                note="Includes metrics, compression, CSVs and temporary-file handling; close/flush, no fsync.")


def worker(regime, output, max_evaluation_seconds, reduced_tall=False):
    assert not reduced_tall or regime == "tall"
    specific = CONFIGS[regime]
    config = configuration(regime)
    n, m, L, k = (config[key] for key in ("n", "m", "L", "k"))
    assert n % k == 0, "Benchmark requires equal contiguous blocks"
    x_min, x_max = config["x_min"], config["x_max"]
    lower, upper = x_min**2, x_max**2
    report = dict(configuration=config, memory_estimate=memory_estimate(config, reduced_tall), methods={},
                  measurement_origin="Newly measured in this invocation", worker_pid=os.getpid(),
                  preprocessing_seconds=0.0,
                  preprocessing_note="No reusable likelihood preprocessing in current implementation.")
    def checkpoint():
        report["peak_process_rss_bytes"] = peak_bytes()
        save_json(output / f"{regime}.json", report)
    report["status"] = "generating"
    checkpoint()
    print(f"{regime}: pre-run memory estimate {report['memory_estimate']}", flush=True)
    start = perf_counter()
    x_star, A, y = generate_dataset(**config)
    report["data_generation_seconds"] = perf_counter() - start
    s0 = np.full(n, (lower + upper) / 2, dtype=np.float64)
    for value, shape in ((x_star, (n,)), (A, (L, m, n)), (y, (L, m)), (s0, (n,))):
        assert value.shape == shape and value.dtype == np.float64
        # Check one look at a time to avoid a full sensing-sized Boolean array.
        assert all(np.isfinite(part).all() for part in value)
        value.flags.writeable = False
    assert A.nbytes == report["memory_estimate"]["sensing_bytes"]
    assert np.all((x_star >= x_min) & (x_star <= x_max))
    blocks = x_star.reshape(k, n // k)
    assert np.all(blocks == blocks[:, :1])
    report["array_payload_bytes"] = {"x_star": x_star.nbytes, "A": A.nbytes,
                                     "y": y.nbytes, "s0": s0.nbytes}
    report["signal_energy"] = float(x_star @ x_star)
    report["peak_rss_after_data_bytes"] = peak_bytes()
    start = perf_counter()
    starts = make_initializations({**config, "nonconstant_initialization": {"child_stream_index": 4}},
                                 config["repeat_index"])
    report["four_start_construction_seconds"] = perf_counter() - start
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        start = perf_counter()
        target = Path(tmp) / "dataset.npz"
        np.savez_compressed(target, x_star=x_star, initializations=np.stack(list(starts.values())))
        report["dataset_write_seconds"] = perf_counter() - start
        report["dataset_npz_bytes"] = target.stat().st_size
    del starts
    prepared = None
    if reduced_tall:
        report["status"] = "preparing"
        checkpoint()
        with patch("numpy.linalg.qr", wraps=np.linalg.qr) as qr:
            start = perf_counter()
            prepared = prepare_tall_likelihood(A, y, config["sigma_z2"])
            report["preprocessing_seconds"] = perf_counter() - start
        assert qr.call_count == config["L"]
        u, B, constant = prepared
        assert u.shape == (L, n) and B.shape == (L, n, n)
        for value in (u, B):
            assert value.dtype == np.float64 and np.isfinite(value).all()
            value.flags.writeable = False
        assert np.isfinite(constant) and np.asarray(constant).dtype == np.float64
        report["preprocessing_note"] = f"One preparation call / {L} thin QR factorizations; shared read-only cache for both methods."
        report["preparation_calls"] = 1
        report["preparation_qr_calls"] = qr.call_count
        report["prepared_payload_bytes"] = dict(u=u.nbytes, B=B.nbytes, constant=np.asarray(constant).nbytes)
        assert sum(report["prepared_payload_bytes"].values()) == report["memory_estimate"]["expected_prepared_bytes"]
        report["prepared_shapes"] = dict(u=list(u.shape), B=list(B.shape), constant=[])
        report["peak_rss_after_preparation_bytes"] = peak_bytes()
        print(f"{regime}: reduced preparation {report['preprocessing_seconds']:.3f}s", flush=True)
    report["status"] = "warmup"
    checkpoint()
    # This diagnostic duration is only a runtime gate, excluded from all solver forecasts.
    start = perf_counter()
    if reduced_tall:
        with patch("numpy.linalg.qr", side_effect=AssertionError("QR after preparation")):
            loss, grad = tall_loss_and_grad(s0, prepared)
    else:
        loss, grad = loss_and_grad(s0, A, y, config["sigma_z2"])
    duration = perf_counter() - start
    assert np.isfinite(loss) and grad.dtype == np.float64 and grad.shape == s0.shape
    assert np.isfinite(grad).all()
    report["warmup"] = dict(evaluations=1, gate_wall_seconds=duration,
                             excluded_from_solver_timing=True)
    checkpoint()
    print(f"{regime}: generated in {report['data_generation_seconds']:.3f}s; warm-up {duration:.3f}s", flush=True)
    if duration > max_evaluation_seconds:
        report["status"] = "stopped_after_expensive_warmup"
        checkpoint()
        return
    first_loss = None
    for method, alpha in specific["methods"]:
        evaluations = []
        evaluated = []
        def measured_likelihood(*args, **kwargs):
            if reduced_tall:
                assert args[1] is prepared
            wall, cpu = perf_counter(), process_time()
            result = (tall_loss_and_grad if reduced_tall else loss_and_grad)(*args, **kwargs)
            evaluations.append(dict(wall_seconds=perf_counter() - wall,
                                    process_cpu_seconds=process_time() - cpu))
            evaluated.append(result)
            print(f"{regime} {method}: evaluation {len(evaluations)}/4 "
                  f"{evaluations[-1]['wall_seconds']:.3f}s", flush=True)
            return result
        with contextlib.ExitStack() as guards:
            target = "sim.solvers.tall_loss_and_grad" if reduced_tall else "sim.solvers.loss_and_grad"
            guards.enter_context(patch(target, measured_likelihood))
            if reduced_tall:
                guards.enter_context(patch("sim.solvers.loss_and_grad", side_effect=AssertionError("Full covariance in reduced solver")))
                guards.enter_context(patch("numpy.linalg.qr", side_effect=AssertionError("QR inside solver")))
            start = perf_counter()
            trace = run_pgd(s0, A, y, config["sigma_z2"], k, x_min, x_max,
                            T=3, method=method, alpha=alpha, prepared_tall=prepared)
            elapsed = perf_counter() - start
        assert len(evaluations) == 4
        for name, shape in (("s", (4, n)), ("loss", (4,)), ("pg_residual", (4,))):
            assert trace[name].shape == shape and trace[name].dtype == np.float64
            assert np.isfinite(trace[name]).all()
        assert np.array_equal(trace["s"][0], s0)
        blocks = trace["s"].reshape(4, k, n // k)
        assert np.all(blocks == blocks[:, :, :1])
        assert np.all((trace["s"] >= lower) & (trace["s"] <= upper))
        if first_loss is None:
            first_loss = trace["loss"][0]
        assert trace["loss"][0] == first_loss
        # Validate recorded losses and diagnostics against the actual measured
        # gradients, outside solver timing and without extra likelihood calls.
        np.testing.assert_array_equal(trace["loss"], [value[0] for value in evaluated])
        residuals = []
        for state, (_, gradient) in zip(trace["s"], evaluated):
            assert gradient.shape == s0.shape and gradient.dtype == np.float64
            assert np.isfinite(gradient).all()
            projected = project_euclidean(state - gradient, k, x_min, x_max)
            residuals.append(np.linalg.norm(state - projected) / np.sqrt(n))
        np.testing.assert_allclose(trace["pg_residual"], residuals, rtol=0, atol=1e-14)
        writing = write_trace(output, trace, x_star, method, alpha, regime, config)
        report["methods"][method] = dict(alpha=alpha, alpha_role="timing placeholder only" if alpha else None,
            updates=3, recorded_states=4, likelihood_gradient_evaluations=4,
            solver_seconds=elapsed, seconds_per_recorded_state=elapsed / 4,
            evaluations=evaluations,
            evaluation_seconds_range=[min(e["wall_seconds"] for e in evaluations),
                                      max(e["wall_seconds"] for e in evaluations)],
            non_likelihood_seconds=elapsed - sum(e["wall_seconds"] for e in evaluations),
            trace_payload_bytes=sum(v.nbytes for v in trace.values()),
            likelihood_implementation="exact tall reduction" if reduced_tall else "full covariance",
            integration_checks="All recorded losses/residuals match measured evaluations; "
                               + ("same prepared tuple; full-likelihood and QR calls forbidden." if reduced_tall else "full reference."),
            checks="passed: shape, float64, finite, bounds, equal-block feasibility, shared s0/loss; fixed read-only A/y",
            output=writing)
        report["status"] = f"completed_{method}"
        checkpoint()
        del trace
        if max(e["wall_seconds"] for e in evaluations) > max_evaluation_seconds:
            report["status"] = "stopped_after_expensive_trajectory"
            checkpoint()
            return
    report["status"] = "completed"
    report["memory_measurement"] = "resource.getrusage(RUSAGE_SELF).ru_maxrss; fresh process per regime; includes warm-up and serialization"
    checkpoint()
    # A/y are released when this worker exits before the next worker is launched.


def forecast(report, regime):
    """Extrapolate costs, never generate calibration datasets or candidate runs."""
    methods = report["methods"]
    paper = "alg1" if regime == "tall" else "alg2"
    if not all(method in methods for method in (paper, "pgd")):
        return dict(status="incomplete measurements; no method-specific full forecast")
    dataset = (report["data_generation_seconds"] + report["preprocessing_seconds"]
               + report["four_start_construction_seconds"] + report["dataset_write_seconds"])
    def stage(counts, datasets):
        solver = {}
        for method, count in counts.items():
            measured = methods[method]
            mean_evaluation = sum(e["wall_seconds"] for e in measured["evaluations"]) / 4
            # Conservatively scale all residual/update/allocation overhead by updates.
            solver[method] = count * (101 * mean_evaluation
                                     + 100 / 3 * measured["non_likelihood_seconds"])
        writing = sum(count * 101 / 4 * methods[method]["output"]["seconds"]
                      for method, count in counts.items())
        total = sum(solver.values()) + datasets * dataset + writing
        sensitivity = [datasets * dataset + writing + sum(
            count * (101 * methods[method]["evaluation_seconds_range"][endpoint]
                     + 100 / 3 * methods[method]["non_likelihood_seconds"])
            for method, count in counts.items()) for endpoint in (0, 1)]
        return dict(trajectories=sum(counts.values()), evaluations=sum(counts.values()) * 101,
                    datasets=datasets, solver_seconds_by_method=solver,
                    data_generation_seconds=datasets * report["data_generation_seconds"],
                    reusable_preprocessing_seconds=datasets * report["preprocessing_seconds"],
                    start_and_dataset_write_seconds=datasets * (dataset - report["data_generation_seconds"]
                                                               - report["preprocessing_seconds"]),
                    approximate_trajectory_output_seconds=writing, total_seconds=total,
                    observed_call_range_sensitivity_seconds=sensitivity,
                    scenario_seconds=[0.7 * total, 1.5 * total])
    calibration = stage({"pgd": 800}, 10)
    evaluation = stage({paper: 400, "pgd": 400}, 100)
    counts = {paper: 400, "pgd": 1200}
    # Compression is extrapolated from four states: report raw payload as an alternative.
    disk = sum(count * 101 / 4 * (methods[method]["output"]["sizes"]["trace_npz_bytes"]
                 + methods[method]["output"]["sizes"]["iterations_csv_bytes"])
               + count * methods[method]["output"]["sizes"]["summary_csv_bytes"]
               for method, count in counts.items()) + 110 * report["dataset_npz_bytes"]
    n = report["configuration"]["n"]
    result = dict(calibration=calibration, evaluation=evaluation,
                  total_seconds=calibration["total_seconds"] + evaluation["total_seconds"],
                  disk=dict(compressed_short_trace_extrapolation_bytes=disk,
                            uncompressed_state_payload_bytes=1600 * 101 * n * FLOAT64_BYTES,
                            uncompressed_dataset_payload_bytes=110 * 5 * n * FLOAT64_BYTES,
                            note="Current scheme stores s histories, metric CSVs, truth and four starts; "
                                 "A/y not saved. Short-trace ZIP/CSV headers are overcounted; "
                                 "compression changes with trajectory. Settings negligible."))
    if "pgd_g" in methods:
        result["optional_fat_pgd_g"] = stage({"pgd_g": 400}, 0)
        sizes = methods["pgd_g"]["output"]["sizes"]
        result["optional_fat_pgd_g"]["disk_estimate_bytes"] = 400 * (
            101 / 4 * (sizes["trace_npz_bytes"] + sizes["iterations_csv_bytes"]) + sizes["summary_csv_bytes"])
        result["optional_fat_pgd_g"]["uncompressed_state_payload_bytes"] = 400 * 101 * n * FLOAT64_BYTES
    return result


def compare_reduced(summary, historical, output):
    """Compare saved measurements/traces only; never rerun the full likelihood."""
    old, new = historical["regimes"]["tall"], summary["regimes"]["tall"]
    assert old["configuration"] == new["configuration"]
    comparison = dict(reference=str(REFERENCE / "summary.json"), methods={})
    for method in ("alg1", "pgd"):
        previous, current = old["methods"][method], new["methods"][method]
        with np.load(REFERENCE / f"tall_{method}.npz") as saved, \
             np.load(output / f"tall_{method}.npz") as fresh:
            np.testing.assert_allclose(fresh["s"], saved["s"], rtol=1e-10, atol=1e-10)
            differences = dict(s=float(np.max(np.abs(fresh["s"] - saved["s"]))))
        for metric in METRICS:
            left = np.array([v for v in current["output"]["metrics"][metric] if v is not None])
            right = np.array([v for v in previous["output"]["metrics"][metric] if v is not None])
            np.testing.assert_allclose(left, right, rtol=1e-10, atol=1e-10)
            differences[metric] = float(np.max(np.abs(left - right)))
        comparison["methods"][method] = dict(
            historical_solver_seconds=previous["solver_seconds"],
            reduced_solver_seconds=current["solver_seconds"],
            approximate_solver_speedup=previous["solver_seconds"] / current["solver_seconds"],
            maximum_saved_trace_differences=differences)
    def total(report):
        return (report["data_generation_seconds"] + report["preprocessing_seconds"]
                + report["four_start_construction_seconds"] + report["dataset_write_seconds"]
                + sum(m["solver_seconds"] + m["output"]["seconds"] for m in report["methods"].values()))
    comparison["two_method_total"] = dict(
        historical_seconds=total(old), reduced_seconds=total(new),
        approximate_speedup=total(old) / total(new),
        definition="One dataset + one preparation + both three-update solvers + starts/output. "
                   "Warmups, startup, validation and report assembly excluded consistently.")
    comparison["caveat"] = "Separate short historical/current runs; timing variability confounds the speedup estimate. Trace comparison rtol=atol=1e-10."
    summary["comparison"] = comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--reduced-tall", action="store_true",
                       help="Run only reduced tall; reuse historical fat measurements.")
    modes.add_argument("--fresh-both", action="store_true",
                       help="Newly measure reduced tall and full fat; no historical data needed.")
    parser.add_argument("--max-evaluation-seconds", type=float, default=60.0)
    parser.add_argument("--configuration-timeout-seconds", type=float, default=600.0)
    parser.add_argument("--worker", choices=CONFIGS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.fresh_both and args.output is None:
        parser.error("--fresh-both requires an explicit --output directory (include the Slurm job ID)")
    if args.output is None:
        args.output = Path("results/benchmark_figure1_reduced") if args.reduced_tall else REFERENCE
    if args.worker:
        reduced = args.reduced_tall or (args.fresh_both and args.worker == "tall")
        worker(args.worker, args.output, args.max_evaluation_seconds, reduced)
        return
    historical = json.loads((REFERENCE / "summary.json").read_text()) if args.reduced_tall else None
    before = preservation_hashes(args.reduced_tall)
    args.output.mkdir(parents=True, exist_ok=False)
    configurations = {regime: configuration(regime) for regime in CONFIGS}
    summary = dict(started_at_utc=datetime.now(timezone.utc).isoformat(),
                   command=[sys.executable, "-m", "sim.benchmark_figure1", *sys.argv[1:]],
                   git_before=command(["git", "status", "--porcelain=v1", "--untracked-files=all"]),
                   git_head=command(["git", "rev-parse", "HEAD"]), environment=environment(),
                   regimes={}, forecasts={},
                   protocol=dict(updates=3, states=4, warmups_per_configuration=1,
                       L=SHARED["L"], k=SHARED["k"], dtype="float64", fallback_used=False,
                       configurations=configurations,
                       block_sizes={regime: config["n"] // config["k"]
                                    for regime, config in configurations.items()},
                       initialization=f"s0[j] = {(SHARED['x_min']**2 + SHARED['x_max']**2) / 2:g}",
                       model="Independent uniform amplitude blocks; variable energy; unscaled real Gaussian A; independent looks; fixed observations",
                       random_streams=f"SeedSequence([seed,{SHARED['repeat_index']}]).spawn(4): signal, sensing, speckle, noise",
                       selection="OPEN: benchmark alphas are timing placeholders. No automatic selection or grids run.",
                       future_grids={"tall": "np.geomspace(0.0625, 4.0, 20)", "fat": "np.geomspace(0.5, 32.0, 20)"},
                       forecast_workload=dict(calibration_datasets=10, alphas=20, starts=4,
                                              updates=100, evaluation_datasets=100),
                       future_diagnostics=["likelihood", "amplitude MSE", "projected-gradient residual", "iterate change"],
                       likelihood=("Newly measured exact reduced tall and full-covariance fat" if args.fresh_both
                                   else "Prepared exact tall reduction; fat timings reused from historical full-covariance benchmark"
                                   if args.reduced_tall else "Full m-by-m covariance in both regimes"),
                       limits=vars(args) | {"output": str(args.output)}),
                   assumptions=["101 evaluations per 100 updates; solver wall time divided by 4, not 3.",
                       "Sequential costs, dataset generated once and reused across methods/alphas/starts; 110 datasets per regime.",
                       "Forecast: 101*mean evaluation + (100/3)*remaining short solver time. This conservatively scales residual/allocation overhead along with updates.",
                       "One dataset, one start, four timed evaluations per method; no convergence claim or statistical confidence interval.",
                       "Scenario range 0.7x–1.5x is a planning sensitivity, not a measured confidence interval; long-run drift may exceed it.",
                       "Output scaling includes metrics/compression/CSV flush, excludes durable fsync; main output metadata negligible.",
                       "Preparation is charged once per dataset: 10 calibration + 100 evaluation, never per trajectory.",
                       "Observed-call min/max sensitivity holds other costs fixed; it is not a confidence interval.",
                       "No cluster speed assumption and no scaling by core count. Existing pilot auto-selection runner is not invoked."])
    save_json(args.output / "summary.json", summary)
    measured_regimes = ("tall",) if args.reduced_tall else tuple(CONFIGS)
    for regime in measured_regimes:
        start = perf_counter()
        try:
            completed = subprocess.run([sys.executable, "-m", "sim.benchmark_figure1", "--worker", regime,
                         "--output", str(args.output), "--max-evaluation-seconds", str(args.max_evaluation_seconds)]
                         + (["--reduced-tall"] if regime == "tall" and (args.reduced_tall or args.fresh_both) else []),
                         timeout=args.configuration_timeout_seconds, check=False)
            state = dict(returncode=completed.returncode)
        except subprocess.TimeoutExpired:
            state = dict(timeout=True)
        state["worker_wall_seconds"] = perf_counter() - start
        worker_file = args.output / f"{regime}.json"
        result = {"methods": {}}
        try:
            checkpoint = json.loads(worker_file.read_text())
            if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("methods"), dict):
                raise ValueError("worker checkpoint must be an object with a methods object")
            result = checkpoint
            regime_forecast = forecast(result, regime)
            if result.get("status") == "completed" and "status" in regime_forecast:
                raise ValueError("completed worker checkpoint has incomplete method measurements")
        except (OSError, UnicodeError, ValueError, KeyError, TypeError) as exc:
            result["status"] = "checkpoint_read_error"
            result["checkpoint_read_error"] = f"{type(exc).__name__}: {exc}"
            result["checkpoint_file"] = str(worker_file)
            regime_forecast = {"status": "invalid checkpoint; no full forecast"}
        result["process"] = state
        summary["regimes"][regime] = result
        summary["forecasts"][regime] = regime_forecast
        save_json(args.output / "summary.json", summary)
        if "checkpoint_read_error" not in result and worker_file.exists():
            worker_file.unlink()
    if args.reduced_tall:
        summary["regimes"]["fat"] = dict(historical["regimes"]["fat"],
            measurement_origin="REUSED HISTORICAL; not run in this benchmark")
        summary["historical_source"] = dict(path=str(REFERENCE / "summary.json"),
            started_at_utc=historical["started_at_utc"], environment=historical["environment"],
            sha256=hashlib.sha256((REFERENCE / "summary.json").read_bytes()).hexdigest())
        summary["forecasts"]["fat"] = forecast(summary["regimes"]["fat"], "fat")
        if summary["regimes"]["tall"].get("status") == "completed":
            compare_reduced(summary, historical, args.output)
    completed = all(summary["regimes"][regime].get("status") == "completed"
                    and summary["regimes"][regime]["process"].get("returncode") == 0
                    for regime in measured_regimes)
    summary["status"] = "completed" if completed else "incomplete"
    if (args.reduced_tall or args.fresh_both) and completed:
        combined = {}
        for stage in ("calibration", "evaluation"):
            sources = [summary["forecasts"][regime][stage] for regime in ("tall", "fat")]
            combined[stage] = dict(total_seconds=sum(s["total_seconds"] for s in sources),
                trajectories=sum(s["trajectories"] for s in sources),
                evaluations=sum(s["evaluations"] for s in sources),
                datasets=sum(s["datasets"] for s in sources),
                observed_call_range_sensitivity_seconds=[sum(
                    s["observed_call_range_sensitivity_seconds"][i] for s in sources) for i in (0, 1)])
        combined["total_seconds"] = sum(combined[s]["total_seconds"] for s in ("calibration", "evaluation"))
        combined["optional_fat_pgd_g"] = summary["forecasts"]["fat"]["optional_fat_pgd_g"]
        combined["note"] = ("Both regimes newly measured" if args.fresh_both else "New tall plus historical fat") + "; optional ablation excluded from main totals."
        summary["combined_forecast"] = combined
    after = preservation_hashes(args.reduced_tall)
    summary["preservation"] = dict(files_checked=len(before), unchanged=before == after,
                                   changed=[p for p in before if before[p] != after.get(p)])
    summary["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    save_json(args.output / "summary.json", summary)
    assert before == after, "Pre-existing source/tests/pilot changed during benchmark"
    print(f"Saved {args.output / 'summary.json'}", flush=True)
    if not completed:
        raise SystemExit("Benchmark incomplete; completed measurements retained in summary.json")


if __name__ == "__main__":
    main()
