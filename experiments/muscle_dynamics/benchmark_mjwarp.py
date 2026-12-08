#!/usr/bin/env python3
"""Compare MuJoCo single-world latency with MJWarp throughput on MyoFullBody.

Run on a CUDA machine with `mujoco-warp` installed:
  python benchmark_mjwarp.py /path/to/myofullbody.mjb

This is a simulation-throughput benchmark, not a human-accuracy experiment.
"""
from __future__ import annotations

import json
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import mujoco
import numpy as np


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "n": len(values),
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "mean_ms": float(statistics.fmean(values)),
    }


def gpu_info() -> str | None:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
            timeout=10,
        ).strip()
    except Exception as exc:
        return f"unavailable: {exc}"


def cpu_benchmark(model: mujoco.MjModel, warmup: int = 50, steps: int = 300) -> dict:
    data = mujoco.MjData(model)
    for _ in range(warmup):
        mujoco.mj_step(model, data)
    samples = []
    start = time.perf_counter()
    for _ in range(steps):
        t0 = time.perf_counter()
        mujoco.mj_step(model, data)
        samples.append((time.perf_counter() - t0) * 1000)
    elapsed = time.perf_counter() - start
    return {
        "steps": steps,
        "latency": summarize(samples),
        "steps_per_second": steps / elapsed,
        "simulated_worlds_per_second": steps / elapsed,
        "final_qpos_norm": float(np.linalg.norm(data.qpos)),
    }


def warp_benchmark(model: mujoco.MjModel, world_counts: list[int]) -> list[dict]:
    try:
        import mujoco_warp as mjw
        import warp as wp
    except Exception as exc:
        return [{"nworld": nworld, "status": "unavailable",
                 "error": f"{type(exc).__name__}: {exc}"} for nworld in world_counts]

    results = []
    for nworld in world_counts:
        row = {"nworld": nworld}
        try:
            wm = mjw.put_model(model)
            wd = mjw.make_data(model, nworld=nworld)
            # Trigger compilation and allocator setup before timing.
            for _ in range(20):
                mjw.step(wm, wd)
            wd.qpos.numpy()

            # Synchronized single-step latency, including launch and device completion.
            latency_samples = []
            for _ in range(25):
                t0 = time.perf_counter()
                mjw.step(wm, wd)
                wd.qpos.numpy()
                latency_samples.append((time.perf_counter() - t0) * 1000)

            # Amortized throughput. Materializing qpos at the end synchronizes queued CUDA work.
            measured_steps = 500
            start = time.perf_counter()
            for _ in range(measured_steps):
                mjw.step(wm, wd)
            qpos = wd.qpos.numpy()
            elapsed = time.perf_counter() - start
            row.update(
                status="ok",
                synchronized_step_latency=summarize(latency_samples),
                measured_steps=measured_steps,
                elapsed_s=elapsed,
                steps_per_second=measured_steps / elapsed,
                simulated_worlds_per_second=(measured_steps * nworld) / elapsed,
                final_qpos_norm=float(np.linalg.norm(qpos)),
            )

            # CUDA graph replay isolates launch overhead for a steady-state workload.
            try:
                with wp.ScopedCapture() as capture:
                    mjw.step(wm, wd)
                graph = capture.graph
                repeats = 1000
                start = time.perf_counter()
                for _ in range(repeats):
                    wp.capture_launch(graph)
                qpos_graph = wd.qpos.numpy()
                graph_elapsed = time.perf_counter() - start
                row["cuda_graph"] = {
                    "steps": repeats,
                    "elapsed_s": graph_elapsed,
                    "steps_per_second": repeats / graph_elapsed,
                    "simulated_worlds_per_second": repeats * nworld / graph_elapsed,
                    "final_qpos_norm": float(np.linalg.norm(qpos_graph)),
                }
            except Exception as exc:
                row["cuda_graph"] = {"status": "unsupported", "error": str(exc)}
        except Exception as exc:
            row.update(status="unsupported", error=f"{type(exc).__name__}: {exc}")
        results.append(row)
    return results


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(f"usage: {sys.argv[0]} MODEL.mjb [OUTPUT.json]")
    model_path = Path(sys.argv[1]).resolve()
    output_path = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else Path("mjwarp_benchmark.json")
    model = mujoco.MjModel.from_binary_path(str(model_path))
    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": str(model_path),
        "mujoco_version": mujoco.__version__,
        "dimensions": {"nq": model.nq, "nv": model.nv, "nu": model.nu, "nbody": model.nbody,
                       "ngeom": model.ngeom, "na": model.na},
        "gpu": gpu_info(),
        "cpu_mujoco": cpu_benchmark(model),
        "mjwarp": warp_benchmark(model, [1, 8, 32, 128]),
        "scope": "simulation throughput and single-world latency; no human accuracy claim",
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"output: {output_path}")


if __name__ == "__main__":
    main()
