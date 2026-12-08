#!/usr/bin/env python3
"""Reproduce a minimal OpenSim MocoInverse run on a synthetic knee trajectory.

The installed Pose2Sim simple model has 40 generalized coordinates and no muscles.
MocoInverse adds reserve actuators, so this only checks dynamic optimization plumbing;
it is not muscle-recruitment or human-validation evidence.
"""
from __future__ import annotations

import importlib.util
import hashlib
import json
import math
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import opensim


def default_model() -> Path:
    spec = importlib.util.find_spec("Pose2Sim")
    if spec is None or spec.origin is None:
        raise RuntimeError("Pose2Sim is required to locate Model_Pose2Sim_simple.osim")
    path = Path(spec.origin).parent / "OpenSim_Setup" / "Model_Pose2Sim_simple.osim"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def write_kinematics(model: opensim.Model, path: Path, nframes: int = 11, duration_s: float = 0.5) -> str:
    coords = model.getCoordinateSet()
    names = [coords.get(i).getName() for i in range(coords.getSize())]
    coordinate = "knee_angle_r" if "knee_angle_r" in names else names[0]
    times = [i * duration_s / (nframes - 1) for i in range(nframes)]
    defaults = [coords.get(i).getDefaultValue() for i in range(coords.getSize())]
    with path.open("w", encoding="utf-8") as stream:
        stream.write(
            "Coordinates\nversion=1\n"
            f"nRows={nframes}\nnColumns={len(names) + 1}\n"
            "inDegrees=no\nendheader\n"
        )
        stream.write("time\t" + "\t".join(names) + "\n")
        for t in times:
            values = list(defaults)
            index = names.index(coordinate)
            values[index] += 0.15 * math.sin(2 * math.pi * t)
            stream.write(f"{t:.8f}\t" + "\t".join(f"{value:.10g}" for value in values) + "\n")
    return coordinate


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path)
    parser.add_argument("--solution", type=Path, default=Path("experiments/muscle_dynamics/moco_demo_solution.sto"))
    parser.add_argument("--output", type=Path, default=Path("experiments/muscle_dynamics/moco_demo.json"))
    args = parser.parse_args()

    model_path = (args.model or default_model()).resolve()
    model = opensim.Model(str(model_path))
    if model.getMuscles().getSize() != 0:
        raise ValueError("This controlled demo must use a no-muscle model")
    if any(model.getCoordinateSet().get(i).get_locked() for i in range(model.getCoordinateSet().getSize())):
        raise ValueError("Moco does not support locked coordinates in this experiment")

    with tempfile.TemporaryDirectory(prefix="nvg_moco_") as temp_dir:
        motion_path = Path(temp_dir) / "synthetic_knee.mot"
        coordinate = write_kinematics(model, motion_path)
        processor = opensim.ModelProcessor(str(model_path))
        processor.append(opensim.ModOpAddReserves(1.0))

        tool = opensim.MocoInverse()
        tool.setName("nevergear_moco_smoke")
        tool.setModel(processor)
        tool.setKinematics(opensim.TableProcessor(str(motion_path)))
        tool.set_kinematics_allow_extra_columns(True)
        tool.set_mesh_interval(0.1)
        tool.set_initial_time(0.0)
        tool.set_final_time(0.5)
        tool.set_max_iterations(100)

        start = time.perf_counter()
        inverse_solution = tool.solve()
        elapsed_s = time.perf_counter() - start
        solution = inverse_solution.getMocoSolution()
        if not solution.success():
            raise RuntimeError(f"Moco failed: {solution.getStatus()}")
        args.solution.parent.mkdir(parents=True, exist_ok=True)
        solution.write(str(args.solution))

    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": str(model_path),
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "opensim_version": opensim.GetVersion(),
        "method": "OpenSim MocoInverse + ModOpAddReserves",
        "model_muscle_count": 0,
        "model_coordinate_count": model.getCoordinateSet().getSize(),
        "synthetic_kinematics": {"coordinate": coordinate, "frames": 11, "duration_s": 0.5,
                                  "sinusoid_amplitude_rad": 0.15},
        "solution_success": bool(solution.success()),
        "solution_status": str(solution.getStatus()),
        "solution_objective": float(solution.getObjective()),
        "solution_mesh_points": int(solution.getNumTimes()),
        "wall_time_s": elapsed_s,
        "solution_file": str(args.solution),
        "interpretation": "solver plumbing only; reserve torques, no muscles, synthetic motion, no human accuracy claim",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
