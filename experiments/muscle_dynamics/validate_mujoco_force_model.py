#!/usr/bin/env python3
"""Reproducible controlled check of MyoFullBody actuator force and activation identifiability.

Run with the project environment:
  .venv/bin/python experiments/muscle_dynamics/validate_mujoco_force_model.py

This is a model-mechanics experiment, not validation against human muscle activity.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from datetime import datetime, timezone

import mujoco
import myo_sim
import numpy as np
from scipy.optimize import linprog, lsq_linear

ROOT = Path(__file__).resolve().parents[2]
SOLVER_PATH = ROOT / "web_proto/scripts/mujoco-muscle-dynamics.py"
OUTPUT_PATH = Path(__file__).resolve().parent / "force_law_validation.json"

spec = importlib.util.spec_from_file_location("muscle_solver", SOLVER_PATH)
solver = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(solver)


def pct(values: np.ndarray) -> dict[str, float]:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    return {
        "mean": float(np.mean(x)),
        "p50": float(np.quantile(x, 0.50)),
        "p95": float(np.quantile(x, 0.95)),
        "max": float(np.max(x)),
    }


def tracked_dofs(model: mujoco.MjModel) -> list[int]:
    out = []
    for joint_name, _, _ in solver.ANGLE_TO_JNT.values():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if jid >= 0:
            out.append(int(model.jnt_dofadr[jid]))
    return sorted(set(out))


def joint_id(model: mujoco.MjModel, name: str) -> int:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
        raise ValueError(f"MyoFullBody joint missing: {name}")
    return jid


def set_state(model: mujoco.MjModel, data: mujoco.MjData, pose: dict[str, float], velocity: dict[str, float]) -> None:
    data.qpos[:] = model.qpos0
    data.qvel.fill(0)
    data.qacc.fill(0)
    for name, value in pose.items():
        jid = joint_id(model, name)
        data.qpos[model.jnt_qposadr[jid]] = model.qpos0[model.jnt_qposadr[jid]] + value
    for name, value in velocity.items():
        data.qvel[model.jnt_dofadr[joint_id(model, name)]] = value
    data.ctrl.fill(0)


def dense_moment(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    # MuJoCo stores one sparse row per actuator: [actuator, generalized coordinate].
    moment = np.zeros((model.nu, model.nv))
    mujoco.mju_sparse2dense(
        moment, data.actuator_moment, data.moment_rownnz, data.moment_rowadr, data.moment_colind
    )
    return moment


def sample_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    name: str,
    pose: dict[str, float],
    velocity: dict[str, float],
    rng: np.random.Generator,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    set_state(model, data, pose, velocity)
    data.act.fill(0)
    mujoco.mj_forward(model, data)
    force_zero = data.actuator_force.copy()
    moment = dense_moment(model, data)
    lengths = data.actuator_length.copy()
    velocities = data.actuator_velocity.copy()

    data.act.fill(1)
    mujoco.mj_forward(model, data)
    force_one = data.actuator_force.copy()
    capacity = force_one - force_zero

    activation = rng.uniform(0.05, 0.65, model.nu)
    data.act[:] = activation
    mujoco.mj_forward(model, data)
    force_actual = data.actuator_force.copy()
    moment_error = np.linalg.norm(moment.T @ force_actual - data.qfrc_actuator) / max(
        1.0, np.linalg.norm(data.qfrc_actuator)
    )
    affine_error = np.linalg.norm(force_actual - (force_zero + capacity * activation)) / max(
        1.0, np.linalg.norm(force_actual)
    )

    fmax = model.actuator_gainprm[:, 2].copy()
    dofs = tracked_dofs(model)
    actual_torque = data.qfrc_actuator[dofs].copy()
    A_legacy = moment[:, dofs].T * fmax[None, :]
    A_hill = moment[:, dofs].T * capacity[None, :]
    passive_torque = moment[:, dofs].T @ force_zero
    reg = 1e-2
    reg_mat = np.sqrt(reg) * np.eye(model.nu)
    legacy_fit = lsq_linear(
        np.vstack([A_legacy, reg_mat]),
        np.concatenate([actual_torque, np.zeros(model.nu)]),
        bounds=(0.0, 1.0), lsmr_tol="auto",
    ).x
    hill_fit = lsq_linear(
        np.vstack([A_hill, reg_mat]),
        np.concatenate([actual_torque - passive_torque, np.zeros(model.nu)]),
        bounds=(0.0, 1.0), lsmr_tol="auto",
    ).x
    legacy_model_torque = A_legacy @ legacy_fit
    legacy_actual_torque = moment[:, dofs].T @ (force_zero + capacity * legacy_fit)
    hill_actual_torque = moment[:, dofs].T @ (force_zero + capacity * hill_fit)
    norm_target = max(1.0, np.linalg.norm(actual_torque))
    legacy_fit_error = np.linalg.norm(legacy_model_torque - actual_torque) / norm_target
    legacy_realized_error = np.linalg.norm(legacy_actual_torque - actual_torque) / norm_target
    hill_fit_error = np.linalg.norm(hill_actual_torque - actual_torque) / norm_target
    hill_activation_rmse = float(np.sqrt(np.mean((hill_fit - activation) ** 2)))
    capacity_to_fmax = np.abs(capacity) / np.maximum(fmax, 1e-9)

    result = {
        "state": name,
        "nonzero_pose_offsets_rad": pose,
        "nonzero_joint_velocities_rad_s": velocity,
        "passive_force_norm_N": float(np.linalg.norm(force_zero)),
        "active_capacity_norm_N": float(np.linalg.norm(capacity)),
        "capacity_over_isometric_fmax": pct(capacity_to_fmax),
        "fraction_of_actuators_with_nonzero_passive_force": float(np.mean(np.abs(force_zero) > 1e-8)),
        "legacy_fmax_optimizer_model_residual": float(legacy_fit_error),
        "legacy_fmax_optimizer_realized_mujoco_residual": float(legacy_realized_error),
        "hill_force_aware_optimizer_realized_residual": float(hill_fit_error),
        "hill_optimizer_activation_rmse_vs_planted": hill_activation_rmse,
        "force_to_generalized_torque_relative_error": float(moment_error),
        "force_interpolation_relative_error": float(affine_error),
        "muscle_length_range_model_units": [float(np.min(lengths)), float(np.max(lengths))],
        "muscle_velocity_range_model_units_per_s": [float(np.min(velocities)), float(np.max(velocities))],
    }
    return result, moment, force_zero, capacity


def activation_intervals(
    model: mujoco.MjModel,
    moment: np.ndarray,
    force_zero: np.ndarray,
    capacity: np.ndarray,
    seed: int = 19,
) -> dict:
    dofs = tracked_dofs(model)
    active_map = moment[:, dofs].T * capacity[None, :]
    rank = int(np.linalg.matrix_rank(active_map))
    usable = np.flatnonzero(
        (np.abs(capacity) > 1e-6) & (np.linalg.norm(active_map, axis=0) > 1e-6)
    )
    rng = np.random.default_rng(seed)
    planted_ids = rng.choice(usable, size=min(24, len(usable)), replace=False)
    planted = np.zeros(model.nu)
    planted[planted_ids] = rng.uniform(0.05, 0.5, len(planted_ids))
    target = active_map @ planted

    row_scale = np.maximum(np.max(np.abs(active_map), axis=1), 1e-9)
    a_eq = active_map / row_scale[:, None]
    b_eq = target / row_scale
    inspect_ids = rng.choice(usable, size=min(10, len(usable)), replace=False)
    intervals = {}
    names = []
    for i in inspect_ids:
        c = np.zeros(model.nu)
        c[i] = 1.0
        lo = linprog(c, A_eq=a_eq, b_eq=b_eq, bounds=(0.0, 1.0), method="highs")
        hi = linprog(-c, A_eq=a_eq, b_eq=b_eq, bounds=(0.0, 1.0), method="highs")
        if not lo.success or not hi.success:
            raise RuntimeError(f"Activation interval LP failed for actuator {i}: {lo.message}; {hi.message}")
        muscle_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, int(i)) or str(i)
        names.append(muscle_name)
        intervals[muscle_name] = {
            "planted_activation": float(planted[i]),
            "feasible_min": float(lo.fun),
            "feasible_max": float(-hi.fun),
            "width": float(-hi.fun - lo.fun),
        }
    return {
        "observed_torque_dofs": len(dofs),
        "actuator_count": int(model.nu),
        "active_map_rank": rank,
        "nullity_lower_bound": int(model.nu - rank),
        "torque_target_generated_from_known_activation_vector": True,
        "planted_nonzero_activations": int(len(planted_ids)),
        "intervals_for_random_actuators": intervals,
        "median_interval_width": float(np.median([v["width"] for v in intervals.values()])),
        "fraction_intervals_covering_full_unit_range": float(
            np.mean([v["feasible_min"] < 1e-6 and v["feasible_max"] > 1.0 - 1e-6 for v in intervals.values()])
        ),
    }


def main() -> None:
    rng = np.random.default_rng(7)
    model, data = myo_sim.load("myofullbody")
    states = [
        ("rest", {}, {}),
        (
            "flexed_static",
            {"hip_flexion_r": 0.15, "knee_angle_r": 0.45, "ankle_angle_r": -0.08,
             "elv_angle_r": 0.2, "elbow_flexion_r": 0.35},
            {},
        ),
        (
            "flexed_moving",
            {"hip_flexion_r": 0.15, "knee_angle_r": 0.45, "ankle_angle_r": -0.08,
             "elv_angle_r": 0.2, "elbow_flexion_r": 0.35},
            {"hip_flexion_r": 0.25, "knee_angle_r": -0.65, "ankle_angle_r": 0.3,
             "elv_angle_r": 0.35, "elbow_flexion_r": -0.3},
        ),
    ]

    results = []
    interval_inputs = None
    for name, pose, velocity in states:
        result, moment, force_zero, capacity = sample_state(
            model, data, name, pose, velocity, rng
        )
        results.append(result)
        if name == "flexed_moving":
            interval_inputs = moment, force_zero, capacity
    assert interval_inputs is not None

    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "MyoFullBody via myo_sim.load('myofullbody')",
        "human_validation": False,
        "states": results,
        "activation_identifiability": activation_intervals(model, *interval_inputs),
    }
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(OUTPUT_PATH),
        "state_summary": [
            {k: s[k] for k in ("state", "legacy_fmax_optimizer_model_residual",
                               "legacy_fmax_optimizer_realized_mujoco_residual",
                               "hill_force_aware_optimizer_realized_residual",
                               "hill_optimizer_activation_rmse_vs_planted",
                               "force_to_generalized_torque_relative_error",
                               "force_interpolation_relative_error", "capacity_over_isometric_fmax")}
            for s in results
        ],
        "identifiability": payload["activation_identifiability"],
    }, indent=2))


if __name__ == "__main__":
    main()
