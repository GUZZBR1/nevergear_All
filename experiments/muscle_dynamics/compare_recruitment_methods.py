#!/usr/bin/env python3
"""Controlled synthetic comparison of static, temporal, dynamic, and synergy fits.

This is a one-joint MuJoCo mechanics experiment with four Hill-type muscles. It is
deliberately kept separate from human EMG validation: the planted MuJoCo activation
state is the target, and no estimate is presented as a human measurement.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares, lsq_linear
from scipy.sparse import csr_matrix, eye, lil_matrix, vstack


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "recruitment_methods_synthetic.json"
MUSCLES = ["flex1", "flex2", "ext1", "ext2"]
SAMPLE_DT = 0.04
SIM_DT = 0.002
SUBSTEPS = round(SAMPLE_DT / SIM_DT)
NFRAMES = 40
SPLIT_SEED = 20261208

XML = r"""<mujoco model="synthetic_elbow_muscles">
<compiler angle="radian" autolimits="true"><lengthrange mode="muscle"/></compiler>
<option timestep="0.002" gravity="0 0 0" integrator="Euler"/>
<default><muscle ctrllimited="true" ctrlrange="0 1" timeconst="0.015 0.05"
                  range="0.75 1.05" force="80"/></default>
<worldbody>
 <site name="fo1" pos="0 0.30 0"/><site name="fo2" pos="0.05 0.40 0"/>
 <site name="eo1" pos="0 -0.30 0"/><site name="eo2" pos="0.05 -0.40 0"/>
 <body name="forearm">
  <joint name="elbow" type="hinge" axis="0 0 1" range="-1.2 1.2" damping="0.2"/>
  <geom type="capsule" fromto="0 0 0 0.4 0 0" size="0.035" mass="0.5"/>
  <site name="fi1" pos="0.25 0.05 0"/><site name="fi2" pos="0.35 0.08 0"/>
  <site name="ei1" pos="0.25 -0.05 0"/><site name="ei2" pos="0.35 -0.08 0"/>
 </body>
</worldbody>
<tendon>
 <spatial name="t_f1"><site site="fo1"/><site site="fi1"/></spatial>
 <spatial name="t_f2"><site site="fo2"/><site site="fi2"/></spatial>
 <spatial name="t_e1"><site site="eo1"/><site site="ei1"/></spatial>
 <spatial name="t_e2"><site site="eo2"/><site site="ei2"/></spatial>
</tendon>
<actuator>
 <muscle name="flex1" tendon="t_f1"/><muscle name="flex2" tendon="t_f2"/>
 <muscle name="ext1" tendon="t_e1"/><muscle name="ext2" tendon="t_e2"/>
</actuator>
</mujoco>"""


def dense_moment(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    value = np.zeros((model.nu, model.nv))
    mujoco.mju_sparse2dense(value, data.actuator_moment, data.moment_rownnz,
                            data.moment_rowadr, data.moment_colind)
    return value


def generate(seed: int) -> dict[str, np.ndarray | float]:
    rng = np.random.default_rng(seed)
    # Fix one reproducible random waveform per muscle for the full episode.
    phase = rng.uniform(-np.pi, np.pi, size=4)
    freq = np.array([0.42, 0.63, 0.51, 0.72])
    bias = rng.uniform(0.16, 0.24, size=4)
    amp = rng.uniform(0.12, 0.28, size=4)

    def command(t: float) -> np.ndarray:
        return np.clip(bias + amp * np.sin(2 * np.pi * freq * t + phase), 0.05, 0.7)

    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in MUSCLES]
    if ids != list(range(len(MUSCLES))) or model.na != model.nu:
        raise RuntimeError("Unexpected synthetic model actuator layout")

    records = {key: [] for key in ("time", "q", "qd", "activation", "control", "torque",
                                   "moment", "passive_force", "capacity", "force_zero",
                                   "force_one", "force_actual", "moment_error", "affine_error")}
    replay_act = np.zeros(model.na)
    replay_errors = []
    for frame in range(NFRAMES):
        u = command(frame * SAMPLE_DT)
        for _ in range(SUBSTEPS):
            data.ctrl[:] = u
            mujoco.mj_step(model, data)
            for j in range(model.nu):
                derivative = mujoco.mju_muscleDynamics(float(u[j]), float(replay_act[j]),
                                                       model.actuator_dynprm[j, :3])
                replay_act[j] = np.clip(replay_act[j] + SIM_DT * derivative, 0.0, 1.0)

        mujoco.mj_forward(model, data)
        activation = data.act.copy()
        moment = dense_moment(model, data)
        q, qd = data.qpos.copy(), data.qvel.copy()
        data.act.fill(0.0)
        mujoco.mj_forward(model, data)
        force_zero = data.actuator_force.copy()
        data.act.fill(1.0)
        mujoco.mj_forward(model, data)
        force_one = data.actuator_force.copy()
        capacity = force_one - force_zero
        data.act[:] = activation
        mujoco.mj_forward(model, data)
        force_actual = data.actuator_force.copy()
        torque = data.qfrc_actuator.copy()

        records["time"].append(data.time)
        records["q"].append(q)
        records["qd"].append(qd)
        records["activation"].append(activation)
        records["control"].append(u)
        records["torque"].append(torque)
        records["moment"].append(moment)
        records["passive_force"].append(moment.T @ force_zero)
        records["capacity"].append(capacity)
        records["force_zero"].append(force_zero)
        records["force_one"].append(force_one)
        records["force_actual"].append(force_actual)
        records["moment_error"].append(np.linalg.norm(moment.T @ force_actual - torque))
        records["affine_error"].append(np.linalg.norm(force_actual - force_zero - capacity * activation))
        replay_errors.append(np.linalg.norm(replay_act - activation))

    out = {key: np.asarray(value) for key, value in records.items()}
    out["replay_activation_rmse"] = float(np.sqrt(np.mean(np.square(replay_errors))))
    out["fmax"] = model.actuator_gainprm[:, 2].copy()
    return out


def fit_static(B: np.ndarray, passive_torque: np.ndarray, torque: np.ndarray,
               regularization: float = 1e-3) -> np.ndarray:
    n, k = B.shape
    estimate = np.zeros((n, k))
    scale = max(float(np.std(torque)), 0.1)
    for t in range(n):
        a = np.vstack([B[t:t + 1] / scale, np.sqrt(regularization) * np.eye(k)])
        b = np.r_[(torque[t] - passive_torque[t]) / scale, np.zeros(k)]
        estimate[t] = lsq_linear(a, b, bounds=(0.0, 1.0), tol=1e-10).x
    return estimate


def fit_temporal(B: np.ndarray, passive_torque: np.ndarray, torque: np.ndarray,
                 smooth_weight: float = 0.1, effort_weight: float = 1e-3) -> np.ndarray:
    n, k = B.shape
    scale = max(float(np.std(torque)), 0.1)
    data = lil_matrix((n, n * k))
    for t in range(n):
        data[t, t * k:(t + 1) * k] = B[t] / scale
    difference = lil_matrix(((n - 1) * k, n * k))
    for t in range(1, n):
        rows = slice((t - 1) * k, t * k)
        difference[rows, (t - 1) * k:t * k] = -np.eye(k)
        difference[rows, t * k:(t + 1) * k] = np.eye(k)
    design = vstack([
        data.tocsr(),
        np.sqrt(smooth_weight) * difference.tocsr(),
        np.sqrt(effort_weight) * eye(n * k, format="csr"),
    ], format="csr")
    target = np.r_[(torque - passive_torque) / scale, np.zeros((n - 1) * k), np.zeros(n * k)]
    result = lsq_linear(design, target, bounds=(0.0, 1.0), lsmr_tol="auto", max_iter=200)
    return result.x.reshape(n, k)


def fit_synergy(B: np.ndarray, passive_torque: np.ndarray, torque: np.ndarray,
                basis: np.ndarray) -> np.ndarray:
    n, k = B.shape
    r = basis.shape[0]
    estimate = np.zeros((n, k))
    scale = max(float(np.std(torque)), 0.1)
    for t in range(n):
        reduced = (B[t] @ basis.T).reshape(1, r)
        coeff = lsq_linear(reduced / scale, [(torque[t] - passive_torque[t]) / scale],
                           bounds=(0.0, 1.0), tol=1e-10).x
        estimate[t] = np.clip(coeff @ basis, 0.0, 1.0)
    return estimate


def nmf_basis(values: np.ndarray, rank: int = 2, seed: int = SPLIT_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.maximum(np.asarray(values, dtype=float), 1e-8)
    w = rng.uniform(0.2, 0.8, (len(x), rank))
    h = rng.uniform(0.2, 0.8, (rank, x.shape[1]))
    for _ in range(600):
        h *= (w.T @ x) / (w.T @ w @ h + 1e-9)
        w *= (x @ h.T) / (w @ (h @ h.T) + 1e-9)
    row_max = np.maximum(h.max(axis=1, keepdims=True), 1e-9)
    return h / row_max


def fit_dynamic(model: mujoco.MjModel, B: np.ndarray, passive_torque: np.ndarray,
                torque: np.ndarray, initial_activation: np.ndarray | None = None
                ) -> tuple[np.ndarray, np.ndarray, dict]:
    n, k = B.shape
    scale = max(float(np.std(torque)), 0.1)
    dyn = model.actuator_dynprm[:, :3].copy()

    def rollout(control: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        control = control.reshape(n, k)
        activation = np.zeros(k)
        sensitivity = np.zeros((k, n * k))
        activations = np.empty((n, k))
        sensitivities = np.empty((n, k, n * k))
        # MuJoCo's muscle activation law is nonlinear in activation and has a
        # branch at control == activation. Differentiate the actual MuJoCo
        # function locally instead of assuming a constant 1/tau gain.
        derivative_step = 1e-6
        for t in range(n):
            for _ in range(SUBSTEPS):
                for j in range(k):
                    u = float(control[t, j])
                    a = float(activation[j])
                    derivative = mujoco.mju_muscleDynamics(u, a, dyn[j])
                    next_activation = a + SIM_DT * derivative
                    if 0.0 < next_activation < 1.0:
                        du = (mujoco.mju_muscleDynamics(u + derivative_step, a, dyn[j]) -
                              mujoco.mju_muscleDynamics(u - derivative_step, a, dyn[j])) / (2.0 * derivative_step)
                        da = (mujoco.mju_muscleDynamics(u, a + derivative_step, dyn[j]) -
                              mujoco.mju_muscleDynamics(u, a - derivative_step, dyn[j])) / (2.0 * derivative_step)
                        sensitivity[j] *= 1.0 + SIM_DT * da
                        sensitivity[j, t * k + j] += SIM_DT * du
                        activation[j] = next_activation
                    else:
                        activation[j] = np.clip(next_activation, 0.0, 1.0)
                        sensitivity[j].fill(0.0)
            activations[t] = activation
            sensitivities[t] = sensitivity
        return activations, sensitivities

    def residual(control: np.ndarray) -> np.ndarray:
        u = control.reshape(n, k)
        activation, _ = rollout(control)
        physics = (passive_torque + np.einsum("ti,ti->t", B, activation) - torque) / scale
        effort = np.sqrt(1e-3) * u.ravel()
        smooth = np.sqrt(0.01) * np.diff(u, axis=0).ravel()
        return np.r_[physics, effort, smooth]

    def jacobian(control: np.ndarray) -> np.ndarray:
        u = control.reshape(n, k)
        activation, sensitivity = rollout(control)
        rows = n + n * k + (n - 1) * k
        jac = np.zeros((rows, n * k))
        for t in range(n):
            jac[t] = B[t] @ sensitivity[t] / scale
        offset = n
        jac[offset:offset + n * k] = np.sqrt(1e-3) * np.eye(n * k)
        offset += n * k
        for t in range(1, n):
            for j in range(k):
                row = offset + (t - 1) * k + j
                jac[row, (t - 1) * k + j] = -np.sqrt(0.01)
                jac[row, t * k + j] = np.sqrt(0.01)
        return jac

    def jacobian_check(control: np.ndarray) -> tuple[float, float]:
        # Probe a nonsymmetric point so the finite-difference check does not
        # sit on MuJoCo's control == activation switching surface.
        probe = np.random.default_rng(SPLIT_SEED).uniform(0.04, 0.68, len(control))
        analytic = jacobian(probe)
        ids = np.linspace(0, len(control) - 1, min(24, len(control)), dtype=int)
        errors = []
        for i in ids:
            plus, minus = probe.copy(), probe.copy()
            plus[i] += 1e-6
            minus[i] -= 1e-6
            numeric = (residual(plus) - residual(minus)) / 2e-6
            errors.append((float(np.linalg.norm(numeric - analytic[:, i]) /
                                 max(np.linalg.norm(numeric), 1e-8)),
                           float(np.linalg.norm(numeric))))
        worst = max(errors, key=lambda item: item[0], default=(0.0, 0.0))
        return worst

    start = time.perf_counter()
    initial = (np.full((n, k), 0.3) if initial_activation is None else
               np.clip(initial_activation, 0.0, 1.0)).ravel()
    gradient_error, gradient_column_norm = jacobian_check(initial)
    result = least_squares(residual, initial, jac=jacobian, bounds=(0.0, 1.0),
                           max_nfev=2000, x_scale="jac", verbose=0,
                           ftol=1e-7, xtol=1e-7, gtol=2e-5)
    elapsed = time.perf_counter() - start
    control = result.x.reshape(n, k)
    activation, _ = rollout(result.x)
    return activation, control, {
        "optimizer_success": bool(result.success),
        "optimizer_status": int(result.status),
        "optimizer_nfev": int(result.nfev),
        "optimizer_cost": float(result.cost),
        "optimizer_optimality": float(result.optimality),
        "initialization": "state-aware static estimate" if initial_activation is not None else "constant 0.3",
        "jacobian_check_max_relative_error": gradient_error,
        "jacobian_check_worst_numeric_column_norm": gradient_column_norm,
        "optimizer_wall_time_s": elapsed,
    }


def score(estimate: np.ndarray, data: dict, mask: np.ndarray) -> dict:
    truth = np.asarray(data["activation"])[mask]
    prediction = estimate[mask]
    torque = np.asarray(data["torque"])[mask, 0]
    moment = np.asarray(data["moment"])[mask, :, 0]
    capacity = np.asarray(data["capacity"])[mask]
    zero_torque = np.asarray(data["passive_force"])[mask, 0]
    b = moment * capacity
    predicted_torque = zero_torque + np.einsum("ti,ti->t", b, prediction)
    corr = []
    for j in range(truth.shape[1]):
        x, y = truth[:, j], prediction[:, j]
        corr.append(float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 1e-9 and np.std(y) > 1e-9 else 0.0)
    rmse = float(np.sqrt(np.mean((prediction - truth) ** 2)))
    return {
        "activation_rmse": rmse,
        "activation_nrmse_test_p95_p05": float(rmse / max(np.ptp(np.quantile(truth, [0.05, 0.95])), 1e-9)),
        "mean_activation_correlation": float(np.mean(corr)),
        "torque_nrmse_rms": float(np.sqrt(np.mean((predicted_torque - torque) ** 2)) / max(np.sqrt(np.mean(torque**2)), 0.1)),
    }


def main() -> None:
    train_sequences = [generate(SPLIT_SEED + seed) for seed in range(4)]
    test = generate(SPLIT_SEED + 100)
    train_activation = np.concatenate([np.asarray(d["activation"]) for d in train_sequences], axis=0)
    basis = nmf_basis(train_activation, rank=2)

    B = np.asarray(test["moment"])[:, :, 0] * np.asarray(test["capacity"])
    passive = np.asarray(test["passive_force"])[:, 0]
    torque = np.asarray(test["torque"])[:, 0]
    fmax = np.asarray(test["fmax"])
    moment = np.asarray(test["moment"])[:, :, 0]
    legacy = np.zeros_like(np.asarray(test["activation"]))
    for t in range(NFRAMES):
        legacy_map = -moment[t:t + 1] * fmax[None, :]
        legacy[t] = lsq_linear(legacy_map, [torque[t]], bounds=(0.0, 1.0), tol=1e-10).x

    static = fit_static(B, passive, torque)
    temporal = fit_temporal(B, passive, torque)
    synergy = fit_synergy(B, passive, torque, basis)
    dynamic, _, dynamic_meta = fit_dynamic(
        mujoco.MjModel.from_xml_string(XML), B, passive, torque, initial_activation=static
    )
    # Dynamic optimizer starts from zero activation; the separate held-out scoring interval
    # excludes the first quarter, reducing the effect of the chosen initial state.
    test_mask = np.arange(NFRAMES) >= NFRAMES // 4
    results = {
        "legacy_activation_times_fmax": score(legacy, test, test_mask),
        "static_state_aware_muJoCo_force": score(static, test, test_mask),
        "temporal_smooth_state_aware": score(temporal, test, test_mask),
        "dynamic_activation_dynamics": score(dynamic, test, test_mask),
        "learned_rank2_synergies": score(synergy, test, test_mask),
    }
    actual_force_torque_errors = np.asarray(test["moment_error"])
    affine_errors = np.asarray(test["affine_error"])
    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": "synthetic one-DOF elbow, 4 MuJoCo muscle actuators, Hill force-length-velocity + activation dynamics",
        "human_validation": False,
        "sample_hz": 1.0 / SAMPLE_DT,
        "frames": NFRAMES,
        "split": "four seeded synthetic episodes train NMF rank-2 synergy basis; fifth independent episode test; test activations used only for scoring",
        "test_frames_scored": int(test_mask.sum()),
        "simulated_force_torque_relative_error_p95": float(np.quantile(actual_force_torque_errors, 0.95)),
        "muJoCo_force_activation_affine_relative_error_p95": float(np.quantile(affine_errors, 0.95)),
        "exact_muJoCo_activation_dynamics_replay_rmse": float(test["replay_activation_rmse"]),
        "dynamics_optimizer": dynamic_meta,
        "learned_synergy_rank": int(basis.shape[0]),
        "methods": results,
        "limitations": [
            "synthetic one-joint model, not human data",
            "one observed torque for four muscle activations remains structurally non-identifiable",
            "the learned synergy result is not a clinically validated recruitment estimate",
        ],
    }
    OUTPUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"output: {OUTPUT}")


if __name__ == "__main__":
    main()
