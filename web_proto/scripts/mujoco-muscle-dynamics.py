#!/usr/bin/env python3
"""Evaluate MuJoCo's Hill force law without exporting unidentifiable muscle estimates.

Pipeline per frame:
  1. Map Sports2D joint angles (from tests/fixtures/sequence.json or a custom JSON) to MuJoCo qpos.
  2. Finite-difference qvel and qacc.
  3. Run mj_inverse() for diagnostic inverse-dynamics joint torques (qfrc_inverse).
  4. Compare the legacy activation*Fmax fit with the model's actual length/velocity/passive force.
  5. Export solver diagnostics only; pose-only input does not identify individual muscle activity.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import numpy as np
from scipy.optimize import lsq_linear
from scipy.signal import butter, sosfiltfilt
import mujoco
import myo_sim

ROOT = pathlib.Path(__file__).resolve().parent.parent
SEQ_PATH = ROOT / "tests/fixtures/sequence.json"
OUT_PATH = ROOT / "browser/models/myosuite/muscle_diagnostics.json"

# Map Sports2D angle name -> (MuJoCo joint name, scale_rad_per_deg, offset_deg)
ANGLE_TO_JNT = {
    "right hip": ("hip_flexion_r", np.pi / 180.0, 0.0),
    "left hip": ("hip_flexion_l", np.pi / 180.0, 0.0),
    "right knee": ("knee_angle_r", np.pi / 180.0, 0.0),
    "left knee": ("knee_angle_l", np.pi / 180.0, 0.0),
    "right ankle": ("ankle_angle_r", np.pi / 180.0, 0.0),
    "left ankle": ("ankle_angle_l", np.pi / 180.0, 0.0),
    "right shoulder": ("elv_angle_r", np.pi / 180.0, 0.0),
    "left shoulder": ("elv_angle_l", np.pi / 180.0, 0.0),
    "right elbow": ("elbow_flexion_r", np.pi / 180.0, 0.0),
    "left elbow": ("elbow_flexion_l", np.pi / 180.0, 0.0),
}

# Sports2D ankle angles are already 0 deg at neutral dorsiflexion (standing fixture: ~0 deg), so no offset.
# Smoothing: 4th-order Butterworth low-pass, sosfiltfilt (zero phase) needs n_frames > its padlen of 15.
SOS_MIN_FRAMES = 15


def extract_persons(step: dict) -> list[dict]:
    """Read persons from a sequence step.

    Real PoseEngine output (sequence.json): step['result'] = {'contract': 1, 'persons': [...]}.
    Also accepts a top-level step['persons'], and the older form where 'contract' is a dict holding 'persons'.
    """
    result = step.get("result") or {}
    persons = result.get("persons") or step.get("persons")
    if persons:
        return persons
    contract = result.get("contract") or step.get("contract")
    if isinstance(contract, dict):
        return contract.get("persons", [])
    return []  # contract is the integer version (1) and carries no persons


def solve_sequence(seq: dict) -> dict:
    fps = float(seq.get("fps", 30.0))
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    dt = 1.0 / fps

    m, d = myo_sim.load("myofullbody")
    jnt_qadr = {}
    jnt_dadr = {}
    for s2d_name, (jname, _, _) in ANGLE_TO_JNT.items():
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            jnt_qadr[s2d_name] = int(m.jnt_qposadr[jid])
            jnt_dadr[s2d_name] = int(m.jnt_dofadr[jid])
    if not jnt_dadr:
        raise ValueError("No configured MyoFullBody joints were found")

    f_max = m.actuator_gainprm[:, 2].copy()
    if not np.all(np.isfinite(f_max)) or np.any(f_max <= 0):
        raise ValueError("MyoFullBody actuators must have finite positive muscle Fmax")
    if d.act is None or d.act.size < m.nu:
        raise ValueError("MyoFullBody must expose one activation state per muscle actuator")

    n_frames = len(seq["steps"])
    qpos_seq = np.tile(m.qpos0, (n_frames, 1))
    applied_frames = 0
    held_frames = 0
    for f_idx, step in enumerate(seq["steps"]):
        # Start from the previous frame so a frame without a detection holds the last valid pose.
        # Resetting to the neutral pose here would create large velocity/acceleration spikes.
        if f_idx > 0:
            qpos_seq[f_idx] = qpos_seq[f_idx - 1]
        persons = extract_persons(step)
        angles = persons[0].get("angles", {}) if persons else {}
        any_applied = False
        for s2d_name, (_, scale, offset) in ANGLE_TO_JNT.items():
            if s2d_name not in jnt_qadr:
                continue
            val = angles.get(s2d_name)
            if isinstance(val, (int, float)) and np.isfinite(val):
                qpos_seq[f_idx, jnt_qadr[s2d_name]] = (val + offset) * scale
                any_applied = True
        if any_applied:
            applied_frames += 1
        else:
            held_frames += 1

    if applied_frames == 0:
        raise ValueError("No pose angles found in sequence steps (checked step.result.contract and step.contract).")

    # Velocities and accelerations in tangent space (skip root freejoint 0..6, keep articulated joints).
    # Unwrap and low-pass filtering limit derivative noise in the inverse-torque diagnostic.
    # np.gradient needs >= 2 samples; with fewer, qvel_seq and qacc_seq stay zero.
    tracked_dofs = sorted(set(jnt_dadr.values()))
    qvel_seq = np.zeros((n_frames, m.nv))
    qacc_seq = np.zeros((n_frames, m.nv))
    if n_frames >= 2:
        sos = butter(4, min(6.0, 0.45 * fps), btype="low", fs=fps, output="sos") if n_frames > SOS_MIN_FRAMES else None
        for s2d_name, qadr in jnt_qadr.items():
            dadr = jnt_dadr[s2d_name]
            q = np.unwrap(qpos_seq[:, qadr])
            if sos is not None:
                q = sosfiltfilt(sos, q)
            qvel_seq[:, dadr] = np.gradient(q, dt)
            qacc_seq[:, dadr] = np.gradient(qvel_seq[:, dadr], dt)

    reg = 1e-2
    reg_mat = np.sqrt(reg) * np.eye(m.nu)
    reg_rhs = np.zeros(m.nu)

    frames_out = []
    hill_residuals = []
    for f_idx in range(n_frames):
        qacc_target = qacc_seq[f_idx]
        d.qpos[:] = qpos_seq[f_idx]
        d.qvel[:] = qvel_seq[f_idx]
        d.qacc[:] = qacc_target
        if d.act is not None:
            d.act.fill(0)
        if d.ctrl is not None:
            d.ctrl.fill(0)
        mujoco.mj_forward(m, d)
        # mj_forward writes simulated qacc. Restore the measured trajectory before inverse dynamics.
        d.qacc[:] = qacc_target
        mujoco.mj_inverse(m, d)
        tau = d.qfrc_inverse[tracked_dofs].copy()

        # Actuator moment matrix: (nu, nv) -> select tracked DOFs -> (ndof, nu)
        moment = np.zeros((m.nu, m.nv))
        mujoco.mju_sparse2dense(
            moment,
            d.actuator_moment,
            d.moment_rownnz,
            d.moment_rowadr,
            d.moment_colind,
        )
        moment_tracked = moment[:, tracked_dofs].T

        # Legacy comparison: Fmax * activation, without length/velocity scaling or passive tension.
        A_legacy = moment_tracked * f_max[None, :]
        legacy = lsq_linear(
            np.vstack([A_legacy, reg_mat]),
            np.concatenate([tau, reg_rhs]),
            bounds=(0.0, 1.0),
            lsmr_tol="auto",
        ).x
        legacy_model_residual = float(
            np.linalg.norm(A_legacy @ legacy - tau) / max(1.0, np.linalg.norm(tau))
        )

        # Sample MuJoCo's actual Hill actuator at activation 0 and 1 for this pose/velocity.
        # The zero-activation force contains passive tension; the difference is active capacity.
        if d.act is not None:
            d.act.fill(0)
        mujoco.mj_forward(m, d)
        force_passive_signed = d.actuator_force.copy()
        if d.act is not None:
            d.act.fill(1)
        mujoco.mj_forward(m, d)
        force_full_signed = d.actuator_force.copy()
        force_capacity_signed = force_full_signed - force_passive_signed
        tau_passive = moment_tracked @ force_passive_signed
        A_hill = moment_tracked * force_capacity_signed[None, :]
        tau_active_target = tau - tau_passive

        hill = lsq_linear(
            np.vstack([A_hill, reg_mat]),
            np.concatenate([tau_active_target, reg_rhs]),
            bounds=(0.0, 1.0),
            lsmr_tol="auto",
        ).x

        # Score legacy and force-aware candidates by their actual MuJoCo generalized torques.
        if d.act is not None:
            d.act[:] = legacy
        if d.ctrl is not None:
            d.ctrl.fill(0)
        mujoco.mj_forward(m, d)
        legacy_realized_tau = d.qfrc_actuator[tracked_dofs].copy()
        legacy_actual_residual = float(
            np.linalg.norm(legacy_realized_tau - tau) / max(1.0, np.linalg.norm(tau))
        )

        if d.act is not None:
            d.act[:] = hill
        if d.ctrl is not None:
            d.ctrl.fill(0)
        mujoco.mj_forward(m, d)
        force_actual_signed = d.actuator_force.copy()
        realized_tau = d.qfrc_actuator[tracked_dofs].copy()
        hill_actual_residual = float(
            np.linalg.norm(realized_tau - tau) / max(1.0, np.linalg.norm(tau))
        )
        force_map_residual = float(
            np.linalg.norm(moment_tracked @ force_actual_signed - realized_tau)
            / max(1.0, np.linalg.norm(realized_tau))
        )
        affine_force_residual = float(
            np.linalg.norm(force_actual_signed - (force_passive_signed + force_capacity_signed * hill))
            / max(1.0, np.linalg.norm(force_actual_signed))
        )

        rank = int(np.linalg.matrix_rank(A_hill))
        hill_residuals.append(hill_actual_residual)

        frames_out.append({
            "time": round(f_idx * dt, 4),
            # Pose-only inverse dynamics cannot identify individual recruitment or internal load.
            "estimates": None,
            "diagnostics": {
                "relative_torque_residual": round(hill_actual_residual, 6),
                "legacy_fmax_model": round(legacy_model_residual, 6),
                "legacy_fmax_realized_in_mujoco": round(legacy_actual_residual, 6),
                "mujoco_hill_force_aware": round(hill_actual_residual, 6),
                "mujoco_force_map_check": round(force_map_residual, 8),
                "hill_affine_response_check": round(affine_force_residual, 8),
                "active_map_rank": rank,
                "actuator_count": int(m.nu),
                "nullity_lower_bound": int(m.nu - rank),
            },
        })

    max_rank = max((frame["diagnostics"]["active_map_rank"] for frame in frames_out), default=0)
    fit_residuals_usable = all(x <= 0.1 for x in hill_residuals)
    return {
        "model": "myofullbody (MuJoCo Hill-type force-aware static optimization)",
        "method": "MuJoCo actuator_force at activation 0/1; active length-velocity and passive length terms",
        "fps": fps,
        "tracked_dofs": len(tracked_dofs),
        "actuator_count": int(m.nu),
        "estimability": {
            "status": "unavailable",
            "reasons": [
                f"{m.nu} muscle actuators are constrained by at most {max_rank} independent observed torque directions; individual activations are underdetermined.",
                f"Only {len(tracked_dofs)} of {m.nv} model DoFs are supplied by the pose contract.",
                "External forces, including ground reaction forces, are not supplied.",
                "Per-frame inverse-dynamics residuals are diagnostic only; they do not correct for unobserved DoFs or missing external forces.",
            ],
            "activation_estimates_available": False,
            "force_estimates_available": False,
            "external_forces_supplied": False,
            "relative_torque_residual_threshold": 0.1,
            "all_frames_below_torque_threshold": fit_residuals_usable,
        },
        "applied_frames": applied_frames,
        "held_frames": held_frames,
        "mean_relative_torque_residual": round(float(np.mean(hill_residuals)), 6),
        "frames": frames_out,
    }


def run_self_test() -> None:
    """Verify the force identities and preserve unavailable estimates for pose-only input."""
    def person(deg: float) -> dict:
        return {"angles": {"right shoulder": deg, "right elbow": deg * 1.2, "right knee": deg * 0.8}}

    steps = []
    for i in range(8):
        steps.append({"result": {"contract": 1, "frame_shape": [480, 640], "processing_ms": 1.0,
                                 "persons": [person(8.0 * np.sin(i * np.pi / 7.0))]}})

    # extract_persons: real format, top-level persons, legacy dict contract, and integer contract without persons
    assert len(extract_persons(steps[0])) == 1, "real format step['result']['persons'] not read"
    assert len(extract_persons({"persons": [person(0.0)]})) == 1, "top-level step['persons'] not read"
    assert len(extract_persons({"result": {"contract": {"persons": [person(0.0)]}}})) == 1, "legacy dict contract not read"
    assert extract_persons({"result": {"contract": 1}}) == [], "integer contract without persons should yield []"
    payload = solve_sequence({"fps": 30.0, "steps": steps})
    assert payload["applied_frames"] == 8, f"expected 8 applied frames, got {payload['applied_frames']}"
    assert payload["held_frames"] == 0
    assert len(payload["frames"]) == 8
    assert payload["estimability"]["status"] == "unavailable"
    assert payload["estimability"]["activation_estimates_available"] is False
    assert payload["estimability"]["force_estimates_available"] is False
    for f in payload["frames"]:
        assert f["estimates"] is None, "underdetermined pose-only input must not export point estimates"
        d = f["diagnostics"]
        assert d["nullity_lower_bound"] >= payload["actuator_count"] - payload["tracked_dofs"]
        assert d["mujoco_force_map_check"] < 1e-8
        assert d["hill_affine_response_check"] < 1e-8

    # A dropped detection in the middle must be held, not reset to neutral.
    gap_steps = [steps[0], {"result": {"persons": []}}, steps[2]]
    gap = solve_sequence({"fps": 30.0, "steps": gap_steps})
    assert gap["held_frames"] == 1, f"expected 1 held frame, got {gap['held_frames']}"

    # a single frame must not reach np.gradient (it raises ValueError with fewer than 2 samples)
    single = solve_sequence({"fps": 30.0, "steps": steps[:1]})
    assert len(single["frames"]) == 1 and single["applied_frames"] == 1

    # longer ramp (> SOS_MIN_FRAMES) exercises the unwrap + sosfiltfilt path
    long_steps = [{"result": {"contract": 1, "persons": [person(i * 3.0)]}} for i in range(SOS_MIN_FRAMES + 5)]
    long_payload = solve_sequence({"fps": 30.0, "steps": long_steps})
    assert len(long_payload["frames"]) == len(long_steps)
    for f in long_payload["frames"]:
        assert f["estimates"] is None
        assert np.isfinite(f["diagnostics"]["mujoco_force_map_check"])
    print(f"PASS MuJoCo force/unknown-state self-test ({len(payload['frames'])} frames; "
          f"at least {payload['actuator_count'] - payload['tracked_dofs']} unconstrained activations; "
          f"single-frame, filtered, and held-frame cases ok)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true", help="Run known-response synthetic test")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
        return

    if not SEQ_PATH.exists():
        raise SystemExit(
            f"Input not found: {SEQ_PATH}. Provide a Sports2D sequence JSON there "
            "(tests/fixtures is not tracked in git), or run with --self-test."
        )
    seq = json.loads(SEQ_PATH.read_text(encoding="utf-8"))
    payload = solve_sequence(seq)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"Solved {len(payload['frames'])} frames ({payload['applied_frames']} with poses, "
        f"{payload['held_frames']} held, "
        f"{payload['tracked_dofs']} tracked DOFs) -> {OUT_PATH} "
        f"| mean rel torque residual: {payload['mean_relative_torque_residual']:.4f} "
        f"| muscle estimates available: {payload['estimability']['activation_estimates_available']}"
    )


if __name__ == "__main__":
    main()
