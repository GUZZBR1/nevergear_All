#!/usr/bin/env python3
"""Estimate muscle activations, forces, and joint reaction loads using MyoSim (myofullbody) + MuJoCo.

Pipeline per frame:
  1. Map Sports2D joint angles (from tests/fixtures/sequence.json or a custom JSON) to MuJoCo qpos.
  2. Finite-difference qvel and qacc.
  3. Run mj_inverse() for inverse-dynamics joint torques (qfrc_inverse) and mj_rnePostConstraint()
     for internal joint reaction forces (cfrc_int, in Newtons).
  4. Solve bounded static optimization (0 <= a <= 1) over all 416 Hill-type muscle actuators:
       min || (J^T * f_max) a - tau ||^2 + reg * || a ||^2
  5. Export MuscleDynamicsPayload JSON for the Three.js heatmap viewer.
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
OUT_PATH = ROOT / "browser/models/myosuite/sample_heatmap.json"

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

LOAD_BODIES = ["femur_r", "tibia_r", "humerus_r", "ulna_r", "femur_l", "tibia_l", "humerus_l", "ulna_l", "torso"]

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
    dt = 1.0 / fps

    m, d = myo_sim.load("myofullbody")
    jnt_qadr = {}
    jnt_dadr = {}
    for s2d_name, (jname, _, _) in ANGLE_TO_JNT.items():
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            jnt_qadr[s2d_name] = int(m.jnt_qposadr[jid])
            jnt_dadr[s2d_name] = int(m.jnt_dofadr[jid])

    act_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]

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
    # Unwrap removes +-180 deg jumps; the low-pass keeps differentiation from amplifying noise into cfrc_int.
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
    residuals = []
    for f_idx in range(n_frames):
        d.qpos[:] = qpos_seq[f_idx]
        d.qvel[:] = qvel_seq[f_idx]
        mujoco.mj_forward(m, d)
        # Restore recorded acceleration after mj_forward (which overwrites qacc with simulated accel)
        d.qacc[:] = qacc_seq[f_idx]
        mujoco.mj_inverse(m, d)
        mujoco.mj_rnePostConstraint(m, d)

        # Actuator moment matrix: (nu, nv) -> select tracked DOFs -> (ndof, nu)
        moment = np.zeros((m.nu, m.nv))
        mujoco.mju_sparse2dense(
            moment,
            d.actuator_moment,
            d.moment_rownnz,
            d.moment_rowadr,
            d.moment_colind,
        )
        # Signed, length/velocity-dependent muscle gains and passive muscle bias:
        # MuJoCo muscle force is gain * act + bias (gain < 0 since muscles pull),
        # so J^T * (gain * act + bias) = tau_inverse => (J^T * gain) * act = tau_inverse - J^T * bias.
        gain = np.array([
            mujoco.mju_muscleGain(
                d.actuator_length[i],
                d.actuator_velocity[i],
                m.actuator_lengthrange[i],
                m.actuator_acc0[i],
                m.actuator_gainprm[i, :9],
            )
            for i in range(m.nu)
        ])
        bias = np.array([
            mujoco.mju_muscleBias(
                d.actuator_length[i],
                m.actuator_lengthrange[i],
                m.actuator_acc0[i],
                m.actuator_biasprm[i, :9],
            )
            for i in range(m.nu)
        ])
        moment_tracked = moment[:, tracked_dofs].T  # (ndof, nu)
        A = moment_tracked * gain[None, :]
        tau = d.qfrc_inverse[tracked_dofs] - moment_tracked @ bias

        # Regularized bounded least-squares: min ||A a - tau||^2 + reg ||a||^2, 0 <= a <= 1
        A_aug = np.vstack([A, reg_mat])
        b_aug = np.concatenate([tau, reg_rhs])
        res = lsq_linear(A_aug, b_aug, bounds=(0.0, 1.0), lsmr_tol="auto")
        act = res.x
        torque_err = float(np.linalg.norm(A @ act - tau) / max(1.0, np.linalg.norm(tau)))
        residuals.append(torque_err)

        # Keep muscles with activation >= 0.02 for compact JSON
        activations = {
            act_names[i]: round(float(act[i]), 4)
            for i in range(m.nu)
            if act[i] >= 0.02
        }
        joint_loads = {}
        for bname in LOAD_BODIES:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bname)
            if bid > 0:
                # cfrc_int[bid] = [torque_x, torque_y, torque_z, force_x, force_y, force_z]
                joint_loads[bname] = round(float(np.linalg.norm(d.cfrc_int[bid, 3:6])), 1)

        frames_out.append({
            "time": round(f_idx * dt, 4),
            "activations": activations,
            "joint_loads_N": joint_loads,
            "relative_torque_residual": round(torque_err, 5),
        })

    return {
        "model": "myofullbody (416 muscles, MuJoCo mj_inverse + static QP)",
        "fps": fps,
        "tracked_dofs": len(tracked_dofs),
        "applied_frames": applied_frames,
        "held_frames": held_frames,
        "mean_relative_torque_residual": round(float(np.mean(residuals)), 5),
        "frames": frames_out,
    }


def run_self_test() -> None:
    """Known-response test: synthetic elbow/shoulder/knee ramp in the real PoseEngine format
    (step['result'] = {'contract': 1, 'persons': [...]}), plus format and single-frame checks."""
    def person(deg: float) -> dict:
        return {"angles": {"right shoulder": deg, "right elbow": deg * 1.2, "right knee": deg * 0.8}}

    steps = []
    for i in range(6):
        steps.append({"result": {"contract": 1, "frame_shape": [480, 640], "processing_ms": 1.0,
                                 "persons": [person(i * 15.0)]}})

    # extract_persons: real format, top-level persons, legacy dict contract, and integer contract without persons
    assert len(extract_persons(steps[0])) == 1, "real format step['result']['persons'] not read"
    assert len(extract_persons({"persons": [person(0.0)]})) == 1, "top-level step['persons'] not read"
    assert len(extract_persons({"result": {"contract": {"persons": [person(0.0)]}}})) == 1, "legacy dict contract not read"
    assert extract_persons({"result": {"contract": 1}}) == [], "integer contract without persons should yield []"
    payload = solve_sequence({"fps": 30.0, "steps": steps})
    assert payload["applied_frames"] == 6, f"expected 6 applied frames, got {payload['applied_frames']}"
    assert payload["held_frames"] == 0
    assert len(payload["frames"]) == 6
    a0 = payload["frames"][0]["activations"]
    a5 = payload["frames"][5]["activations"]
    assert a0 != a5, "expected muscle activations to change across ramp frames"
    for f in payload["frames"]:
        for val in f["activations"].values():
            assert 0.0 <= val <= 1.0, f"activation out of [0, 1]: {val}"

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
        for val in f["activations"].values():
            assert np.isfinite(val) and 0.0 <= val <= 1.0, f"bad activation in filtered run: {val}"
    print(f"PASS mujoco-muscle-dynamics self-test (6 frames, frame0={len(a0)} active, frame5={len(a5)} active, "
          f"1-frame ok, {len(long_steps)}-frame filtered ok, 1 held frame ok)")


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
        f"| active muscles frame 0: {len(payload['frames'][0]['activations'])}"
    )


if __name__ == "__main__":
    main()
