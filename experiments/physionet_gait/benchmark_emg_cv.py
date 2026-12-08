#!/usr/bin/env python3
"""Subject-held-out lower-limb IMU/GRF to measured EMG experiment on PhysioNet speed-1 trials."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.upper_limb_emg.benchmark_kinematics_to_emg import corr, fit_nmf, ridge_predict

EMG_NAMES = [
    "R tibialis anterior", "L tibialis anterior", "R vastus lateralis", "L vastus lateralis",
    "R rectus femoris", "L rectus femoris", "R gastrocnemius medial", "L gastrocnemius medial",
    "R semitendinosus", "L semitendinosus", "R gastrocnemius lateral", "L gastrocnemius lateral",
]
JOINTS = [f"{side} {joint} {axis}" for side in ("Right", "Left")
          for joint, axis in (("Hip", "Flexion/Extension"),
                              ("Knee", "Flexion/Extension"),
                              ("Ankle", "Dorsiflexion/Plantarflexion"))]


def read_csv(path: Path) -> tuple[list[str], np.ndarray]:
    with path.open("r", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    return header, np.atleast_2d(data)


def interpolate_columns(times: np.ndarray, values: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.stack([np.interp(target, times, values[:, j]) for j in range(values.shape[1])], axis=1)


def load_subjects(root: Path) -> tuple[list[dict], dict]:
    emg_root, fp_root, imu_root = root / "emg", root / "fp", root / "imu"
    subjects = []
    audit_rows = []
    for emg_path in sorted(emg_root.glob("EMG_S*_1.csv")):
        sid = emg_path.stem.split("_")[1]
        fp_path = fp_root / f"FP_{sid}_1.csv"
        imu_path = imu_root / f"IMU_{sid}_1" / "Joint_Angles_ZXY.csv"
        if not fp_path.exists() or not imu_path.exists():
            continue
        eh, e = read_csv(emg_path)
        fh, fp = read_csv(fp_path)
        ih, imu = read_csv(imu_path)
        if len(eh) != 13 or len(fh) != 22 or len(ih) != 67:
            continue
        e_time = e[:, 0]
        # The dataset descriptor specifies 60 Hz IMU and 1000 Hz force; IMU files carry frame index,
        # while the exported force Timestamp columns are all zero and contain no usable sample clock.
        imu_time = imu[:, 0] / 60.0
        fp_time = np.arange(len(fp), dtype=np.float64) / 1000.0
        duration = min(e_time[-1], imu_time[-1], fp_time[-1])
        keep = (e_time >= max(e_time[0], imu_time[0], fp_time[0])) & (e_time <= duration)
        t = e_time[keep]
        if len(t) < 200:
            continue
        q_idx = [ih.index(name) for name in JOINTS]
        q = np.deg2rad(imu[:, q_idx])
        qd = np.zeros_like(q)
        qd[1:] = np.angle(np.exp(1j * np.diff(q, axis=0))) * 60.0
        q_pose = np.concatenate([np.sin(q), np.cos(q)], axis=1)
        pose = interpolate_columns(imu_time, q_pose, t)
        vel = interpolate_columns(imu_time, qd, t)
        x_kin = np.concatenate([pose, vel], axis=1)
        lag1 = np.concatenate([pose[:1], pose[:-1]])
        lag2 = np.concatenate([pose[:1], pose[:1], pose[:-2]])
        x_temporal = np.concatenate([x_kin, lag1, lag2], axis=1)
        force_idx = [fh.index(f"{plate}:{axis}") for plate in ("1", "2") for axis in ("Fx", "Fy", "Fz")]
        grf = interpolate_columns(fp_time, fp[:, force_idx], t)
        x_force = np.concatenate([x_temporal, grf], axis=1)
        y = e[keep, 1:]
        finite = np.isfinite(x_force).all(axis=1) & np.isfinite(y).all(axis=1)
        x_kin, x_temporal, x_force, y, t = x_kin[finite], x_temporal[finite], x_force[finite], y[finite], t[finite]
        subjects.append({"id": sid, "x_kin": x_kin, "x_temporal": x_temporal,
                         "x_force": x_force, "y": y, "time": t})
        audit_rows.append({
            "subject": sid, "emg_samples": int(len(e)), "imu_frames": int(len(imu)), "force_samples": int(len(fp)),
            "emg_duration_s": float(e_time[-1]), "imu_duration_s": float(imu_time[-1]),
            "force_duration_s": float(fp_time[-1]), "paired_samples": int(len(t)),
            "paired_duration_s": float(t[-1] - t[0]),
            "force_timestamp_constant_zero": bool(np.all(fp[:, [0, 11]] == 0)),
        })
    if len(subjects) < 8:
        raise RuntimeError(f"Only {len(subjects)} complete speed-1 subjects found")
    report = {
        "source": "PhysioNet Multimodal Gait Dataset v1.0.0, speed 1.0 m/s",
        "n_subjects": len(subjects),
        "emg_target": "12-channel manufacturer-processed mean absolute value (MAV), volts; not raw EMG or force",
        "timebase": "EMG X[s] timestamps paired to IMU frame/60 Hz and force sample/1000 Hz, common zero-origin assumption; EMG/IMU trigger-synchronized by source protocol, treadmill force plate started manually and is near-synchronous; exported FP timestamp fields are constant zero",
        "force_alignment": "no per-sample force clock or trigger is present in CSV; GRF-input results are a sensitivity experiment, not an exact synchronized biomechanical estimate",
        "test_emg_used_for_alignment": False,
        "subjects": audit_rows,
    }
    return subjects, report


def channel_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    rows = []
    for j, name in enumerate(EMG_NAMES):
        error = p[:, j] - y[:, j]
        span = max(float(np.percentile(y[:, j], 95) - np.percentile(y[:, j], 5)), 1e-12)
        rows.append({"channel": name, "correlation": corr(y[:, j], p[:, j]),
                     "nrmse_test_p95_p05": float(np.sqrt(np.mean(error ** 2)) / span)})
    return {"mean_correlation": float(np.nanmean([r["correlation"] for r in rows])),
            "median_nrmse_test_p95_p05": float(np.median([r["nrmse_test_p95_p05"] for r in rows])),
            "per_channel": rows}


def benchmark(subjects: list[dict], audit: dict, output: Path, alpha: float = 50.0) -> None:
    ids = [s["id"] for s in subjects]
    methods = ("kinematic_ridge", "temporal_ridge", "synergy_ridge", "temporal_plus_grf_ridge")
    fold_rows = []
    pooled = {m: [[], []] for m in methods}
    for fold in range(4):
        test_ids = {sid for i, sid in enumerate(ids) if i % 4 == fold}
        train_subjects = [s for s in subjects if s["id"] not in test_ids]
        test_subjects = [s for s in subjects if s["id"] in test_ids]
        base = np.median(np.concatenate([s["y"] for s in train_subjects]), axis=0)
        active = np.concatenate([np.maximum(s["y"] - base, 0.0) for s in train_subjects])
        scale = np.maximum(np.percentile(active, 95, axis=0), 1e-12)
        x_train = {"kinematic_ridge": np.concatenate([s["x_kin"] for s in train_subjects]),
                   "temporal_ridge": np.concatenate([s["x_temporal"] for s in train_subjects]),
                   "temporal_plus_grf_ridge": np.concatenate([s["x_force"] for s in train_subjects])}
        x_test = {m: np.concatenate([s["x_kin" if m == "kinematic_ridge" else "x_temporal" if m == "temporal_ridge" else "x_force"] for s in test_subjects]) for m in x_train}
        y_train = np.clip(np.maximum(np.concatenate([s["y"] for s in train_subjects]) - base, 0.0) / scale, 0.0, 2.0)
        y_test = np.clip(np.maximum(np.concatenate([s["y"] for s in test_subjects]) - base, 0.0) / scale, 0.0, 2.0)
        predictions = {}
        for method in ("kinematic_ridge", "temporal_ridge", "temporal_plus_grf_ridge"):
            predictions[method] = np.clip(ridge_predict(x_train[method], y_train, x_test[method], alpha), 0.0, 2.0)
        h, w = fit_nmf(y_train, components=4, seed=19 + fold)
        predictions["synergy_ridge"] = np.clip(ridge_predict(x_train["temporal_ridge"], h, x_test["temporal_ridge"], alpha) @ w, 0.0, 2.0)
        row = {"fold": fold, "held_out_subjects": sorted(test_ids), "train_subjects": len(train_subjects), "test_samples": int(len(y_test)), "methods": {}}
        for method, pred in predictions.items():
            row["methods"][method] = channel_metrics(y_test, pred)
            pooled[method][0].append(y_test)
            pooled[method][1].append(pred)
        fold_rows.append(row)
        print(json.dumps({"fold": fold, "test_subjects": sorted(test_ids), "scores": {
            m: {k: round(v, 4) for k, v in row["methods"][m].items() if k in ("mean_correlation", "median_nrmse_test_p95_p05")}
            for m in methods}}), flush=True)
    overall = {m: channel_metrics(np.concatenate(pooled[m][0]), np.concatenate(pooled[m][1])) for m in methods}
    audit.update({
        "sampling_hz": {"emg_mav": 16.05, "imu": 60, "force_plate": 1000},
        "split": "four folds by participant, three test participants per fold; all baseline, scales, feature normalization, NMF and ridge fitting use training participants only",
        "test_data_used_for_training": False,
        "force_model_note": "GRF is included as an input only in the explicitly named sensitivity model; the primary deployable comparison uses IMU kinematics only",
        "folds": fold_rows,
        "overall": overall,
        "onset_offset_scored": False,
        "onset_offset_note": "this walking-speed subset has no independent muscle onset/offset annotations; thresholding the MAV output would not be an independent timing ground truth",
        "torque_residual_or_grf_error": "not computed: this experiment predicts EMG from IMU/GRF and does not estimate joint torque or ground reaction force",
    })
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("OVERALL", json.dumps({m: {k: round(v, 4) for k, v in s.items() if k in ("mean_correlation", "median_nrmse_test_p95_p05")} for m, s in overall.items()}, indent=2))
    print("OUTPUT", output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("experiments/physionet_gait/physionet_emg_cv.json"))
    parser.add_argument("--alpha", type=float, default=50.0)
    args = parser.parse_args()
    subjects, report = load_subjects(args.data_root)
    benchmark(subjects, report, args.output, args.alpha)


if __name__ == "__main__":
    main()
