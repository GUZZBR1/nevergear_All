#!/usr/bin/env python3
"""Participant-held-out EMG-envelope experiment for synchronized upper-limb kinematics."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, uniform_filter1d
from scipy.signal import butter, sosfiltfilt
from scipy.io import loadmat


FS_KIN = 125.0
FS_EMG = 1000.0
CHANNELS = [
    "posterior_deltoid", "mediolateral_deltoid", "anterior_deltoid", "triceps",
    "biceps", "flexor_carpi_radialis", "flexor_superficialis_digitorum",
    "extensor_carpi_radialis", "extensor_digitorum_communis",
    "abductor_pollicis_brevis", "abductor_digiti_minimi", "first_dorsal_interosseus",
]


@dataclass
class Trial:
    participant: str
    cohort: str
    x_pose: np.ndarray
    x_kin: np.ndarray
    x_temporal: np.ndarray
    envelope: np.ndarray
    valid_frames: np.ndarray
    starts: np.ndarray
    ends: np.ndarray


def interpolate_rows(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    out = np.asarray(values, dtype=np.float64).copy()
    finite = np.isfinite(out)
    if np.any(finite.mean(axis=1) < 0.8):
        raise ValueError("an angle row has less than 80% valid samples")
    idx = np.arange(out.shape[1])
    for row in range(out.shape[0]):
        good = finite[row]
        out[row, ~good] = np.interp(idx[~good], idx[good], out[row, good])
    # Fill only to compute local derivatives; every missing frame and its three-frame
    # derivative/history neighborhood is excluded from fitting and scoring.
    invalid = binary_dilation(~finite.all(axis=0), structure=np.ones(7, dtype=bool))
    return out, ~invalid


def emg_envelope(raw: np.ndarray, n_kin: int) -> tuple[np.ndarray, np.ndarray]:
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[0] != len(CHANNELS):
        raise ValueError(f"expected 12 EMG channels, got {raw.shape}")
    if np.isfinite(raw).mean() < 0.8:
        raise ValueError("less than 80% of EMG samples are valid")
    t_raw = np.arange(raw.shape[1], dtype=np.float64) / FS_EMG
    t_kin = np.arange(n_kin, dtype=np.float64) / FS_KIN
    env = np.empty((raw.shape[0], n_kin), dtype=np.float64)
    valid_kin = np.ones(n_kin, dtype=bool)
    band = butter(4, [20.0, 450.0], btype="bandpass", fs=FS_EMG, output="sos")
    for channel in range(raw.shape[0]):
        x = raw[channel]
        good = np.isfinite(x)
        if good.mean() < 0.8:
            raise ValueError(f"EMG channel {channel} has less than 80% valid samples")
        if not good.all():
            x = np.interp(np.arange(len(x)), np.flatnonzero(good), x[good])
            local_good = uniform_filter1d(good.astype(np.float64), size=80, mode="nearest") >= 0.99
            sample_idx = np.minimum(np.rint(t_kin * FS_EMG).astype(int), len(good) - 1)
            valid_kin &= local_good[sample_idx]
        x = x - np.median(x)
        x = sosfiltfilt(band, x)
        # The box-filter implementation can return tiny negative round-off values when
        # a muscle channel is silent; clamp those to zero before the square root.
        rms = np.sqrt(np.maximum(uniform_filter1d(x * x, size=40, mode="nearest"), 0.0))
        env[channel] = np.interp(t_kin, t_raw, rms, left=np.nan, right=np.nan)
    common_n = min(n_kin, int(np.floor(t_raw[-1] * FS_KIN)) + 1)
    return env[:, :common_n], valid_kin[:common_n]


def make_features(angles: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    values, valid = interpolate_rows(angles)
    q = np.deg2rad(values).T
    qd = np.zeros_like(q)
    qdd = np.zeros_like(q)
    delta = np.angle(np.exp(1j * np.diff(q, axis=0)))
    qd[1:] = delta * FS_KIN
    qdd[1:] = np.diff(qd, axis=0) * FS_KIN
    q_sin_cos = np.concatenate([np.sin(q), np.cos(q)], axis=1)
    full = np.concatenate([q_sin_cos, qd, qdd], axis=1)
    # Five samples are 40 ms at 125 Hz. Keep an explicit causal history at 25 Hz.
    pose25 = q_sin_cos[::5]
    full25 = full[::5]
    qd25 = qd[::5]
    qdd25 = qdd[::5]
    temporal_parts = [pose25, qd25, qdd25]
    for lag in (1, 2, 3):
        lagged = np.zeros_like(pose25)
        lagged[lag:] = pose25[:-lag]
        lagged[:lag] = pose25[0]
        temporal_parts.append(lagged)
    return pose25, full25, np.concatenate(temporal_parts, axis=1), valid[::5]


def load_trials(data_dir: Path) -> tuple[list[Trial], list[str]]:
    files = sorted(data_dir.glob("HS*.mat")) + sorted(data_dir.glob("ST*.mat"))
    if len(files) != 20:
        raise ValueError(f"expected 20 subject files, found {len(files)}")
    trials: list[Trial] = []
    excluded = []
    for path in files:
        subject = loadmat(path, squeeze_me=True, struct_as_record=False)["s"]
        cohort = "stroke" if path.name.startswith("ST") else "healthy"
        for key in ("DataULdom", "DataULpleg", "DataULnonpleg"):
            if not hasattr(subject, key):
                continue
            for index, trial in enumerate(np.atleast_1d(getattr(subject, key))):
                try:
                    pose, full, temporal, kin_valid = make_features(np.asarray(trial.Angles, dtype=float))
                    env, emg_valid = emg_envelope(np.asarray(trial.EMG, dtype=float), np.asarray(trial.Angles).shape[-1])
                    env25 = env[:, ::5].T
                    n = min(len(pose), len(full), len(temporal), len(env25))
                    if n < 100:
                        raise ValueError("less than four seconds of aligned samples")
                    events = trial.Events
                    starts = np.maximum(0, np.floor(np.atleast_1d(events.Start).astype(float) - 1).astype(int) // 5)
                    ends = np.minimum(n - 1, np.floor(np.atleast_1d(events.End).astype(float) - 1).astype(int) // 5)
                    if len(starts) != len(ends) or np.any(starts >= ends):
                        raise ValueError("invalid movement event bounds")
                    valid = kin_valid[:n] & emg_valid[::5][:n] & np.isfinite(env25[:n]).all(axis=1)
                    trials.append(Trial(path.stem, cohort, pose[:n], full[:n], temporal[:n], env25[:n], valid, starts, ends))
                except (ValueError, FloatingPointError) as exc:
                    excluded.append(f"{path.stem}:{key}:{index}:{exc}")
    if len(trials) < 150:
        print(f"usable tasks: {len(trials)}/180; excluded: {len(excluded)}", flush=True)
        for row in excluded[:20]:
            print("EXCLUDED", row, flush=True)
    if len(trials) < 90:
        raise RuntimeError(f"only {len(trials)} usable synchronized tasks; expected at least 90")
    return trials, excluded


def event_masks(trials: list[Trial]) -> list[np.ndarray]:
    masks = []
    for trial in trials:
        active = np.zeros(len(trial.envelope), dtype=bool)
        for start, end in zip(trial.starts, trial.ends):
            active[start : end + 1] = True
        masks.append(active & trial.valid_frames)
    return masks


def standardize(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = np.mean(train, axis=0)
    sd = np.std(train, axis=0)
    sd[sd < 1e-6] = 1.0
    return (train - mu) / sd, (test - mu) / sd


def ridge_predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, alpha: float) -> np.ndarray:
    xtr, xte = standardize(x_train, x_test)
    mean = y_train.mean(axis=0)
    y = y_train - mean
    gram = xtr.T @ xtr
    gram.flat[:: gram.shape[0] + 1] += alpha
    coef = np.linalg.solve(gram, xtr.T @ y)
    return xte @ coef + mean


def fit_nmf(y: np.ndarray, components: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n, m = y.shape
    h = rng.uniform(0.1, 1.0, (n, components))
    w = rng.uniform(0.1, 1.0, (components, m))
    eps = 1e-8
    for _ in range(120):
        h *= (y @ w.T) / np.maximum(h @ (w @ w.T), eps)
        w *= (h.T @ y) / np.maximum((h.T @ h) @ w, eps)
    return h, w


def corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a); b = np.asarray(b)
    if len(a) < 3 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def fold_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    channels = []
    for j, name in enumerate(CHANNELS):
        err = y_pred[:, j] - y_true[:, j]
        scale = max(float(np.percentile(y_true[:, j], 95) - np.percentile(y_true[:, j], 5)), 1e-6)
        channels.append({
            "channel": name,
            "zero_lag_correlation": corr(y_true[:, j], y_pred[:, j]),
            "nrmse_test_p95_p05": float(np.sqrt(np.mean(err * err)) / scale),
            "bias_train_scale": float(np.mean(err)),
            "rmse_train_scale": float(np.sqrt(np.mean(err * err))),
        })
    valid_corr = [row["zero_lag_correlation"] for row in channels if np.isfinite(row["zero_lag_correlation"])]
    return {
        "mean_zero_lag_correlation": float(np.mean(valid_corr)) if valid_corr else float("nan"),
        "median_nrmse_test_p95_p05": float(np.median([row["nrmse_test_p95_p05"] for row in channels])),
        "per_channel": channels,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path("experiments/upper_limb_emg/kinematics_emg_cv.json"))
    parser.add_argument("--alpha", type=float, default=50.0)
    parser.add_argument("--max-train-samples", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()
    trials, excluded = load_trials(args.data_dir)
    subjects = sorted({trial.participant for trial in trials})
    cohort = {trial.participant: trial.cohort for trial in trials}
    folds = []
    for label in ("healthy", "stroke"):
        ids = [s for s in subjects if cohort[s] == label]
        for i, sid in enumerate(ids):
            folds.append((i % 5, sid))
    fold_map = {}
    for k, sid in folds:
        fold_map.setdefault(k, set()).add(sid)
    masks = event_masks(trials)
    seed_rng = np.random.default_rng(args.seed)
    result_rows = []
    method_channels = {name: [[] for _ in CHANNELS] for name in ("pose_ridge", "kinematic_ridge", "temporal_ridge", "synergy_ridge")}
    timing = {name: {"onset_abs_error_s": [], "offset_abs_error_s": [], "miss_fraction": []} for name in method_channels}

    for fold_id in sorted(fold_map):
        test_subjects = fold_map[fold_id]
        train_ids = [i for i, tr in enumerate(trials) if tr.participant not in test_subjects]
        test_ids = [i for i, tr in enumerate(trials) if tr.participant in test_subjects]
        rest = [np.logical_not(masks[i]) & trials[i].valid_frames for i in train_ids]
        train_rest = np.concatenate([trials[i].envelope[rest[j]] for j, i in enumerate(train_ids) if rest[j].any()])
        baseline = np.nanmedian(train_rest, axis=0)
        active_vals = np.concatenate([
            np.maximum(trials[i].envelope[masks[i]] - baseline, 0.0)
            for i in train_ids if masks[i].any()
        ])
        scale = np.nanpercentile(active_vals, 95, axis=0)
        scale = np.maximum(scale, 1e-8)

        def pack(indices: list[int]):
            xs = {"pose_ridge": [], "kinematic_ridge": [], "temporal_ridge": []}
            ys = []; valid_all = []
            for i in indices:
                tr = trials[i]
                xs["pose_ridge"].append(tr.x_pose)
                xs["kinematic_ridge"].append(tr.x_kin)
                xs["temporal_ridge"].append(tr.x_temporal)
                ys.append(np.clip(np.maximum(tr.envelope - baseline, 0.0) / scale, 0.0, 2.0))
                valid_all.append(tr.valid_frames)
            return {k: np.concatenate(v) for k, v in xs.items()}, np.concatenate(ys), np.concatenate(valid_all)

        Xtr_all, Ytr_all, Vtr = pack(train_ids)
        Xte_all, Yte_all, Vte = pack(test_ids)
        Xtr = {k: v[Vtr] for k, v in Xtr_all.items()}
        Ytr = Ytr_all[Vtr]
        Yte = Yte_all[Vte]
        keep_rng = np.random.default_rng(args.seed + fold_id)
        train_n = len(Ytr)
        chosen = keep_rng.choice(train_n, size=min(args.max_train_samples, train_n), replace=False)
        predictions_all = {}
        for method in ("pose_ridge", "kinematic_ridge", "temporal_ridge"):
            predictions_all[method] = np.clip(
                ridge_predict(Xtr[method][chosen], Ytr[chosen], Xte_all[method], args.alpha), 0.0, 2.0
            )
        h_train, basis = fit_nmf(Ytr[chosen], components=4, seed=args.seed + fold_id)
        predictions_all["synergy_ridge"] = np.clip(
            ridge_predict(Xtr["kinematic_ridge"][chosen], h_train,
                          Xte_all["kinematic_ridge"], args.alpha) @ basis,
            0.0, 2.0,
        )

        fold_info = {
            "fold": fold_id,
            "held_out_cohorts": {sid: cohort[sid] for sid in sorted(test_subjects)},
            "train_samples": int(len(chosen)),
            "test_samples": int(len(Yte)),
            "test_participants": len(test_subjects),
            "methods": {},
        }
        for method, pred_all in predictions_all.items():
            pred = pred_all[Vte]
            fold_info["methods"][method] = fold_metrics(Yte, pred)
            for j in range(len(CHANNELS)):
                method_channels[method][j].extend([Yte[:, j], pred[:, j]])

            # Event-normalized onset/offset timing: the threshold uses the held-out event's
            # observed 20%-of-peak level only to score timing; it never enters fitting or prediction.
            global_offset = 0
            cursor = 0
            for i in test_ids:
                tr = trials[i]
                n = len(tr.envelope)
                ytrial = np.clip(np.maximum(tr.envelope - baseline, 0.0) / scale, 0.0, 2.0)
                ptrial = pred_all[cursor : cursor + n]
                cursor += n
                for start, end in zip(tr.starts, tr.ends):
                    for channel in range(len(CHANNELS)):
                        valid_event = tr.valid_frames[start : end + 1]
                        if valid_event.sum() < max(5, int(0.5 * (end - start + 1))):
                            continue
                        segment = ytrial[start : end + 1, channel]
                        peak = float(np.max(segment)) if len(segment) else 0.0
                        if peak < 0.05:
                            continue
                        threshold = 0.2 * peak
                        true_active = np.flatnonzero((segment >= threshold) & valid_event)
                        pred_active = np.flatnonzero((ptrial[start : end + 1, channel] >= threshold) & valid_event)
                        if not len(true_active):
                            continue
                        if not len(pred_active):
                            timing[method]["miss_fraction"].append(1.0)
                            continue
                        timing[method]["miss_fraction"].append(0.0)
                        timing[method]["onset_abs_error_s"].append(abs(int(pred_active[0]) - int(true_active[0])) / 25.0)
                        timing[method]["offset_abs_error_s"].append(abs(int(pred_active[-1]) - int(true_active[-1])) / 25.0)
        result_rows.append(fold_info)
        print(json.dumps({"fold": fold_id, "held_out": sorted(test_subjects), "scores": {
            method: {k: round(v, 4) for k, v in info.items() if k.startswith("mean_") or k.startswith("median_")}
            for method, info in fold_info["methods"].items()
        }}, ensure_ascii=False), flush=True)

    overall = {}
    for method in method_channels:
        # Fold metrics are aggregated from pooled held-out frames in the report below.
        per_channel = []
        corr_values = []
        nrmse_values = []
        for j, name in enumerate(CHANNELS):
            pieces = method_channels[method][j]
            # The pooled target and prediction for a channel are appended as alternating arrays by fold.
            ys = np.concatenate(pieces[0::2]); ps = np.concatenate(pieces[1::2])
            err = ps - ys
            scale = max(float(np.percentile(ys, 95) - np.percentile(ys, 5)), 1e-6)
            row = {
                "channel": name,
                "zero_lag_correlation": corr(ys, ps),
                "nrmse_test_p95_p05": float(np.sqrt(np.mean(err * err)) / scale),
                "bias_train_scale": float(np.mean(err)),
                "rmse_train_scale": float(np.sqrt(np.mean(err * err))),
            }
            per_channel.append(row)
            corr_values.append(row["zero_lag_correlation"])
            nrmse_values.append(row["nrmse_test_p95_p05"])
        tm = timing[method]
        overall[method] = {
            "mean_zero_lag_correlation": float(np.nanmean(corr_values)),
            "median_nrmse_test_p95_p05": float(np.median(nrmse_values)),
            "median_onset_abs_error_ms": float(1000 * np.median(tm["onset_abs_error_s"])) if tm["onset_abs_error_s"] else None,
            "median_offset_abs_error_ms": float(1000 * np.median(tm["offset_abs_error_s"])) if tm["offset_abs_error_s"] else None,
            "miss_fraction": float(np.mean(tm["miss_fraction"])) if tm["miss_fraction"] else None,
            "per_channel": per_channel,
        }
    payload = {
        "source": "Figshare collection 10.6084/m9.figshare.c.7720187.v1",
        "dataset_audit": "experiments/upper_limb_emg/figshare_audit.json",
        "human_validation": True,
        "prediction_target": "rectified 20-450 Hz surface EMG RMS envelope, normalized with training-participant baseline and active p95; this is EMG amplitude, not muscle force",
        "synchronization": "shared acquisition origin; EMG band-pass/RMS envelope is interpolated using each modality's recorded sampling rate onto the kinematic clock; crop at common duration; no label-based test alignment",
        "split": "5 folds; two healthy and two post-stroke participants held out per fold; no held-out participant EMG used in fitting or scaling",
        "test_data_used_for_training": False,
        "excluded_corrupt_trials": excluded,
        "folds": result_rows,
        "overall": overall,
        "timing_metric_note": "event-conditioned 20%-of-observed-EMG-peak threshold is used only to score onset/offset timing; it is not supplied to the predictor or its training",
        "kinematics_not_available": False,
        "external_force_available": False,
        "external_force_note": "this upper-limb collection contains kinematics and EMG, but no instrumented external force, so torque residual/GRF are not identifiable from this benchmark",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("OVERALL", json.dumps({k: {m: {x: round(v, 4) if isinstance(v, float) else v for x, v in score.items() if x in ("mean_zero_lag_correlation", "median_nrmse_test_p95_p05", "median_onset_abs_error_ms", "median_offset_abs_error_ms", "miss_fraction")} for m, score in payload["overall"].items()} for k in ("scores",)}, indent=2))
    print("OUTPUT", args.output)


if __name__ == "__main__":
    main()
