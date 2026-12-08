#!/usr/bin/env python3
"""Small participant-held-out kinematics-to-EMG MLP; can package MAT data locally and train on Colab."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from benchmark_kinematics_to_emg import CHANNELS, corr, load_trials


def package(data_dir: Path, output: Path) -> None:
    trials, excluded = load_trials(data_dir)
    lengths = np.asarray([len(t.envelope) for t in trials], dtype=np.int64)
    meta = []
    for i, trial in enumerate(trials):
        meta.append({
            "participant": trial.participant,
            "cohort": trial.cohort,
            "length": int(lengths[i]),
            "starts": trial.starts.tolist(),
            "ends": trial.ends.tolist(),
        })
    arrays = {
        "x": np.concatenate([t.x_temporal for t in trials]).astype(np.float32),
        "y": np.concatenate([t.envelope for t in trials]).astype(np.float32),
        "valid": np.concatenate([t.valid_frames for t in trials]),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)
    output.with_suffix(".json").write_text(json.dumps({
        "trials": meta,
        "excluded_corrupt_trials": excluded,
        "channels": CHANNELS,
        "feature_rate_hz": 25,
        "feature_names": "sin/cos joint pose, joint velocity and acceleration, three causal pose history samples",
        "source": "Figshare 10.6084/m9.figshare.c.7720187.v1",
    }, indent=2), encoding="utf-8")
    print(f"PACKAGED {len(trials)} trials, {len(arrays['x'])} frames, {arrays['x'].shape[1]} features -> {output}")


def masks_for_trials(meta: list[dict], dataset: Path) -> tuple[list[np.ndarray], list[np.ndarray]]:
    active, valid, offset = [], [], 0
    with np.load(dataset, allow_pickle=False) as data:
        validity = data["valid"]
        for row in meta:
            n = row["length"]
            act = np.zeros(n, dtype=bool)
            for start, end in zip(row["starts"], row["ends"]):
                act[int(start):int(end) + 1] = True
            active.append(act & validity[offset:offset + n])
            valid.append(validity[offset:offset + n].astype(bool))
            offset += n
    return active, valid


def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    rows = []
    for j, name in enumerate(CHANNELS):
        err = pred[:, j] - y[:, j]
        span = max(float(np.percentile(y[:, j], 95) - np.percentile(y[:, j], 5)), 1e-6)
        rows.append({
            "channel": name,
            "zero_lag_correlation": corr(y[:, j], pred[:, j]),
            "nrmse_test_p95_p05": float(np.sqrt(np.mean(err * err)) / span),
        })
    return {
        "mean_zero_lag_correlation": float(np.nanmean([r["zero_lag_correlation"] for r in rows])),
        "median_nrmse_test_p95_p05": float(np.median([r["nrmse_test_p95_p05"] for r in rows])),
        "per_channel": rows,
    }


def train(dataset: Path, max_train_samples: int, epochs: int, seed: int, output: Path) -> None:
    import torch
    from torch import nn

    class MLP(nn.Module):
        def __init__(self, in_features: int, out_features: int):
            super().__init__()
            self.layers = nn.Sequential(
                nn.Linear(in_features, 64), nn.GELU(), nn.Dropout(0.10),
                nn.Linear(64, 64), nn.GELU(), nn.Linear(64, out_features),
            )

        def forward(self, x):
            return self.layers(x)

    metadata = json.loads(dataset.with_suffix(".json").read_text(encoding="utf-8"))
    trial_meta = metadata["trials"]
    active, valid = masks_for_trials(trial_meta, dataset)
    with np.load(dataset, allow_pickle=False) as archive:
        x_all, y_raw = archive["x"], archive["y"]
    subject_cohort = {r["participant"]: r["cohort"] for r in trial_meta}
    subjects = sorted(subject_cohort)
    fold_map: dict[int, set[str]] = {}
    for cohort in ("healthy", "stroke"):
        ids = [s for s in subjects if subject_cohort[s] == cohort]
        for i, subject in enumerate(ids):
            fold_map.setdefault(i % 5, set()).add(subject)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("DEVICE", torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", flush=True)
    torch.set_num_threads(2)
    rng = np.random.default_rng(seed)
    offsets = np.cumsum([0] + [int(r["length"]) for r in trial_meta])
    fold_rows = []
    event_timing = {"onset_abs_error_ms": [], "offset_abs_error_ms": [], "miss_fraction": []}

    for fold, test_subjects in sorted(fold_map.items()):
        test_trials = [i for i, r in enumerate(trial_meta) if r["participant"] in test_subjects]
        train_by_subject: dict[str, list[int]] = {}
        for i, row in enumerate(trial_meta):
            if row["participant"] not in test_subjects:
                train_by_subject.setdefault(row["participant"], []).append(i)
        train_trials, val_trials = [], []
        for participant, ids in sorted(train_by_subject.items()):
            val_trials.extend(ids[::5])
            train_trials.extend(ids[1::5])
            train_trials.extend(ids[2::5])
            train_trials.extend(ids[3::5])
            train_trials.extend(ids[4::5])

        rest = [np.logical_not(active[i]) & valid[i] for i in train_trials]
        train_rest = np.concatenate([y_raw[offsets[i]:offsets[i + 1]][mask] for i, mask in zip(train_trials, rest) if mask.any()])
        baseline = np.nanmedian(train_rest, axis=0)
        train_active = np.concatenate([
            np.maximum(y_raw[offsets[i]:offsets[i + 1]][active[i]] - baseline, 0.0)
            for i in train_trials if active[i].any()
        ])
        scale = np.maximum(np.nanpercentile(train_active, 95, axis=0), 1e-8)
        y_scaled = np.clip(np.maximum(y_raw - baseline, 0.0) / scale, 0.0, 2.0).astype(np.float32)

        def sample_ids(trial_ids: list[int], limit: int | None = None) -> np.ndarray:
            rows = np.concatenate([
                np.arange(offsets[i], offsets[i + 1])[valid[i]] for i in trial_ids if valid[i].any()
            ])
            if limit is not None and len(rows) > limit:
                rows = rng.choice(rows, size=limit, replace=False)
            return rows

        fit_ids = sample_ids(train_trials, max_train_samples)
        val_ids = sample_ids(val_trials, 20000)
        test_ids = sample_ids(test_trials)
        x_mu = x_all[fit_ids].mean(axis=0)
        x_sd = x_all[fit_ids].std(axis=0)
        x_sd[x_sd < 1e-6] = 1.0

        x_fit = torch.from_numpy(((x_all[fit_ids] - x_mu) / x_sd).astype(np.float32)).to(device)
        y_fit = torch.from_numpy(y_scaled[fit_ids]).to(device)
        x_val = torch.from_numpy(((x_all[val_ids] - x_mu) / x_sd).astype(np.float32)).to(device)
        y_val = torch.from_numpy(y_scaled[val_ids]).to(device)
        model = MLP(x_fit.shape[1], len(CHANNELS)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        best_loss, best_state, patience, epochs_run = float("inf"), None, 0, 0
        for epoch in range(epochs):
            model.train()
            order = torch.randperm(len(x_fit), device=device)
            for start in range(0, len(order), 2048):
                ids = order[start:start + 2048]
                optimizer.zero_grad(set_to_none=True)
                loss = torch.mean((model(x_fit[ids]) - y_fit[ids]) ** 2)
                loss.backward()
                optimizer.step()
            model.eval()
            with torch.no_grad():
                val_loss = float(torch.mean((model(x_val) - y_val) ** 2).item())
            epochs_run = epoch + 1
            if val_loss < best_loss - 1e-5:
                best_loss = val_loss
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                patience = 0
            else:
                patience += 1
                if patience >= 8:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        preds = []
        with torch.no_grad():
            for start in range(0, len(test_ids), 8192):
                ids = test_ids[start:start + 8192]
                xt = torch.from_numpy(((x_all[ids] - x_mu) / x_sd).astype(np.float32)).to(device)
                preds.append(model(xt).clamp(0.0, 2.0).cpu().numpy())
        y_test, pred_test = y_scaled[test_ids], np.concatenate(preds)
        score = metrics(y_test, pred_test)
        fold_rows.append({
            "fold": fold,
            "held_out_subjects": sorted(test_subjects),
            "training_participants": len({trial_meta[i]["participant"] for i in train_trials}),
            "validation_participants": len({trial_meta[i]["participant"] for i in val_trials}),
            "train_samples": int(len(fit_ids)),
            "validation_samples": int(len(val_ids)),
            "test_samples": int(len(test_ids)),
            "epochs": epochs_run,
            "best_validation_mse": best_loss,
            "metrics": score,
        })
        print(json.dumps({"fold": fold, "held_out": sorted(test_subjects), "epochs": epochs_run, **{
            k: score[k] for k in ("mean_zero_lag_correlation", "median_nrmse_test_p95_p05")
        }}, flush=True), flush=True)

        # Score onset/offset only inside the independently held-out annotated event intervals.
        cursor = 0
        for ti in test_trials:
            n = int(trial_meta[ti]["length"])
            env = y_scaled[offsets[ti]:offsets[ti + 1]]
            pred_by_trial = np.full_like(env, np.nan)
            sample_mask = valid[ti]
            pred_by_trial[sample_mask] = pred_test[cursor:cursor + int(sample_mask.sum())]
            cursor += int(sample_mask.sum())
            for start, end in zip(trial_meta[ti]["starts"], trial_meta[ti]["ends"]):
                start, end = int(start), int(end)
                valid_event = valid[ti][start:end + 1]
                if valid_event.sum() < max(5, int(0.5 * (end - start + 1))):
                    continue
                for channel in range(len(CHANNELS)):
                    segment = env[start:end + 1, channel]
                    peak = float(np.nanmax(segment))
                    if peak < 0.05:
                        continue
                    threshold = 0.2 * peak
                    truth = np.flatnonzero((segment >= threshold) & valid_event)
                    active_pred = np.flatnonzero((pred_by_trial[start:end + 1, channel] >= threshold) & valid_event)
                    if not len(truth):
                        continue
                    if not len(active_pred):
                        event_timing["miss_fraction"].append(1.0)
                        continue
                    event_timing["miss_fraction"].append(0.0)
                    event_timing["onset_abs_error_ms"].append(abs(int(active_pred[0]) - int(truth[0])) * 40.0)
                    event_timing["offset_abs_error_ms"].append(abs(int(active_pred[-1]) - int(truth[-1])) * 40.0)

    scores = [r["metrics"] for r in fold_rows]
    payload = {
        "source": metadata["source"],
        "dataset_human_validation": True,
        "prediction_target": "20-450 Hz surface EMG RMS envelope; amplitude only, not force or neural drive",
        "method": "64-64 GELU MLP, dropout 0.1, AdamW, early stopping on training-participant held-out trials",
        "split": "five folds holding out two healthy and two post-stroke participants; test EMG excluded from all fitting/scaling",
        "test_data_used_for_training": False,
        "feature_rate_hz": 25,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "folds": fold_rows,
        "overall": {
            "mean_zero_lag_correlation": float(np.mean([s["mean_zero_lag_correlation"] for s in scores])),
            "median_nrmse_test_p95_p05": float(np.median([s["median_nrmse_test_p95_p05"] for s in scores])),
            "median_onset_abs_error_ms": float(np.median(event_timing["onset_abs_error_ms"])) if event_timing["onset_abs_error_ms"] else None,
            "median_offset_abs_error_ms": float(np.median(event_timing["offset_abs_error_ms"])) if event_timing["offset_abs_error_ms"] else None,
            "miss_fraction": float(np.mean(event_timing["miss_fraction"])) if event_timing["miss_fraction"] else None,
        },
        "event_timing": event_timing,
        "limitations": ["no external force measurements in this dataset", "EMG envelope is not a validated muscle activation or force target", "the model is diagnostic research only and is not integrated in the product"],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("OVERALL", json.dumps(payload["overall"], indent=2), flush=True)
    print("OUTPUT", output, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--package", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path, default=Path("experiments/upper_limb_emg/neural_emg_cv.json"))
    parser.add_argument("--max-train-samples", type=int, default=50000)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()
    if args.data_dir:
        if not args.package:
            parser.error("--data-dir requires --package")
        package(args.data_dir, args.package)
    elif args.dataset:
        import torch
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        train(args.dataset, args.max_train_samples, args.epochs, args.seed, args.output)
    else:
        parser.error("supply --data-dir/--package to package MAT files or --dataset to train")


if __name__ == "__main__":
    main()
