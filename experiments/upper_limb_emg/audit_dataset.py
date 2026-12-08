#!/usr/bin/env python3
"""Audit the synchronized upper-limb marker/angle/EMG Figshare release."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat


def arrays(value: object) -> np.ndarray:
    return np.atleast_1d(np.asarray(value, dtype=float))


def audit_file(path: Path) -> dict:
    subject = loadmat(path, squeeze_me=True, struct_as_record=False)["s"]
    group = "stroke" if path.name.startswith("ST") else "healthy"
    result = {
        "group": group,
        "kinematic_hz": int(subject.KinFreq),
        "emg_hz": int(subject.EmgFreq),
        "tasks": 0,
        "movement_repetitions": 0,
        "duration_s": [],
        "angle_frames": 0,
        "emg_samples": 0,
        "angle_finite_fraction": [],
        "emg_finite_fraction": [],
        "sampling_ratio_error_frames": [],
        "event_bounds_errors": 0,
        "corrupt_emg_trials": 0,
    }
    for name in ("DataULdom", "DataULpleg", "DataULnonpleg"):
        if not hasattr(subject, name):
            continue
        result["side"] = name.removeprefix("DataUL")
        for trial in np.atleast_1d(getattr(subject, name)):
            angle = np.asarray(trial.Angles, dtype=float)
            emg = np.asarray(trial.EMG, dtype=float)
            marker = np.asarray(trial.Marker, dtype=float)
            starts, ends = arrays(trial.Events.Start), arrays(trial.Events.End)
            kin_n, emg_n = angle.shape[-1], emg.shape[-1]
            result["tasks"] += 1
            result["movement_repetitions"] += min(len(starts), len(ends))
            result["duration_s"].append(min(kin_n / result["kinematic_hz"], emg_n / result["emg_hz"]))
            result["angle_frames"] += kin_n
            result["emg_samples"] += emg_n
            result["angle_finite_fraction"].append(float(np.isfinite(angle).mean()))
            result["emg_finite_fraction"].append(float(np.isfinite(emg).mean()))
            result["sampling_ratio_error_frames"].append(
                float(kin_n - emg_n * result["kinematic_hz"] / result["emg_hz"])
            )
            if not np.isfinite(emg).all():
                result["corrupt_emg_trials"] += 1
            if (
                len(starts) != len(ends)
                or np.any(starts < 0)
                or np.any(ends >= kin_n)
                or np.any(starts >= ends)
            ):
                result["event_bounds_errors"] += 1
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path("experiments/upper_limb_emg/figshare_audit.json"))
    args = parser.parse_args()
    files = sorted(args.data_dir.glob("HS*.mat")) + sorted(args.data_dir.glob("ST*.mat"))
    if len(files) != 20:
        raise SystemExit(f"Expected the 20-participant release, found {len(files)} files in {args.data_dir}")
    rows = [audit_file(path) for path in files]
    if any(row["kinematic_hz"] != 125 or row["emg_hz"] != 1000 for row in rows):
        raise SystemExit("Unexpected sampling rates; update the synchronizer before modeling")
    groups = {}
    for group in ("healthy", "stroke"):
        subset = [row for row in rows if row["group"] == group]
        groups[group] = {
            "participants": len(subset),
            "tasks": sum(row["tasks"] for row in subset),
            "movement_repetitions": sum(row["movement_repetitions"] for row in subset),
            "duration_s": round(sum(sum(row["duration_s"]) for row in subset), 2),
            "angle_frames": sum(row["angle_frames"] for row in subset),
            "emg_samples": sum(row["emg_samples"] for row in subset),
            "corrupt_emg_trials": sum(row["corrupt_emg_trials"] for row in subset),
            "event_bounds_errors": sum(row["event_bounds_errors"] for row in subset),
            "max_abs_rate_mismatch_kinematic_frames": max(
                max(abs(x) for x in row["sampling_ratio_error_frames"]) for row in subset
            ),
            "min_finite_fraction": min(
                min(row["angle_finite_fraction"] + row["emg_finite_fraction"]) for row in subset
            ),
        }
    payload = {
        "source": "Figshare collection 10.6084/m9.figshare.c.7720187.v1",
        "license": "CC BY 4.0",
        "participants": len(rows),
        "sampling_hz": {"kinematics": 125, "emg": 1000},
        "groups": groups,
        "sync_policy": "use each file's shared acquisition start; resample EMG envelope to kinematic timestamps and crop to the common duration; never align to held-out EMG labels",
        "participant_audit": [
            {
                "group": row["group"],
                "side": row.get("side"),
                "tasks": row["tasks"],
                "repetitions": row["movement_repetitions"],
                "duration_s": round(sum(row["duration_s"]), 2),
                "corrupt_emg_trials": row["corrupt_emg_trials"],
                "event_bounds_errors": row["event_bounds_errors"],
                "max_abs_rate_mismatch_kinematic_frames": round(
                    max(abs(x) for x in row["sampling_ratio_error_frames"]), 3
                ),
            }
            for row in rows
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "participants": len(rows), "groups": groups}, indent=2))


if __name__ == "__main__":
    main()
