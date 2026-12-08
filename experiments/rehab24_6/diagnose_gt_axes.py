#!/usr/bin/env python3
"""Check REHAB 3D/2D GT projection and per-axis lifting residuals; fits no pose model."""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from evaluate import procrustes


def normalize_3d(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = values.mean(axis=0)
    scale = np.sqrt(3.0) / max(np.sqrt(np.mean(np.sum((values - center) ** 2, axis=1))), 1e-12)
    transform = np.eye(4)
    transform[:3, :3] *= scale
    transform[:3, 3] = -scale * center
    return (transform @ np.c_[values, np.ones(len(values))].T).T, transform


def normalize_2d(values: np.ndarray) -> np.ndarray:
    center = values.mean(axis=0)
    scale = np.sqrt(2.0) / max(np.sqrt(np.mean(np.sum((values - center) ** 2, axis=1))), 1e-12)
    return np.array([[scale, 0.0, -scale * center[0]],
                     [0.0, scale, -scale * center[1]], [0.0, 0.0, 1.0]])


def fit_projection(xyz: np.ndarray, image: np.ndarray) -> np.ndarray:
    x_norm, t3 = normalize_3d(xyz)
    t2 = normalize_2d(image)
    image_norm = (t2 @ np.c_[image, np.ones(len(image))].T).T
    design = np.zeros((2 * len(xyz), 12), dtype=np.float64)
    design[0::2, :4] = x_norm
    design[0::2, 8:] = -image_norm[:, 0, None] * x_norm
    design[1::2, 4:8] = x_norm
    design[1::2, 8:] = -image_norm[:, 1, None] * x_norm
    _, _, vectors = np.linalg.svd(design, full_matrices=False)
    return np.linalg.inv(t2) @ vectors[-1].reshape(3, 4) @ t3


def project(matrix: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    projected = (matrix @ np.c_[xyz, np.ones(len(xyz))].T).T
    return projected[:, :2] / projected[:, 2, None]


def fit_plane_homography(plane: np.ndarray, image: np.ndarray) -> np.ndarray:
    t2 = normalize_2d(plane)
    t_image = normalize_2d(image)
    plane_norm = (t2 @ np.c_[plane, np.ones(len(plane))].T).T
    image_norm = (t_image @ np.c_[image, np.ones(len(image))].T).T
    design = np.zeros((2 * len(plane), 9), dtype=np.float64)
    design[0::2, :3] = plane_norm
    design[0::2, 6:] = -image_norm[:, 0, None] * plane_norm
    design[1::2, 3:6] = plane_norm
    design[1::2, 6:] = -image_norm[:, 1, None] * plane_norm
    _, _, vectors = np.linalg.svd(design, full_matrices=False)
    return np.linalg.inv(t_image) @ vectors[-1].reshape(3, 3) @ t2


def project_plane(matrix: np.ndarray, plane: np.ndarray) -> np.ndarray:
    projected = (matrix @ np.c_[plane, np.ones(len(plane))].T).T
    return projected[:, :2] / projected[:, 2, None]


def quantiles(values: np.ndarray) -> dict[str, float]:
    return {name: float(value) for name, value in zip(
        ("p50", "p95", "p99"), np.percentile(values, [50, 95, 99]))}


def analyze_predictions(results_dir: Path) -> tuple[list[dict], np.ndarray]:
    rows, pooled = [], []
    for file in sorted(results_dir.glob("*.npz")):
        data = np.load(file)
        count = min(len(data["gt3"]), len(data["mag_raw"]))
        ground_truth = data["gt3"][:count]
        prediction = data["mag_raw"][:count]
        score = data["rtm_sc"][:count]
        valid = np.nanmean(score, axis=1) > 0.2
        valid &= np.all(np.isfinite(prediction), axis=(1, 2))
        difference = procrustes(prediction[valid], ground_truth[valid]) - ground_truth[valid]
        pooled.append(difference.reshape(-1, 3))
        squared = np.sum(difference ** 2, axis=(0, 1))
        rows.append({
            "recording": file.stem,
            "valid_frames": int(valid.sum()),
            "valid_fraction": float(valid.mean()),
            "aligned_axis_mae_mm": (np.mean(np.abs(difference), axis=(0, 1)) * 1000).tolist(),
            "aligned_axis_rmse_mm": (np.sqrt(np.mean(difference ** 2, axis=(0, 1))) * 1000).tolist(),
            "aligned_axis_squared_error_fraction": (squared / max(float(squared.sum()), 1e-12)).tolist(),
            "gt_2d_alignment_error_px": float(data["align_err_px"]),
        })
    values = np.concatenate(pooled, axis=0) if pooled else np.zeros((0, 3))
    return rows, values


def analyze_camera_projection(source_root: Path, recordings: list[str]) -> list[dict]:
    rows = []
    for recording in recordings:
        ex, participant = recording.split("/")
        xyz4 = np.load(source_root / ex / f"{participant}-30fps.npy", allow_pickle=False)
        screen = np.load(source_root / ex / f"{participant}-c17-30fps.npy", allow_pickle=False)
        count = min(len(xyz4), len(screen))
        xyz = xyz4[:count, :, :3].reshape(-1, 3)
        image = screen[:count].reshape(-1, 2)
        split = int(len(xyz) * 0.8)
        full = fit_projection(xyz[:split], image[:split])
        full_error = np.linalg.norm(project(full, xyz[split:]) - image[split:], axis=1)
        # Fit a plane homography with the documented array's z coordinate omitted.
        plane = xyz[:, :2]
        planar = fit_plane_homography(plane[:split], image[:split])
        planar_error = np.linalg.norm(project_plane(planar, plane[split:]) - image[split:], axis=1)
        rows.append({
            "recording": recording,
            "train_fraction": 0.8,
            "held_out_points": int(len(full_error)),
            "xyz_projective_reprojection_error_px": quantiles(full_error),
            "xy_only_homography_error_px": quantiles(planar_error),
            "xy_only_error_growth_p95_px": float(np.percentile(planar_error, 95) - np.percentile(full_error, 95)),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, help="REHAB x/ directory with 3D and c17 arrays")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    predictions, residuals = analyze_predictions(args.results_dir)
    payload = {
        "interpretation": "Per-axis pose residuals are after frame-wise Procrustes; this removes global rotation/scale and is not absolute world-axis accuracy.",
        "prediction_recordings": predictions,
        "pooled_aligned_axis_mae_mm": (np.mean(np.abs(residuals), axis=0) * 1000).tolist() if len(residuals) else None,
        "pooled_aligned_axis_rmse_mm": (np.sqrt(np.mean(residuals ** 2, axis=0)) * 1000).tolist() if len(residuals) else None,
        "camera_projection_checks": [],
    }
    if args.source_root:
        payload["camera_projection_checks"] = analyze_camera_projection(
            args.source_root, ["Ex3/PM_010", "Ex3/PM_011"]
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print("OUTPUT", args.output)


if __name__ == "__main__":
    main()
