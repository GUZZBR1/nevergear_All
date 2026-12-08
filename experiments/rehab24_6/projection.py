"""Image-coordinate conventions used by the pretrained MotionAGFormer H36M lifter."""

from __future__ import annotations

import numpy as np


def normalize_screen_coordinates(
    points_xy: np.ndarray,
    image_width: int | float,
    image_height: int | float,
) -> np.ndarray:
    """Map pixel coordinates to the lifter's aspect-preserving normalized frame.

    MotionAGFormer follows the Human3.6M convention: both pixel axes are divided by
    image width, then the vertical range is centered using ``height / width``.
    """
    points = np.asarray(points_xy)
    if points.ndim < 1 or points.shape[-1] != 2:
        raise ValueError("points_xy must have a final dimension of 2")
    width = float(image_width)
    height = float(image_height)
    if not np.isfinite(width) or not np.isfinite(height) or width <= 0 or height <= 0:
        raise ValueError("image dimensions must be finite and positive")
    return points / width * 2.0 - np.asarray([1.0, height / width], dtype=points.dtype)
