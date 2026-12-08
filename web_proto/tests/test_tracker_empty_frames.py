"""Regression: an empty frame between detections must not break the tracker.

Before the fix, frames_since_last_seen became a Python list after an empty
frame, and the next detection raised TypeError inside sort_people_sports2d.
"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from Sports2D.realtime import FrameSession, _track, default_config  # noqa: E402


def test_detection_empty_detection_keeps_tracking():
    cfg = default_config()
    kpts, nk = 17, 1
    person = np.random.default_rng(0).uniform(100, 200, (nk, kpts, 2))
    scores = np.full((nk, kpts), 0.9)
    empty_kpts, empty_scores = np.zeros((0, kpts, 2)), np.zeros((0, kpts))

    session = FrameSession()
    _track(None, person, scores, session, cfg, 0.0)
    _track(None, empty_kpts, empty_scores, session, cfg, 0.0)
    assert isinstance(session.frames_since_last_seen, np.ndarray)

    # Must not raise, and the same person keeps slot 0.
    out, _ = _track(None, person, scores, session, cfg, 0.0)
    assert len(out) == 1
    assert isinstance(session.frames_since_last_seen, np.ndarray)
    assert session.frames_since_last_seen[0] == 0
