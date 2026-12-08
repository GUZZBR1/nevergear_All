"""Left/right swap fix (Sports2D/realtime.py _fix_left_right): a real swap is undone, small motion is left alone."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from Sports2D.realtime import _lr_pairs, _fix_left_right  # noqa: E402

NAMES = ['Hip', 'RShoulder', 'LShoulder', 'RElbow', 'LElbow', 'RWrist', 'LWrist', 'RAnkle', 'LAnkle']
IDS = list(range(len(NAMES)))
ENGINE = SimpleNamespace(keypoints_names=NAMES, keypoints_ids=IDS)
GROUPS = _lr_pairs(ENGINE)
THR = 0.3


def pose(shift=0.0):
    # a standing person, 400 px tall, facing the camera; arms out to the sides
    k = np.array([
        [320, 300],                     # Hip
        [290, 200], [350, 200],         # RShoulder, LShoulder
        [250, 250], [390, 250],         # RElbow, LElbow
        [220, 300], [420, 300],         # RWrist, LWrist
        [300, 500], [340, 500],         # RAnkle, LAnkle
    ], dtype=float)
    k[:, 0] += shift
    return k


def swapped_arms(k):
    out = k.copy()
    for a, b in [(1, 2), (3, 4), (5, 6)]:
        out[[a, b]] = out[[b, a]]
    return out


def test_pairs_only_arms():
    # one group (arms); each pair is (left id, right id), in the order the names are listed
    assert GROUPS == [[(2, 1), (4, 3), (6, 5)]]


def test_swap_is_undone_after_a_real_swap():
    prev = pose()
    cur = swapped_arms(pose())
    scores = np.full(len(NAMES), 0.9)
    k, s = _fix_left_right(cur, scores, prev, GROUPS, THR)
    assert np.allclose(k, pose())


def test_small_motion_is_not_swapped():
    prev = pose()
    cur = pose(shift=5.0)  # 5 px of motion, far below 0.3 x height
    scores = np.full(len(NAMES), 0.9)
    k, _ = _fix_left_right(cur, scores, prev, GROUPS, THR)
    assert np.allclose(k, cur)


def test_no_previous_frame_keeps_input():
    cur = swapped_arms(pose())
    scores = np.full(len(NAMES), 0.9)
    k, _ = _fix_left_right(cur, scores, None, GROUPS, THR)
    assert np.allclose(k, cur)


def test_low_confidence_keypoints_are_not_compared():
    prev = pose()
    cur = swapped_arms(pose())
    scores = np.full(len(NAMES), 0.1)  # nothing reaches the threshold: too few to decide
    k, _ = _fix_left_right(cur, scores, prev, GROUPS, THR)
    assert np.allclose(k, cur)


def test_fix_is_off_by_default():
    # The fix is not proven to improve accuracy (see the PR description): process_frame must not swap by default.
    from Sports2D import realtime
    assert realtime.LR_FIX_ENABLED is False
