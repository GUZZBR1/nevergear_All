#!/usr/bin/env python
# -*- coding: utf-8 -*-
'''
    Per-frame Sports2D inference for real-time use (webcam prototype).

    The pose tracker is built once per pose configuration (get_engine). Each frame
    follows the steps of process_fun in process.py: pose detection, non-maximum
    suppression, person tracking, keypoint likelihood thresholds, optional One Euro
    smoothing, then compute_angles_for_person.

    Data contract (version 1, JSON-serializable). Keep it stable: the browser-only
    version must return the same structure.
    - meta(config), sent once per connection:
        {"contract": 1, "keypoint_names": [...], "edges": [[i, j], ...], "angle_names": [...]}
    - process_frame(...), one per frame:
        {"contract": 1, "frame_shape": [h, w], "processing_ms": float,
         "persons": [{"id": int, "keypoints": [[x, y] | null, ...], "scores": [float | null, ...],
                      "angles": {name: degrees | null, ...}, "visible_side": str}]}
    Keypoints are in pixels of the input frame. Edges are indices into keypoint_names.
    Angle names follow config['angles'] (lowercase), with the conventions of process.py.

    Not applied in real time: floor angle correction of segment angles, and the
    post-processing of process_fun (interpolation and filtering over the whole sequence).
    Only sports2d tracking is implemented (deepsort is not).
'''

import copy
import logging
import threading
import time
import warnings

import numpy as np
from anytree import RenderTree
from rtmlib.tools.object_detection.post_processings import nms

from Pose2Sim.common import angle_dict, add_shoulder_neck_hip_coords, bbox_xyxy_compute, sort_people_sports2d
from Pose2Sim.poseEstimation import setup_model_class_mode, setup_pose_tracker
from Sports2D.Sports2D import DEFAULT_CONFIG
from Sports2D.process import compute_angles_for_person


CONTRACT_VERSION = 1
SHOULDER_NECK_HIP = ['RShoulder', 'LShoulder', 'Hip', 'Neck'] # added when missing, same as process_fun
DEFAULT_SMOOTHING = {'enabled': True, 'min_cutoff': 1.0, 'beta': 0.01, 'd_cutoff': 1.0}
# Left/right swap fix: a person facing the camera can get left and right keypoints exchanged. The swap is applied
# when it brings the pose closer to the previous frame of the same slot: mean distance after < LR_SWAP_RATIO x before.
LR_SWAP_RATIO = 0.5
# Off by default: not proven to improve accuracy (see the PR description). Enable only for experiments.
LR_FIX_ENABLED = False
LR_MIN_COMPARED = 4  # keypoints that must be compared on both sides of the decision
# The swap also needs a real jump: the mean distance without swap must exceed this fraction of the person height.
# Tuned on the demo video at 640 and full resolution (web_proto/bench/quality_bench.py): 0.3 to 0.4 help, 0.5 never triggers.
LR_MIN_JUMP = 0.3


## CONFIG
def default_config():
    '''
    Sports2D default config, with the lightest pose mode for real-time use.
    Override any key before calling process_frame.
    '''
    config = copy.deepcopy(DEFAULT_CONFIG)
    config['pose']['mode'] = 'lightweight'
    return config


## ONE EURO FILTER (frame by frame)
class OneEuroFilter:
    '''
    One Euro filter (Casiez et al., 2012), applied frame by frame on an array of shape (K, 2).
    NaN entries are kept as NaN and reset their state.
    '''
    def __init__(self, min_cutoff=1.0, beta=0.01, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        x = np.asarray(x, dtype=float)
        if self.x_prev is None:
            self.x_prev, self.dx_prev, self.t_prev = x.copy(), np.zeros_like(x), t
            return x.copy()
        dt = max(t - self.t_prev, 1e-3)
        self.t_prev = t
        has_x = ~np.isnan(x)
        both = has_x & ~np.isnan(self.x_prev)
        x0, x_prev0 = np.nan_to_num(x), np.nan_to_num(self.x_prev)

        dx = np.where(both, (x0 - x_prev0) / dt, 0.0)
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = np.where(both, a_d * dx + (1 - a_d) * self.dx_prev, 0.0)
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = np.where(both, a * x0 + (1 - a) * x_prev0, x) # NaN stays NaN

        self.x_prev = np.where(has_x, x_hat, np.nan)
        self.dx_prev = np.where(both, dx_hat, 0.0)
        return x_hat


## POSE ENGINE (built once)
class PoseEngine:
    '''
    Pose tracker and skeleton for one pose configuration.
    '''
    def __init__(self, config):
        pose = config['pose']
        self.skeleton_model, ModelClass, mode = setup_model_class_mode(pose['pose_model'], pose['mode'], config)
        self.pose_tracker = setup_pose_tracker(ModelClass, pose['det_frequency'], mode, False, pose['backend'], pose['device'])
        self._tracker_lock = threading.Lock()

        nodes = [node for _, _, node in RenderTree(self.skeleton_model) if node.id is not None]
        self.keypoints_ids = [node.id for node in nodes]
        self.keypoints_names = [node.name for node in nodes]
        self.keypoint_names = self.keypoints_names + [k for k in SHOULDER_NECK_HIP if k not in self.keypoints_names]

        self.lr_pairs = _lr_pairs(self)

        self.edges = []
        for node in nodes:
            if node.parent is not None and node.parent.name in self.keypoint_names and node.name in self.keypoint_names:
                self.edges.append([self.keypoint_names.index(node.parent.name), self.keypoint_names.index(node.name)])

        try:
            self.L_R_direction_idx = [self._kpt_id(n) for n in ['LBigToe', 'LHeel', 'RBigToe', 'RHeel']]
            self.has_toe_heel = True
        except ValueError:
            self.L_R_direction_idx = None
            self.has_toe_heel = False

    def _kpt_id(self, name):
        return self.keypoints_ids[self.keypoints_names.index(name)]

    def detect(self, frame_bgr, session=None):
        '''
        Detect persons, then apply the non-maximum suppression of process_fun
        (at person level, using only likely keypoints).
        When `session` is provided, its PoseTracker state is isolated per stream.
        '''
        with self._tracker_lock:
            if session is not None:
                if session.tracker_state is None:
                    self.pose_tracker.reset()
                else:
                    (self.pose_tracker.frame_cnt,
                     self.pose_tracker.next_id,
                     self.pose_tracker.bboxes_last_frame,
                     self.pose_tracker.track_ids_last_frame) = session.tracker_state
            keypoints, scores = self.pose_tracker(frame_bgr)
            if session is not None:
                session.tracker_state = (
                    self.pose_tracker.frame_cnt,
                    self.pose_tracker.next_id,
                    list(self.pose_tracker.bboxes_last_frame),
                    list(self.pose_tracker.track_ids_last_frame),
                )
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            mask_scores = np.mean(scores, axis=1) > 0.2
            likely_keypoints = np.where(mask_scores[:, np.newaxis, np.newaxis], keypoints, np.nan)
            likely_scores = np.where(mask_scores[:, np.newaxis], scores, np.nan)
            likely_bboxes = bbox_xyxy_compute(frame_bgr.shape, likely_keypoints, padding=0)
            score_likely_bboxes = np.nanmean(likely_scores, axis=1)
        valid_indices = np.where(~np.isnan(score_likely_bboxes))[0]
        if len(valid_indices) > 0:
            keep_valid = nms(likely_bboxes[valid_indices], score_likely_bboxes[valid_indices], nms_thr=0.45)
            keep = valid_indices[keep_valid]
        else:
            keep = np.array([], dtype=int)
        return likely_keypoints[keep], likely_scores[keep]


_engines = {}
_engines_lock = threading.Lock()

def get_engine(config):
    '''
    Return the pose engine for this config, building it on first call only.
    '''
    pose, angles = config['pose'], config['angles']
    key = (pose['pose_model'], pose['mode'], pose['backend'], pose['device'], pose['det_frequency'],
           tuple(angles['joint_angles']), tuple(angles['segment_angles']))
    with _engines_lock:
        if key not in _engines:
            logging.info(f"Loading pose model {pose['pose_model']} ({pose['mode']} mode).")
            _engines[key] = PoseEngine(config)
        return _engines[key]


def angle_names_of(config):
    '''
    Lowercase angle names from config, keeping only those defined in angle_dict.
    '''
    names = [a.lower() for a in config['angles']['joint_angles'] + config['angles']['segment_angles']]
    unknown = [n for n in names if n not in angle_dict]
    if unknown:
        logging.warning(f'Ignoring angles not defined in angle_dict: {unknown}.')
    return [n for n in names if n in angle_dict]


def meta(config):
    '''
    Static description of the output, sent once per client.
    '''
    engine = get_engine(config)
    return {'contract': CONTRACT_VERSION, 'keypoint_names': engine.keypoint_names,
            'edges': engine.edges, 'angle_names': angle_names_of(config)}


## SESSION (state of one stream: tracking memory and smoothing filters)
class FrameSession:
    '''
    State kept between the frames of one client. Use one FrameSession per stream.
    '''
    def __init__(self):
        self.tracker_state = None
        self.prev_keypoints = None
        self.pred_displacement = None
        self.frames_since_last_seen = None
        self.smoothers = {}
        self.lr_prev = {}  # slot -> keypoints of the previous frame, after the left/right fix

_default_session = FrameSession()


## HELPERS
def _num(value, ndigits=1):
    value = float(value)
    return None if np.isnan(value) else round(value, ndigits)

def _points(X, Y):
    return [None if (np.isnan(x) or np.isnan(y)) else [round(float(x), 1), round(float(y), 1)] for x, y in zip(X, Y)]

def _expire_smoothers(session, max_unseen_frames):
    '''
    Drop smoothing state for tracks unseen for at least max_unseen_frames,
    so a returning person does not inherit a previous person's filter
    (mirrors FrameSession handling in web_proto/src/engine.ts).
    '''
    if session.frames_since_last_seen is None:
        return
    for slot, unseen in enumerate(session.frames_since_last_seen):
        if unseen >= max_unseen_frames:
            session.smoothers.pop(slot, None)
            session.lr_prev.pop(slot, None)


def _track(engine, keypoints, scores, session, config, timestamp):
    '''
    Associate persons with the previous frame, as process_fun does with sports2d tracking.
    Empty frames still age the remembered tracks (and expire their smoothing
    state), matching the browser engine; otherwise a person who left the frame
    would keep their slot and filter forever.
    '''
    pose, rt = config['pose'], config.get('realtime', {})
    match_by = pose.get('match_by', 'keypoints')
    max_distance = 1 - pose.get('min_iou', 0.2) if match_by == 'bbox' else pose.get('max_distance', 250)
    max_unseen_frames = int(pose.get('max_unseen_time', 1.0) * rt.get('fps', 30))
    use_prediction = pose.get('predict_displacement', False)

    if len(keypoints) == 0:
        if session.prev_keypoints is not None:
            # Keep an int ndarray: sort_people_sports2d compares it against max_unseen_frames.
            if session.frames_since_last_seen is None:
                session.frames_since_last_seen = np.zeros(len(session.prev_keypoints), dtype=int)
            session.frames_since_last_seen = np.asarray(session.frames_since_last_seen) + 1
            _expire_smoothers(session, max_unseen_frames)
        return keypoints, scores

    if session.prev_keypoints is None:
        session.prev_keypoints = keypoints
        session.pred_displacement = np.zeros((len(keypoints), 2)) if use_prediction else None
    ret = sort_people_sports2d(session.prev_keypoints, keypoints, scores=scores, match_by=match_by,
                               pred_displacement=session.pred_displacement, max_dist=max_distance,
                               max_unseen_frames=max_unseen_frames, frames_since_last_seen=session.frames_since_last_seen)
    if use_prediction:
        session.prev_keypoints, keypoints, scores, session.frames_since_last_seen, session.pred_displacement = ret
    else:
        session.prev_keypoints, keypoints, scores, session.frames_since_last_seen = ret
    _expire_smoothers(session, max_unseen_frames)
    return keypoints, scores

# Only the arms: the swap also on legs and feet made ankles flip and errors persist for dozens of frames (bench).
# Each group is decided on its own, with the distance computed on the group's keypoints.
LR_GROUPS = (('Shoulder', 'Elbow', 'Wrist'),)


def _lr_pairs(engine):
    '''
    Left/right pairs of keypoints, as (left id, right id), grouped by LR_GROUPS. Ids are array indices.
    '''
    names, ids = engine.keypoints_names, engine.keypoints_ids
    groups = []
    for parts in LR_GROUPS:
        group = []
        for name in names:
            right = 'R' + name[1:]
            if name.startswith('L') and right in names and any(name.endswith(p) for p in parts):
                group.append((ids[names.index(name)], ids[names.index(right)]))
        groups.append(group)
    return [g for g in groups if g]


def _fix_left_right(kpts, scores, prev_kpts, groups, threshold):
    '''
    Per group, swap left and right keypoints when the swap brings them closer to the previous frame.
    The distance uses the group's keypoints above the likelihood threshold. Returns (kpts, scores).
    '''
    if prev_kpts is None:
        return kpts, scores
    for pairs in groups:
        members = [i for pair in pairs for i in pair]
        perm = np.arange(len(kpts))
        for a, b in pairs:
            perm[a], perm[b] = b, a
        def mean_distance(k, s):
            d = np.linalg.norm(k[members] - prev_kpts[members], axis=1)
            valid = (s[members] >= threshold) & ~np.isnan(d)
            return (d[valid].mean(), int(valid.sum())) if valid.any() else (np.nan, 0)
        d_keep, n_keep = mean_distance(kpts, scores)
        d_swap, n_swap = mean_distance(kpts[perm], scores[perm])
        ys = prev_kpts[:, 1][~np.isnan(prev_kpts[:, 1])]
        height = ys.max() - ys.min() if ys.size else 0.0
        if (min(n_keep, n_swap) >= LR_MIN_COMPARED and d_keep > LR_MIN_JUMP * height
                and d_swap < LR_SWAP_RATIO * d_keep):
            kpts, scores = kpts[perm], scores[perm]
    return kpts, scores


def _thresholded_person(person_kpts, person_scores, pose):
    '''
    Drop low-likelihood keypoints. The whole person is dropped if too few keypoints remain.
    '''
    thr = pose['keypoint_likelihood_threshold']
    person_X, person_Y = np.where(person_scores[:, np.newaxis] < thr, np.nan, person_kpts).T
    scores = np.where(person_scores < thr, np.nan, person_scores)
    good = scores[~np.isnan(scores)]
    enough_good_keypoints = len(good) >= len(scores) * pose['keypoint_number_threshold']
    average_is_enough = (np.nanmean(good) if len(good) > 0 else 0) >= pose['average_likelihood_threshold']
    if not enough_good_keypoints or not average_is_enough:
        person_X = np.full_like(person_X, np.nan)
        person_Y = np.full_like(person_Y, np.nan)
        scores = np.full_like(scores, np.nan)
    return person_X, person_Y, scores


## PER-FRAME INFERENCE
def process_frame(frame_bgr, config=None, session=None, timestamp=None):
    '''
    Run Sports2D on one BGR frame.

    INPUTS:
    - frame_bgr: np.array (H, W, 3), uint8, BGR (as read by OpenCV)
    - config: dict. Sports2D config. default_config() if None
    - session: FrameSession. Tracking and smoothing state of the stream. _default_session if None
    - timestamp: float, seconds. time.monotonic() if None. Used by the smoothing filter

    OUTPUTS:
    - dict following the frame contract (see module docstring)
    '''
    t_start = time.perf_counter()
    config = default_config() if config is None else config
    session = _default_session if session is None else session
    timestamp = time.monotonic() if timestamp is None else timestamp

    engine = get_engine(config)
    pose, base = config['pose'], config['base']
    smoothing = {**DEFAULT_SMOOTHING, **config.get('realtime', {}).get('smoothing', {})}
    angle_names = angle_names_of(config)
    visible_side = base['visible_side']
    if isinstance(visible_side, str):
        visible_side = [visible_side]

    keypoints, scores = engine.detect(frame_bgr, session=session)
    keypoints, scores = _track(engine, keypoints, scores, session, config, timestamp)

    persons = []
    with np.errstate(invalid='ignore', divide='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for person_idx in range(len(keypoints)):
            kpts, kpts_scores = keypoints[person_idx], scores[person_idx]
            if LR_FIX_ENABLED:
                kpts, kpts_scores = _fix_left_right(kpts, kpts_scores, session.lr_prev.get(person_idx),
                                                    engine.lr_pairs, pose['keypoint_likelihood_threshold'])
                session.lr_prev[person_idx] = kpts
            person_X, person_Y, person_scores = _thresholded_person(kpts, kpts_scores, pose)

            if smoothing['enabled']:
                if person_idx not in session.smoothers:
                    session.smoothers[person_idx] = OneEuroFilter(smoothing['min_cutoff'], smoothing['beta'], smoothing['d_cutoff'])
                xy = session.smoothers[person_idx](np.column_stack([person_X, person_Y]), timestamp)
                person_X, person_Y = xy[:, 0], xy[:, 1]

            # Add shoulder, neck and hip if not provided, as process_fun does
            kpt_names, kpt_ids = engine.keypoints_names.copy(), engine.keypoints_ids.copy()
            for kpt in SHOULDER_NECK_HIP:
                if kpt not in kpt_names:
                    person_X, person_Y, person_scores = add_shoulder_neck_hip_coords(kpt, person_X, person_Y, person_scores, kpt_ids, kpt_names)
                    kpt_names.append(kpt)
                    kpt_ids.append(len(person_X) - 1)

            side = visible_side[person_idx] if len(visible_side) > person_idx else 'auto'
            _, angles, side_frame = compute_angles_for_person(
                person_X, person_Y, side, engine.has_toe_heel,
                kpt_ids, kpt_names, angle_names, angle_dict,
                L_R_direction_idx=engine.L_R_direction_idx if engine.has_toe_heel else None)

            # Arrays are indexed by keypoint id, which can be more than the named keypoints:
            # keep only the named ones, in keypoint_names order.
            idx = np.array(kpt_ids, dtype=int)
            persons.append({
                'id': person_idx,
                'keypoints': _points(person_X[idx], person_Y[idx]),
                'scores': [_num(s, 3) for s in person_scores[idx]],
                'angles': {name: _num(a) for name, a in zip(angle_names, angles)},
                'visible_side': side_frame,
            })

    return {'contract': CONTRACT_VERSION,
            'frame_shape': [int(frame_bgr.shape[0]), int(frame_bgr.shape[1])],
            'processing_ms': round((time.perf_counter() - t_start) * 1000, 1),
            'persons': persons}
