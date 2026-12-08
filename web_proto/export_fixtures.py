#!/usr/bin/env python
# -*- coding: utf-8 -*-
'''
    Export the data the browser port needs, and the Python reference used by the parity tests.

    Run from the repository root, with the project venv:
        .venv/bin/python web_proto/export_fixtures.py

    Writes:
    - web_proto/browser/data/config.json: skeleton, angle_dict, pose and realtime settings
    - web_proto/tests/fixtures/frames.bin: BGR uint8 frames (N, 480, 640, 3) from Demo/demo.mp4,
      the size the browser captures
    - web_proto/tests/fixtures/sequence.json: per frame, the raw detector boxes (on detection frames),
      the raw pose tracker output, and the process_frame output (the contract)
    - web_proto/tests/fixtures/oneeuro.json: One Euro filter inputs and outputs, with NaN gaps
    - web_proto/tests/fixtures/angles_on_rounded.json: Python angles recomputed on the rounded
      contract keypoints, used by check-angles.mjs to separate formula parity from rounding error
    - web_proto/tests/fixtures/fake_camera.y4m: 90 frames of the demo, used as a fake webcam in e2e tests

    Generated files are not committed (see .gitignore).
'''

import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from Pose2Sim.common import angle_dict  # noqa: E402
from Sports2D.process import compute_angles_for_person  # noqa: E402
from Sports2D.realtime import (default_config, get_engine, process_frame, FrameSession,  # noqa: E402
                               OneEuroFilter, SHOULDER_NECK_HIP, DEFAULT_SMOOTHING)

BROWSER_DATA = REPO / 'web_proto' / 'browser' / 'data'
FIXTURES = REPO / 'web_proto' / 'tests' / 'fixtures'
CAPTURE_W, CAPTURE_H = 640, 480
FIRST_FRAME, N_FRAMES = 60, 12


def nan_to_none(value):
    if isinstance(value, float) and np.isnan(value):
        return None
    if isinstance(value, np.ndarray):
        return [nan_to_none(v) for v in value.tolist()]
    if isinstance(value, list):
        return [nan_to_none(v) for v in value]
    return value


def export_config(config, engine):
    tree_nodes = engine.keypoints_names
    data = {
        'skeleton': {
            'keypoint_names': engine.keypoint_names,
            'edges': engine.edges,
            'named_ids': engine.keypoints_ids,       # tracker arrays are indexed by these ids
            'named_names': engine.keypoints_names,
            'shoulder_neck_hip': SHOULDER_NECK_HIP,
            'has_toe_heel': engine.has_toe_heel,
            'L_R_direction_idx': engine.L_R_direction_idx,
        },
        'angle_dict': {k: [v[0], v[1], v[2], v[3]] for k, v in angle_dict.items()},
        'angle_names': [a.lower() for a in config['angles']['joint_angles'] + config['angles']['segment_angles']],
        'pose': {k: config['pose'][k] for k in [
            'pose_model', 'mode', 'det_frequency', 'keypoint_likelihood_threshold',
            'average_likelihood_threshold', 'keypoint_number_threshold', 'match_by',
            'min_iou', 'max_distance', 'max_unseen_time', 'predict_displacement']},
        'visible_side': config['base']['visible_side'],
        'realtime': {'fps': config.get('realtime', {}).get('fps', 30), 'smoothing': DEFAULT_SMOOTHING},
        'models': {
            'detector': {'file': 'models/yolox_tiny.onnx', 'input_size': [416, 416], 'score_thr': 0.3,
                         'pad_value': 114, 'output': 'dets [1,N,5] = x1,y1,x2,y2,score (NMS inside the graph)'},
            'pose': {'file': 'models/rtmpose_s_halpe26.onnx', 'input_size': [192, 256],
                     'mean': [123.675, 116.28, 103.53], 'std': [58.395, 57.12, 57.375],
                     'simcc_split_ratio': 2.0, 'bbox_padding': 1.25},
        },
    }
    assert len(tree_nodes) == len(engine.keypoints_ids)
    (BROWSER_DATA / 'config.json').write_text(json.dumps(data, indent=1), encoding='utf-8')


def record_tracker(engine):
    '''
    Wrap the rtmlib PoseTracker and its detector to record their raw outputs for the current frame.
    '''
    tracker = engine.pose_tracker
    rec = {'det_boxes': None, 'raw_keypoints': None, 'raw_scores': None}
    original_det = tracker.det_model.__class__.__call__
    original_call = tracker.__class__.__call__

    def det_call(self_det, image):
        boxes = original_det(self_det, image)
        rec['det_boxes'] = np.asarray(boxes).tolist()
        return boxes

    def tracker_call(self_tracker, image):
        rec['det_boxes'] = None
        out = original_call(self_tracker, image)
        rec['raw_keypoints'], rec['raw_scores'] = out[0], out[1]
        return out

    tracker.det_model.__class__.__call__ = det_call
    tracker.__class__.__call__ = tracker_call
    return rec, (original_det, original_call)


def export_sequence(config, engine):
    cap = cv2.VideoCapture(str(REPO / 'Sports2D' / 'Demo' / 'demo.mp4'))
    cap.set(cv2.CAP_PROP_POS_FRAMES, FIRST_FRAME)
    frames = []
    for _ in range(N_FRAMES):
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError('demo.mp4 ended early')
        frames.append(cv2.resize(frame, (CAPTURE_W, CAPTURE_H)))
    # Same encoding the browser capture produces: uint8 BGR, row major
    np.ascontiguousarray(np.stack(frames)).tofile(FIXTURES / 'frames.bin')

    engine.pose_tracker.reset()
    rec, originals = record_tracker(engine)
    session = FrameSession()
    steps = []
    try:
        for i, frame in enumerate(frames):
            result = process_frame(frame, config, session, timestamp=i / 30.0)
            steps.append({'det_boxes': rec['det_boxes'],
                          'raw_keypoints': nan_to_none(rec['raw_keypoints']),
                          'raw_scores': nan_to_none(rec['raw_scores']),
                          'result': result})
    finally:
        engine.pose_tracker.det_model.__class__.__call__, engine.pose_tracker.__class__.__call__ = originals
    payload = {'height': CAPTURE_H, 'width': CAPTURE_W, 'n_frames': N_FRAMES,
               'timestamps': [i / 30.0 for i in range(N_FRAMES)], 'steps': steps}
    (FIXTURES / 'sequence.json').write_text(json.dumps(payload), encoding='utf-8')


def export_angles_on_rounded():
    '''
    Recompute the Python angles on the rounded contract keypoints of sequence.json.
    check-angles.mjs compares the JS port against them to isolate formula parity
    from the 0.1 px rounding of the contract.
    '''
    cfg = json.loads((BROWSER_DATA / 'config.json').read_text(encoding='utf-8'))
    seq = json.loads((FIXTURES / 'sequence.json').read_text(encoding='utf-8'))
    names = cfg['skeleton']['keypoint_names']
    ids = list(range(len(names)))
    pos = {name: i for i, name in enumerate(names)}
    feet = ['LBigToe', 'LHeel', 'RBigToe', 'RHeel']
    lr = [pos[n] for n in feet] if cfg['skeleton']['has_toe_heel'] and all(n in pos for n in feet) else None
    # The JS side indexes angles by cfg['angle_names'], so every name must be computed.
    # Fail loudly instead of filtering, which would silently misalign the two lists.
    missing = [n for n in cfg['angle_names'] if n not in angle_dict]
    if missing:
        raise SystemExit(f'angle_names missing from angle_dict: {missing}')
    angle_names = cfg['angle_names']

    out = []
    for step in seq['steps']:
        persons = []
        for person in step['result']['persons']:
            X = np.full(len(names), np.nan)
            Y = np.full(len(names), np.nan)
            for i, kpt in enumerate(person['keypoints'][:len(names)]):
                if kpt is not None:
                    X[i], Y[i] = kpt
            _, angles, side = compute_angles_for_person(
                X, Y, person['visible_side'], cfg['skeleton']['has_toe_heel'],
                ids, names, angle_names, angle_dict, L_R_direction_idx=lr)
            persons.append({'side': side,
                            'angles': [None if np.isnan(a) else float(a) for a in angles]})
        out.append(persons)
    (FIXTURES / 'angles_on_rounded.json').write_text(json.dumps(out), encoding='utf-8')


def export_fake_camera():
    '''
    Y4M file (YUV420) from the demo video, used as a fake webcam by the end-to-end browser test.
    '''
    cap = cv2.VideoCapture(str(REPO / 'Sports2D' / 'Demo' / 'demo.mp4'))
    cap.set(cv2.CAP_PROP_POS_FRAMES, FIRST_FRAME)
    with open(FIXTURES / 'fake_camera.y4m', 'wb') as f:
        f.write(f'YUV4MPEG2 W{CAPTURE_W} H{CAPTURE_H} F30:1 Ip A1:1 C420jpeg\n'.encode())
        for _ in range(90):
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.resize(frame, (CAPTURE_W, CAPTURE_H))
            f.write(b'FRAME\n')
            f.write(cv2.cvtColor(frame, cv2.COLOR_BGR2YUV_I420).tobytes())


def export_oneeuro():
    rng = np.random.default_rng(0)
    base = np.stack([100 + 50 * np.sin(np.arange(40) / 5.0), 200 + 30 * np.cos(np.arange(40) / 7.0)], axis=1)
    seq = base + rng.normal(0, 2, base.shape)
    seq = np.repeat(seq[:, None, :], 3, axis=1)           # (T, K=3, 2)
    seq[10:12, 1] = np.nan                                # a gap on keypoint 1
    seq[20, 2] = np.nan                                   # one missing frame on keypoint 2
    f = OneEuroFilter(min_cutoff=1.0, beta=0.01, d_cutoff=1.0)
    out = [f(seq[t], t / 30.0) for t in range(seq.shape[0])]
    payload = {'min_cutoff': 1.0, 'beta': 0.01, 'd_cutoff': 1.0,
               'timestamps': [t / 30.0 for t in range(seq.shape[0])],
               'inputs': nan_to_none(seq), 'outputs': nan_to_none(np.stack(out))}
    (FIXTURES / 'oneeuro.json').write_text(json.dumps(payload), encoding='utf-8')


def ensure_models():
    '''
    Copy the ONNX models from the rtmlib cache into browser/models/ if missing.

    The models are downloaded by rtmlib on first Python run (cache in
    ~/.cache/rtmlib/hub/checkpoints/). Copying them here keeps the manual
    `cp` step (and CI) from being a separate, easy-to-forget action.
    '''
    import shutil
    models_dir = BROWSER_DATA.parent / 'models'
    models_dir.mkdir(parents=True, exist_ok=True)
    cache_dirs = [Path.home() / '.cache' / 'rtmlib' / 'hub' / 'checkpoints']
    wanted = {
        'yolox_tiny.onnx': 'yolox_tiny_*.onnx',
        'rtmpose_s_halpe26.onnx': 'rtmpose-s_simcc-body7_pt-body7-halpe26_*.onnx',
    }
    for dest_name, pattern in wanted.items():
        dest = models_dir / dest_name
        if dest.is_file():
            continue
        src = next((p for d in cache_dirs for p in sorted(d.glob(pattern))), None)
        if src is None:
            raise FileNotFoundError(
                f'{dest_name} not found in {models_dir} nor in the rtmlib cache '
                f'({cache_dirs[0]}). Run the Python pipeline once to download the '
                'models, then re-run export_fixtures.py.')
        shutil.copy2(src, dest)
        print(f'copied model: {src} -> {dest}')


def export_lr_vectors(engine):
    '''
    Synthetic cases for the left/right fix: the Python decision (realtime._fix_left_right) is the expected output.
    Checked exactly by tests/check-left-right.mjs. Independent of the video, so the rule is covered even when
    the demo frames do not trigger a swap in a short window.
    '''
    from Sports2D.realtime import _fix_left_right, LR_MIN_JUMP
    rng = np.random.default_rng(0)
    K = max(engine.keypoints_ids) + 1
    thr = 0.3
    def enc(a):
        return [[None if np.isnan(x) else round(float(x), 6) for x in row] for row in np.asarray(a, dtype=float)]
    cases = []
    while len(cases) < 400:
        H = rng.uniform(200, 500)
        base = np.column_stack([rng.uniform(100, 540, K), rng.uniform(40, 40 + H, K)])
        prev = base.copy()
        prev[rng.random(K) < 0.03] = np.nan
        cur = base + rng.normal(0, rng.choice([2, 10, 40]) * H / 400, base.shape)
        if rng.random() < 0.6:  # a real swap of the left/right pairs
            for a, b in [pair for group in engine.lr_pairs for pair in group]:
                cur[[a, b]] = cur[[b, a]]
        if len(cases) % 2 == 1:  # borderline: the arms slide from their place to the swapped place
            t = rng.uniform(0.0, 1.0)
            cur = base.copy()
            for a, b in [pair for group in engine.lr_pairs for pair in group]:
                cur[a] = (1 - t) * base[a] + t * base[b]
                cur[b] = (1 - t) * base[b] + t * base[a]
        cur[rng.random(K) < 0.02] = np.nan
        scores = rng.uniform(0.0, 1.0, K)
        scores[rng.random(K) < 0.1] = np.nan
        exp_k, exp_s = _fix_left_right(cur.copy(), scores.copy(), prev, engine.lr_pairs, thr)
        swapped = not np.array_equal(np.nan_to_num(exp_k, nan=-1), np.nan_to_num(cur, nan=-1))
        cases.append({'prev': enc(prev), 'kpts': enc(cur), 'scores': [None if np.isnan(v) else round(float(v), 6) for v in scores],
                      'expected_kpts': enc(exp_k),
                      'expected_scores': [None if np.isnan(v) else round(float(v), 6) for v in exp_s], 'swapped': bool(swapped)})
    payload = {'threshold': thr, 'min_jump': LR_MIN_JUMP, 'n_keypoints': K,
               'skeleton_names': engine.keypoints_names, 'skeleton_ids': engine.keypoints_ids,
               'groups': [[[int(a), int(b)] for a, b in g] for g in engine.lr_pairs], 'cases': cases}
    (FIXTURES / 'lr_vectors.json').write_text(json.dumps(payload))
    print('lr vectors:', len(cases), 'cases,', sum(c['swapped'] for c in cases), 'swapped')


def main():
    BROWSER_DATA.mkdir(parents=True, exist_ok=True)
    FIXTURES.mkdir(parents=True, exist_ok=True)
    config = default_config()
    # The browser runs onnxruntime. Pose2Sim's 'auto' backend picks OpenVINO on CPU, whose numerics depend on the
    # runner CPU and made the reference drift between CI runs. Pin the reference to the same runtime family.
    config['pose']['backend'] = 'onnxruntime'
    config['pose']['device'] = 'cpu'
    engine = get_engine(config)  # downloads the models into the rtmlib cache on first run
    ensure_models()
    export_config(config, engine)
    export_sequence(config, engine)
    export_angles_on_rounded()
    export_oneeuro()
    export_fake_camera()
    export_lr_vectors(engine)
    print('exported:', BROWSER_DATA / 'config.json', FIXTURES / 'frames.bin', FIXTURES / 'sequence.json',
          FIXTURES / 'angles_on_rounded.json', FIXTURES / 'oneeuro.json')


if __name__ == '__main__':
    main()
