#!/usr/bin/env python
# -*- coding: utf-8 -*-
'''
    Quality and speed benchmark for the real-time pipeline (Sports2D/realtime.py, the reference of the
    browser port). It compares variants against a reference run on the same video:

    - reference: 'balanced' models, detection on every frame, no smoothing, full resolution
      (the closest thing to an offline Sports2D run available here; there is no ground truth)
    - variants: the real-time settings the browser exposes (model mode, detection frequency, capture size)

    Metrics per variant (against the reference):
    - detection rate: fraction of frames with a person
    - keypoint error: median and p95 distance in % of the reference person height
    - keypoint jitter: median frame-to-frame displacement (% of height); lower is steadier
    - peak speed ratio: peak wrist/ankle speed vs reference (impact peaks should be kept, ratio near 1)
    - angle error: median and p95 absolute difference in degrees over the shared angles
    - ms per frame on this machine (CPU, Python). It does not measure the browser.

    Run from the repository root:
        .venv/bin/python web_proto/bench/quality_bench.py [--frames 120] [--video Sports2D/Demo/demo.mp4]
'''

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))

from Sports2D.realtime import default_config, get_engine, process_frame, FrameSession, DEFAULT_SMOOTHING  # noqa: E402

TRACKED_KPTS = ['RWrist', 'LWrist', 'RAnkle', 'LAnkle']
SIDE = None  # set by --side: fixed visible side for every person (avoids the 'auto' sign flips)

# Variants: the settings the browser exposes, expressed for the Python engine.
#   mode: rtmlib mode; det: detector every N frames; size: (w, h) of the capture; smoothing: One Euro on/off
VARIANTS = {
    'ref_balanced_full': dict(mode='balanced', det=1, size=None, smoothing=None),
    'padrao_lightweight_640': dict(mode='lightweight', det=4, size=(640, 480), smoothing=(1.0, 0.01)),
    'fisio_lightweight_480_det15': dict(mode='lightweight', det=15, size=(480, 360), smoothing=(1.0, 0.01)),
    'lw640_det4_nosmooth': dict(mode='lightweight', det=4, size=(640, 480), smoothing=None),
    'lw640_det4_oe4_1.5': dict(mode='lightweight', det=4, size=(640, 480), smoothing=(4.0, 1.5)),
    'lw640_det4_oe2_0.5': dict(mode='lightweight', det=4, size=(640, 480), smoothing=(2.0, 0.5)),
    'balanced_640_det4': dict(mode='balanced', det=4, size=(640, 480), smoothing=(1.0, 0.01)),
    'g_mc0.5_b0.01': dict(mode='lightweight', det=4, size=(640, 480), smoothing=(0.5, 0.01)),
    'g_mc0.5_b0.5': dict(mode='lightweight', det=4, size=(640, 480), smoothing=(0.5, 0.5)),
    'g_mc0.5_b1.5': dict(mode='lightweight', det=4, size=(640, 480), smoothing=(0.5, 1.5)),
    'g_mc0.5_b3.0': dict(mode='lightweight', det=4, size=(640, 480), smoothing=(0.5, 3.0)),
    'g_mc1.0_b0.01': dict(mode='lightweight', det=4, size=(640, 480), smoothing=(1.0, 0.01)),
    'g_mc1.0_b0.5': dict(mode='lightweight', det=4, size=(640, 480), smoothing=(1.0, 0.5)),
    'g_mc1.0_b1.5': dict(mode='lightweight', det=4, size=(640, 480), smoothing=(1.0, 1.5)),
    'g_mc1.0_b3.0': dict(mode='lightweight', det=4, size=(640, 480), smoothing=(1.0, 3.0)),
    'g_mc2.0_b0.01': dict(mode='lightweight', det=4, size=(640, 480), smoothing=(2.0, 0.01)),
    'g_mc2.0_b0.5': dict(mode='lightweight', det=4, size=(640, 480), smoothing=(2.0, 0.5)),
    'g_mc2.0_b1.5': dict(mode='lightweight', det=4, size=(640, 480), smoothing=(2.0, 1.5)),
    'g_mc2.0_b3.0': dict(mode='lightweight', det=4, size=(640, 480), smoothing=(2.0, 3.0)),
    'lw960_det4_oe4_1.5': dict(mode='lightweight', det=4, size=(960, 720), smoothing=(4.0, 1.5)),
    'lw_full_det4_oe4_1.5': dict(mode='lightweight', det=4, size=None, smoothing=(4.0, 1.5)),
    'lw_full_det1_oe4_1.5': dict(mode='lightweight', det=1, size=None, smoothing=(4.0, 1.5)),
}


def make_config(v):
    cfg = copy.deepcopy(default_config())
    cfg['pose']['mode'] = v['mode']
    cfg['pose']['det_frequency'] = v['det']
    if v['smoothing'] is None:
        cfg.setdefault('realtime', {})['smoothing'] = {**DEFAULT_SMOOTHING, 'enabled': False}
    else:
        min_cutoff, beta = v['smoothing']
        cfg.setdefault('realtime', {})['smoothing'] = {**DEFAULT_SMOOTHING, 'enabled': True, 'min_cutoff': min_cutoff, 'beta': beta}
    if SIDE is not None:
        cfg['base']['visible_side'] = [SIDE]
    return cfg


def frames_of(video, n_frames, size):
    '''
    Yield (frame, crop_offset_x, crop_scale). The frame is centre-cropped to the target aspect and resized,
    as the browser capture does (app.ts). Keypoints go back to the original frame with (offset, scale).
    '''
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    count = 0
    while count < n_frames:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        offset, scale = 0.0, 1.0
        if size is not None:
            tw, th = size
            target_aspect = tw / th
            if w / h > target_aspect:
                cw = int(round(h * target_aspect))
                offset = (w - cw) / 2
                frame = frame[:, int(offset):int(offset) + cw]
            else:
                ch = int(round(w / target_aspect))
                top = int((h - ch) / 2)
                frame = frame[top:top + ch, :]
            scale = frame.shape[1] / tw
            frame = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_LINEAR)
        yield count, fps, frame, offset, scale
        count += 1
    cap.release()


def run_variant(name, v, video, n_frames, names):
    cfg = make_config(v)
    session = FrameSession()
    out = []  # per frame: None or dict(kpts (K,2) with NaN, angles dict)
    times = []
    for idx, fps, frame, offset, scale in frames_of(video, n_frames, v['size']):
        t0 = time.perf_counter()
        res = process_frame(frame, config=cfg, session=session, timestamp=idx / fps)
        times.append((time.perf_counter() - t0) * 1000)
        if not res['persons']:
            out.append(None)
            continue
        p = res['persons'][0]
        k = np.array([[np.nan, np.nan] if q is None else q for q in p['keypoints']], dtype=float)
        k[:, 0] = k[:, 0] * scale + offset
        k[:, 1] = k[:, 1] * scale
        out.append({'kpts': k, 'angles': p['angles']})
    return out, times


def person_height(k):
    ok = ~np.isnan(k[:, 0])
    return float(np.ptp(k[ok, 1])) if ok.sum() > 2 else np.nan


def compare(ref, var, names):
    n = len(ref)
    rates = {'detection_rate': sum(f is not None for f in var) / n}
    errs, jitter, peak_ref, peak_var, ang_err = [], [], {}, {}, []
    for i in range(n):
        r, q = ref[i], var[i]
        if r is None or q is None:
            continue
        h = person_height(r['kpts'])
        if not np.isfinite(h) or h <= 0:
            continue
        both = ~np.isnan(r['kpts'][:, 0]) & ~np.isnan(q['kpts'][:, 0])
        d = np.linalg.norm(r['kpts'][both] - q['kpts'][both], axis=1) / h * 100
        errs.extend(d.tolist())
        for a, b in r['angles'].items():
            c = q['angles'].get(a)
            if b is not None and c is not None:
                ang_err.append(abs((b - c + 180.0) % 360.0 - 180.0))  # circular difference: +179 vs -179 is 2 degrees
    # frame-to-frame motion and peak speed, on the frames where both have the same person
    # speed of each tracked keypoint per frame, in % of the reference person height (same scale for both)
    for side in TRACKED_KPTS:
        j = names.index(side)
        for seq, store in ((ref, peak_ref), (var, peak_var)):
            speeds = []
            for i in range(1, n):
                if seq[i - 1] is None or seq[i] is None or ref[i] is None:
                    continue
                h = person_height(ref[i]['kpts'])
                pa, pb = seq[i - 1]['kpts'][j], seq[i]['kpts'][j]
                if not np.isfinite(h) or h <= 0 or np.isnan(pa).any() or np.isnan(pb).any():
                    continue
                speeds.append(np.linalg.norm(pb - pa) / h * 100)
            store[side] = speeds
    jit_ref = [s for k in TRACKED_KPTS for s in peak_ref[k]]
    jit_var = [s for k in TRACKED_KPTS for s in peak_var[k]]
    peak_ratio = []
    for k in TRACKED_KPTS:
        if peak_ref[k] and peak_var[k]:
            peak_ratio.append(np.max(peak_var[k]) / np.max(peak_ref[k]))
    return {
        **rates,
        'kpt_err_median_pct': float(np.median(errs)) if errs else None,
        'kpt_err_p95_pct': float(np.percentile(errs, 95)) if errs else None,
        'jitter_median_pct': float(np.median(jit_var)) if jit_var else None,
        'jitter_ref_median_pct': float(np.median(jit_ref)) if jit_ref else None,
        'peak_speed_ratio_median': float(np.median(peak_ratio)) if peak_ratio else None,
        'angle_err_median_deg': float(np.median(ang_err)) if ang_err else None,
        'angle_err_p95_deg': float(np.percentile(ang_err, 95)) if ang_err else None,
    }


def fmt(x, nd=2):
    return '-' if x is None else f'{x:.{nd}f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', default=str(REPO / 'Sports2D' / 'Demo' / 'demo.mp4'))
    ap.add_argument('--frames', type=int, default=120)
    ap.add_argument('--out', default=None, help='optional JSON file with the results')
    ap.add_argument('--side', default=None, help='fixed visible_side (right, left, front, back); default auto')
    ap.add_argument('--only', default=None, help='comma-separated variant names (reference always runs)')
    args = ap.parse_args()
    global SIDE
    SIDE = args.side

    names = get_engine(make_config(VARIANTS['ref_balanced_full'])).keypoint_names

    selected = dict(VARIANTS)
    if args.only:
        keep = set(args.only.split(',')) | {'ref_balanced_full'}
        selected = {k: v for k, v in VARIANTS.items() if k in keep}

    results = {}
    ref_out = None
    for name, v in selected.items():
        print(f'running {name} ...', flush=True)
        out, times = run_variant(name, v, args.video, args.frames, names)
        if name == 'ref_balanced_full':
            ref_out = out
        results[name] = {'ms_per_frame_mean': float(np.mean(times)), 'ms_per_frame_p95': float(np.percentile(times, 95)), 'out': out}

    rows = []
    for name, r in results.items():
        if name == 'ref_balanced_full':
            metrics = compare(ref_out, ref_out, names)
        else:
            metrics = compare(ref_out, r['out'], names)
        rows.append((name, r['ms_per_frame_mean'], r['ms_per_frame_p95'], metrics))

    header = ('variant', 'ms', 'ms_p95', 'det%', 'err_med%', 'err_p95%', 'jit_var%', 'jit_ref%', 'peak_ratio', 'ang_med', 'ang_p95')
    print('\n' + ' | '.join(f'{h:>12}' for h in header))
    for name, ms, ms95, m in rows:
        vals = [name, fmt(ms, 1), fmt(ms95, 1), fmt(100 * m['detection_rate'], 1), fmt(m['kpt_err_median_pct']),
                fmt(m['kpt_err_p95_pct']), fmt(m['jitter_median_pct']), fmt(m['jitter_ref_median_pct']),
                fmt(m['peak_speed_ratio_median']), fmt(m['angle_err_median_deg']), fmt(m['angle_err_p95_deg'])]
        print(' | '.join(f'{v:>12}' for v in vals))

    if args.out:
        Path(args.out).write_text(json.dumps({name: {'ms_mean': ms, 'ms_p95': ms95, **m} for name, ms, ms95, m in rows}, indent=2))
        print(f'\nwritten {args.out}')


if __name__ == '__main__':
    main()
