# Metrics on H36M-17 root-relative predictions (REHAB pilot / full). GT in metres -> reported in mm / deg.
# Pred is aligned to GT per frame with a similarity transform (PA). No parameter is fit on the test set.
import glob, json, os, sys
import numpy as np
S = os.environ.get('REHAB_RESULTS', '/content/results/rehab_corrected')
JN = ['pelvis','RHip','RKnee','RAnkle','LHip','LKnee','LAnkle','Spine','Thorax','Neck','Head','LShoulder','LElbow','LWrist','RShoulder','RElbow','RWrist']
METHODS = ['mag_raw', 'mag_ref', 'mp']
def procrustes(P, G):
    mp, mg = P.mean(1, keepdims=True), G.mean(1, keepdims=True)
    X, Y = P - mp, G - mg
    U, Sv, Vt = np.linalg.svd(np.einsum('nji,njk->nik', X, Y))
    R = U @ Vt; d = np.linalg.det(R)
    Sd = Sv.copy(); Sd[:, 2] *= np.sign(d)
    Uf = U.copy(); Uf[:, :, 2] *= np.sign(d)[:, None]
    s = Sd.sum(1) / (X ** 2).sum((1, 2))
    return s[:, None, None] * X @ (Uf @ Vt) + mg
def unit(v): return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)
def trunk_frame(P):
    up = unit(P[:, 8] - P[:, 0])
    lat = P[:, 14] - P[:, 11]; lat = unit(lat - (lat * up).sum(-1, keepdims=True) * up)
    fwd = np.cross(lat, up)
    return up, lat, fwd
def shoulder_angles(P):
    """flexion (signed, + forward) and abduction (magnitude) of each shoulder, in the trunk frame; deg."""
    up, lat, fwd = trunk_frame(P); out = {}
    for side, (sh, el) in {'R': (14, 15), 'L': (11, 12)}.items():
        u = P[:, el] - P[:, sh]
        out[f'{side}_flex'] = np.degrees(np.arctan2((u * fwd).sum(-1), (u * up).sum(-1)))
        out[f'{side}_abd'] = np.degrees(np.arctan2(np.abs((u * lat).sum(-1)), (u * up).sum(-1)))
    return out
def trunk_axial(P):
    """signed rotation of the shoulder line relative to the pelvis line about the trunk axis; deg."""
    up = unit(P[:, 8] - P[:, 0])
    pl = P[:, 1] - P[:, 4]; sl = P[:, 14] - P[:, 11]
    pl = pl - (pl * up).sum(-1, keepdims=True) * up; sl = sl - (sl * up).sum(-1, keepdims=True) * up
    ang = np.arctan2((np.cross(pl, sl) * up).sum(-1), (pl * sl).sum(-1))
    return np.degrees(ang)
def angle_errors(Pa, G):
    out = {}
    a, b = shoulder_angles(Pa), shoulder_angles(G)
    for k in a: out[k] = np.abs(a[k] - b[k])
    d = np.abs(trunk_axial(Pa) - trunk_axial(G)); out['trunk_axial'] = np.minimum(d, 360 - d)
    ANG = {'R_elbow': (14, 15, 16), 'L_elbow': (11, 12, 13), 'R_knee': (1, 2, 3), 'L_knee': (4, 5, 6)}
    for k, (x, y, z) in ANG.items():
        def f(P):
            u, v = P[:, x] - P[:, y], P[:, z] - P[:, y]
            return np.degrees(np.arccos(np.clip((unit(u) * unit(v)).sum(-1), -1, 1)))
        out[k] = np.abs(f(Pa) - f(G))
    return out
def pct(x):
    x = np.asarray(x); x = x[np.isfinite(x)]
    if x.size == 0: return dict(mean=np.nan, p50=np.nan, p95=np.nan, p99=np.nan, n=0)
    return dict(mean=float(x.mean()), p50=float(np.percentile(x, 50)), p95=float(np.percentile(x, 95)), p99=float(np.percentile(x, 99)), n=int(x.size))
def evaluate(P, G, extra):
    Pa = procrustes(P, G)
    e = np.linalg.norm(Pa - G, axis=-1) * 1000             # (N,17) mm
    frame = e.mean(1)
    body_height = np.linalg.norm(G[:, 10] - G[:, 0], axis=-1)  # GT head-to-pelvis length, m
    frame_pct_height = frame / np.maximum(body_height * 1000, 1e-6) * 100
    return Pa, e, frame, frame_pct_height, angle_errors(Pa, G)
if __name__ == '__main__':
    rec_files = sorted(glob.glob(f'{S}/*.npz'))
    if not rec_files:
        raise FileNotFoundError(f'No per-recording NPZ files found in {S}')
    per_frame = {m: [] for m in METHODS}; per_height = {m: [] for m in METHODS}
    per_joint = {m: [[] for _ in JN] for m in METHODS}
    per_rec = []; ang_all = {m: {} for m in METHODS}; strata = {m: {} for m in METHODS}; per_ex = {m: {} for m in METHODS}
    refine_worse = []
    for f in rec_files:
        z = np.load(f); name = os.path.basename(f)[:-4]; ex = name.split('_')[0]
        G = z['gt3']; n = min(len(G), len(z['mag_raw']))
        G = G[:n]
        g2 = z['gt2'][:n]; rsc = z['rtm_sc'][:n]
        H, W = map(float, z['image_shape']) if 'image_shape' in z else (1080.0, 1920.0)
        outside = ((g2[..., 0] < 0) | (g2[..., 0] > W) | (g2[..., 1] < 0) | (g2[..., 1] > H))   # (N,17) GT 2D outside frame
        out_frame = outside.any(1)                                                      # any joint outside
        occl = (rsc < 0.3)                                                              # per-joint low detector score
        occl_frame = occl[:, [7, 8, 9, 10, 11, 12, 13, 14, 15, 16]].any(1)              # upper body low score
        speed = np.linalg.norm(np.diff(G[:, 16], axis=0, prepend=G[:1, 16]), axis=-1)   # right wrist speed
        fast = speed >= np.quantile(speed, 0.75)
        conf_low = rsc.mean(1) <= np.quantile(rsc.mean(1), 0.25)
        frame_err = {}
        for m in METHODS:
            P = z[m][:n].copy()
            if m == 'mp':   # MediaPipe world landmarks are metres, hip-centred: same as GT units
                vis = z['mp_vis'][:n]
                # The pipeline stores zero-filled landmarks for no-person frames; visibility remains
                # zero, so restore those frames to unknown before computing any metric.
                valid = np.nanmean(vis, axis=1) > 0.0
            else:
                # Require the same mean-score threshold used by PoseEngine before scoring a lifted frame.
                valid = np.nanmean(rsc, axis=1) > 0.2
            valid &= np.all(np.isfinite(P), axis=(1, 2))
            valid_ids = np.flatnonzero(valid)
            if not len(valid_ids):
                continue
            Pa, e, frame, frame_pct_height, ang = evaluate(P[valid_ids], G[valid_ids], None)
            frame_err[m] = frame
            per_frame[m].append(frame)
            per_height[m].append(frame_pct_height)
            for j in range(17): per_joint[m][j].append(e[:, j])
            valid_fast, valid_out, valid_occl = fast[valid_ids], out_frame[valid_ids], occl_frame[valid_ids]
            per_rec.append(dict(rec=name, ex=ex, method=m, n=int(len(valid_ids)),
                                 valid_fraction=float(len(valid_ids) / max(1, n)),
                                 validity_rule=('mean RTMPose score > 0.2' if m != 'mp' else 'mean MediaPipe visibility > 0'),
                                 **{f'pa_{k}': v for k, v in pct(frame).items()},
                                 pa_p50_percent_head_pelvis=float(np.median(frame_pct_height)),
                                 pa_p95_percent_head_pelvis=float(np.percentile(frame_pct_height, 95)),
                                 fast_p50=pct(frame[valid_fast])['p50'], out_frame_p50=pct(frame[valid_out])['p50'] if valid_out.any() else np.nan,
                                 occl_p50=pct(frame[valid_occl])['p50'] if valid_occl.any() else np.nan,
                                 offset=int(z['offset']), align_px=float(z['align_err_px'])))
            per_ex[m].setdefault(ex, []).append(frame)
            for k, v in ang.items(): ang_all[m].setdefault(k, []).append(v)
            strata[m].setdefault('fast', []).append(frame[valid_fast]); strata[m].setdefault('slow', []).append(frame[~valid_fast])
            strata[m].setdefault('out_of_frame', []).append(frame[valid_out]); strata[m].setdefault('in_frame', []).append(frame[~valid_out])
            strata[m].setdefault('low_score_upper', []).append(frame[valid_occl]); strata[m].setdefault('high_score', []).append(frame[~valid_occl])
        if 'mag_ref' in frame_err and 'mag_raw' in frame_err:
            d = frame_err['mag_ref'] - frame_err['mag_raw']
            refine_worse.append(dict(rec=name, ex=ex, n=int(len(d)), frac_worse=float((d > 0).mean()), median_delta_mm=float(np.median(d)), p95_delta_mm=float(np.percentile(d, 95)), p99_delta_mm=float(np.percentile(d, 99))))
    def row(vals): return pct(np.concatenate(vals)) if vals else pct([])
    R = {
        'metric': 'per-frame Procrustes-aligned MPJPE in millimetres',
        'temporal_alignment': 'per-recording integer frame offset selected using 2D GT pelvis-centred alignment; this is alignment-assisted evaluation, not online timing',
        'test_data_used_for_training': False,
        'overall': {}, 'per_joint': {}, 'per_exercise': {}, 'strata': {}, 'angles': {},
        'refinement_by_recording': refine_worse,
    }
    for m in METHODS:
        R['overall'][m] = {
            'pa_mpjpe_mm': row(per_frame[m]),
            'pa_mpjpe_percent_head_pelvis': row(per_height[m]),
        }
        R['per_joint'][m] = {JN[j]: row(per_joint[m][j]) for j in range(17)}
        R['per_exercise'][m] = {ex: row(v) for ex, v in sorted(per_ex[m].items())}
        R['strata'][m] = {k: row(v) for k, v in strata[m].items()}
        R['angles'][m] = {k: row(v) for k, v in ang_all[m].items()}
    json.dump(R, open(f'{S}/rehab_summary.json', 'w'), indent=1, default=float)
    json.dump(per_rec, open(f'{S}/rehab_per_recording.json', 'w'), indent=1, default=float)
    print('OVERALL PA-MPJPE (mm):')
    for m in METHODS:
        mm = R['overall'][m]['pa_mpjpe_mm']
        pct_h = R['overall'][m]['pa_mpjpe_percent_head_pelvis']
        print(' ', m, {k: round(v, 1) for k, v in mm.items() if k != 'n'},
              'head-pelvis%', round(pct_h['mean'], 1), 'n', mm['n'])
    worse = [r for r in refine_worse if r['median_delta_mm'] > 0]
    print('refinement worse (median delta>0) in', len(worse), 'of', len(refine_worse), 'recordings')
