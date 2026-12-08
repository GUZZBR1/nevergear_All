# REHAB24-6 end-to-end pilot on GPU: video -> RTMPose(COCO17) -> MotionAGFormer-XS (raw / bone-normalized) and MediaPipe Pose (heavy, VIDEO mode).
# GT: Motive 26 joints (3D, 30 fps) mapped to H36M-17. Frame alignment is checked with GT 2D only (no metric uses GT for selection).
import sys, os, glob, json, time, zipfile, subprocess, urllib.request
import numpy as np, cv2, torch, yaml, torch.nn as nn
from easydict import EasyDict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from projection import normalize_screen_coordinates
sys.path.insert(0, '/content')
from model.MotionAGFormer import MotionAGFormer
R = os.environ.get('REHAB_DATA_ROOT', '/content/data/rehab')
OUT = os.environ.get('REHAB_OUTPUT', '/content/results/rehab_corrected')
os.makedirs(OUT, exist_ok=True)
DEV = 'cuda'

# ---- MotionAGFormer-XS (same loading as lift_athletics.py) ----
import _codecs
def _np_scalar(*a): return np.core.multiarray.scalar(*a)
_np_scalar.__module__, _np_scalar.__name__, _np_scalar.__qualname__ = 'numpy.core.multiarray', 'scalar', 'scalar'
torch.serialization.add_safe_globals([np.dtype, _np_scalar, _codecs.encode] + [getattr(np.dtypes, n) for n in dir(np.dtypes) if n.endswith('DType')])
cfg = EasyDict(yaml.safe_load(open(os.environ.get('MAG_CONFIG', '/content/configs/h36m/MotionAGFormer-xsmall.yaml'))))
mag = MotionAGFormer(n_layers=cfg.n_layers, dim_in=cfg.dim_in, dim_feat=cfg.dim_feat, dim_rep=cfg.dim_rep, dim_out=cfg.dim_out,
    mlp_ratio=cfg.mlp_ratio, act_layer=nn.GELU, attn_drop=cfg.attn_drop, drop=cfg.drop, drop_path=cfg.drop_path,
    use_layer_scale=cfg.use_layer_scale, layer_scale_init_value=cfg.layer_scale_init_value, use_adaptive_fusion=cfg.use_adaptive_fusion,
    num_heads=cfg.num_heads, qkv_bias=cfg.qkv_bias, qkv_scale=cfg.qkv_scale, hierarchical=cfg.hierarchical, num_joints=cfg.num_joints,
    use_temporal_similarity=cfg.use_temporal_similarity, temporal_connection_len=cfg.temporal_connection_len, use_tcn=cfg.use_tcn,
    graph_only=cfg.graph_only, neighbour_num=cfg.neighbour_num, n_frames=cfg.n_frames)
ck = torch.load(os.environ.get('MAG_WEIGHTS', '/content/motionagformer-xs-h36m.pth.tr'), map_location='cpu', weights_only=True)
mag.load_state_dict({k[7:] if k.startswith('module.') else k: v for k, v in ck['model'].items()}, strict=True)
mag.eval().to(DEV); T = cfg.n_frames; PAD = T // 2

def lift(kp_norm, conf, timings=None):
    """kp_norm (N,17,2) normalized as MotionAGFormer expects, conf (N,17) -> root-relative 3D (N,17,3)."""
    x = np.concatenate([kp_norm, np.clip(conf, 0, 1)[..., None]], -1).astype(np.float32)
    t0 = time.perf_counter()
    xp = np.concatenate([np.repeat(x[:1], PAD, 0), x, np.repeat(x[-1:], PAD, 0)], 0)
    idx = np.arange(len(x))[:, None] + np.arange(T)[None]
    window_build_ms = []
    outs = []
    with torch.no_grad():
        for i in range(0, len(x), 512):
            t_batch = time.perf_counter()
            window = xp[idx[i:i+512]]
            if timings is not None:
                torch.cuda.synchronize()
                t_h2d = time.perf_counter()
                win = torch.from_numpy(window).to(DEV)
                torch.cuda.synchronize()
                timings.setdefault('motionagformer_h2d_ms', []).append((time.perf_counter()-t_h2d)*1000)
                t_forward = time.perf_counter()
                out = mag(win)
                torch.cuda.synchronize()
                timings.setdefault('motionagformer_forward_ms', []).append((time.perf_counter()-t_forward)*1000)
                t_d2h = time.perf_counter()
                outs.append(out.float().cpu().numpy()[:, PAD])
                timings.setdefault('motionagformer_d2h_ms', []).append((time.perf_counter()-t_d2h)*1000)
                window_build_ms.append((t_h2d-t_batch)*1000)
            else:
                win = torch.from_numpy(window).to(DEV)
                outs.append(mag(win).float().cpu().numpy()[:, PAD])
    if timings is not None:
        timings['motionagformer_window_build_ms'] = window_build_ms
        timings['motionagformer_total_s'] = time.perf_counter()-t0
    p = np.concatenate(outs); return p - p[:, :1]

# ---- joint mappings to H36M-17 ----
H36M_NAMES = ['pelvis','RHip','RKnee','RAnkle','LHip','LKnee','LAnkle','Spine','Thorax','Neck','Head','LShoulder','LElbow','LWrist','RShoulder','RElbow','RWrist']
def coco_to_h36m(k):  # k (...,17,D) COCO17 order
    pelvis = (k[..., 11, :] + k[..., 12, :]) / 2; thorax = (k[..., 5, :] + k[..., 6, :]) / 2
    head = (k[..., 0, :] + k[..., 1, :] + k[..., 2, :] + k[..., 3, :] + k[..., 4, :]) / 5
    neck = (thorax + head) / 2; spine = (pelvis + thorax) / 2
    return np.stack([pelvis, k[..., 12, :], k[..., 14, :], k[..., 16, :], k[..., 11, :], k[..., 13, :], k[..., 15, :],
                     spine, thorax, neck, head, k[..., 5, :], k[..., 7, :], k[..., 9, :], k[..., 6, :], k[..., 8, :], k[..., 10, :]], -2)
def mp_to_h36m(k):  # MediaPipe 33 order; eyes 2/5, ears 7/8
    pelvis = (k[..., 23, :] + k[..., 24, :]) / 2; thorax = (k[..., 11, :] + k[..., 12, :]) / 2
    head = (k[..., 0, :] + k[..., 2, :] + k[..., 5, :] + k[..., 7, :] + k[..., 8, :]) / 5
    neck = (thorax + head) / 2; spine = (pelvis + thorax) / 2
    return np.stack([pelvis, k[..., 24, :], k[..., 26, :], k[..., 28, :], k[..., 23, :], k[..., 25, :], k[..., 27, :],
                     spine, thorax, neck, head, k[..., 11, :], k[..., 13, :], k[..., 15, :], k[..., 12, :], k[..., 14, :], k[..., 16, :]], -2)
MOTIVE = {n: i for i, n in enumerate(l.split(':')[1].strip() for l in open(f'{R}/joints_names.txt') if ':' in l)}
def motive_to_h36m(k):  # k (...,26,D)
    g = lambda n: k[..., MOTIVE[n], :]
    pelvis = g('Hips')
    return np.stack([pelvis, g('RightUpLeg'), g('RightLeg'), g('RightFoot'), g('LeftUpLeg'), g('LeftLeg'), g('LeftFoot'),
                     g('Spine'), g('Spine1'), g('Neck'), g('Head'), g('LeftArm'), g('LeftForeArm'), g('LeftHand'),
                     g('RightArm'), g('RightForeArm'), g('RightHand')], -2)

def bone_normalize(P):
    """Geometric refinement: scale each bone to the recording's median length, keeping its direction. Walks the tree from the root."""
    parent = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 9, 8, 11, 12, 8, 14, 15]
    lens = np.zeros((16,))
    for j in range(1, 17):
        lens[j-1] = np.median(np.linalg.norm(P[:, j] - P[:, parent[j]], axis=-1))
    Q = np.zeros_like(P)
    for n in range(len(P)):
        Q[n, 0] = 0
        for j in range(1, 17):
            d = P[n, j] - P[n, parent[j]]; d = d / (np.linalg.norm(d) + 1e-9)
            Q[n, j] = Q[n, parent[j]] + d * lens[j-1]
    return Q

def procrustes(P, G):
    mp, mg = P.mean(1, keepdims=True), G.mean(1, keepdims=True)
    X, Y = P - mp, G - mg
    U, S, Vt = np.linalg.svd(np.einsum('nji,njk->nik', X, Y))
    R_ = U @ Vt; d = np.linalg.det(R_)
    Sd = S.copy(); Sd[:, 2] *= np.sign(d)
    Uf = U.copy(); Uf[:, :, 2] *= np.sign(d)[:, None]
    s = Sd.sum(1) / (X ** 2).sum((1, 2))
    return s[:, None, None] * X @ (Uf @ Vt) + mg

def read_video(path, timings=None, timing_key='video_decode_ms'):
    # streamed: one frame at a time (holding all 1080p frames needs >12 GB and got the VM OOM-killed)
    cap = cv2.VideoCapture(path)
    try:
        while True:
            t_read = time.perf_counter()
            ok, f = cap.read()
            if timings is not None:
                timings.setdefault(timing_key, []).append((time.perf_counter()-t_read)*1000)
            if not ok: break
            yield f
    finally:
        cap.release()

def run_mediapipe(frames, n_frames, fps, model_path, timings=None):
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    opts = vision.PoseLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=model_path),
                                        running_mode=vision.RunningMode.VIDEO, num_poses=1)
    out = np.full((n_frames, 33, 3), np.nan); vis = np.zeros((n_frames, 33))
    t_total = time.perf_counter()
    with vision.PoseLandmarker.create_from_options(opts) as lm:
        for i, f in enumerate(frames):
            t_pre = time.perf_counter()
            rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            if timings is not None:
                timings.setdefault('mediapipe_colorspace_ms', []).append((time.perf_counter()-t_pre)*1000)
            t_infer = time.perf_counter()
            res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(i * 1000 / fps))
            if timings is not None:
                timings.setdefault('mediapipe_inference_ms', []).append((time.perf_counter()-t_infer)*1000)
            if res.pose_world_landmarks:
                w = res.pose_world_landmarks[0]
                out[i] = np.array([[p.x, p.y, p.z] for p in w]); vis[i] = [p.visibility for p in w]
    if timings is not None:
        timings['mediapipe_total_s'] = time.perf_counter()-t_total
    return out, vis

def summarize_timings(timings):
    summary = {}
    for key, values in timings.items():
        if isinstance(values, list):
            a = np.asarray(values, dtype=float)
            summary[key] = {'count': int(len(a)), 'sum_ms': float(a.sum()),
                            'p50_ms': float(np.percentile(a, 50)),
                            'p95_ms': float(np.percentile(a, 95)),
                            'max_ms': float(a.max())}
        else:
            summary[key] = values
    return summary

if __name__ == '__main__':
    MP_MODEL = os.environ.get('MEDIAPIPE_MODEL', '/content/pose_landmarker_heavy.task')
    if not os.path.exists(MP_MODEL):
        urllib.request.urlretrieve('https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task', MP_MODEL)
    from rtmlib import Body
    body = Body(mode='balanced', backend='onnxruntime', device='cuda')
    profile_enabled = os.environ.get('REHAB_PROFILE', '0') == '1'
    rec_list = sys.argv[1].split(',') if len(sys.argv) > 1 else []
    for rec in rec_list:  # e.g. Ex1/PM_000
        ex, pm = rec.split('/')
        rec_t0 = time.perf_counter()
        timings = {} if profile_enabled else None
        gt3 = np.load(f'{R}/x/{ex}/{pm}-30fps.npy', allow_pickle=False)[..., :3]
        gt2 = np.load(f'{R}/x/{ex}/{pm}-c17-30fps.npy', allow_pickle=False)
        t0 = time.time()
        vpath = f'{R}/x/{ex}/{pm}-Camera17-30fps.mp4'
        rtm_kp, rtm_sc = [], []
        H_ = W_ = None
        for f in read_video(vpath, timings, 'rtmpose_video_read_ms' if timings is not None else ''):
            if H_ is None: H_, W_ = f.shape[:2]
            t_infer = time.perf_counter()
            kp, sc = body(f)  # kp (P,17,2) for detected persons
            if timings is not None:
                timings.setdefault('rtmpose_preprocess_inference_postprocess_ms', []).append((time.perf_counter()-t_infer)*1000)
            if len(kp) == 0: rtm_kp.append(np.full((17, 2), np.nan)); rtm_sc.append(np.zeros(17)); continue
            area = [(k[:, 0].max() - k[:, 0].min()) * (k[:, 1].max() - k[:, 1].min()) for k in kp]
            j = int(np.argmax(area)); rtm_kp.append(kp[j]); rtm_sc.append(sc[j])
        rtm_kp = np.array(rtm_kp); rtm_sc = np.array(rtm_sc)
        mp_kp, mp_vis = run_mediapipe(read_video(vpath, timings, 'mediapipe_video_read_ms' if timings is not None else ''),
                                      len(rtm_kp), 30.0, MP_MODEL, timings)
        n = min(len(rtm_kp), len(gt3))
        # alignment check with GT 2D only: best integer offset of RTMPose vs GT 2D pelvis-centred joints
        g2h = motive_to_h36m(gt2)[:, :, :2]; r2h = coco_to_h36m(np.nan_to_num(rtm_kp))
        best = (None, np.inf)
        for off in range(-6, 7):
            a = np.arange(max(0, -off), min(n, len(g2h)-max(0, off)))
            if len(a) < 50: continue
            e = np.nanmean(np.linalg.norm((r2h[a] - r2h[a][:, :1]) - (g2h[a+off] - g2h[a+off][:, :1]), axis=-1))
            if e < best[1]: best = (off, e)
        off = best[0]
        # kinematic chain for MotionAGFormer input: normalize pixels by video size
        # MotionAGFormer expects H36M-17 joint order: map COCO-17 (with scores) before normalising.
        kp_h36m = coco_to_h36m(np.concatenate([np.nan_to_num(rtm_kp), rtm_sc[..., None]], -1))  # (N,17,3): x, y, score
        norm = normalize_screen_coordinates(kp_h36m[..., :2], W_, H_)
        conf = np.nan_to_num(kp_h36m[..., 2])
        norm = np.nan_to_num(norm)
        raw = lift(norm.astype(np.float32), conf, timings)
        t_bone = time.perf_counter()
        refined = bone_normalize(raw)
        if timings is not None:
            timings['bone_normalize_s'] = time.perf_counter()-t_bone
        out = dict(
            mag_raw=raw, mag_ref=refined,
            mp=mp_to_h36m(np.nan_to_num(mp_kp)), mp_vis=mp_vis,
            rtm2d=r2h, rtm_sc=rtm_sc, gt3=motive_to_h36m(gt3), gt2=g2h,
            offset=np.array(best[0] if best[0] is not None else 0), align_err_px=np.array(best[1]),
            frames=np.array(len(rtm_kp)), n_gt=np.array(len(gt3)),
            image_shape=np.array([H_, W_]), fps=np.array(30.0),
            coord_normalization=np.array('motionagformer_width_normalized_v1'))
        if timings is not None:
            timings['record_total_s'] = time.perf_counter()-rec_t0
            out['timing_profile_json'] = np.array(json.dumps(summarize_timings(timings)))
        np.savez(f'{OUT}/{ex}_{pm.replace("/", "_")}.npz', **out)  # per-recording checkpoint
        print('done', rec, 'frames', len(rtm_kp), 'gt', len(gt3), 'offset', off, 'align_px', round(float(best[1]), 2), f'{time.time()-t0:.0f}s', flush=True)
