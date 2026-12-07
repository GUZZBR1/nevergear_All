// Empty frames age the tracks (engine.ts track): a person back after more than max_unseen_time must not
// take the old slot or the old smoothing state. Runs the real engine.ts tracking, no models needed.
import { buildSync } from 'esbuild';
import { fileURLToPath, pathToFileURL } from 'node:url';
import path from 'node:path';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const out = path.join(root, 'tests/.build/engine.mjs');
buildSync({ entryPoints: [path.join(root, 'src/engine.ts')], bundle: true, format: 'esm', platform: 'node', outfile: out, logLevel: 'silent' });
const eng = await import(pathToFileURL(out).href);

let failures = 0;
const check = (name, cond, extra = '') => { console.log(`${cond ? 'PASS' : 'FAIL'} ${name} ${extra}`); if (!cond) failures++; };

const FPS = 10;
const cfg = {
  skeleton: { keypoint_names: [], edges: [], named_ids: [], named_names: [], shoulder_neck_hip: [], has_toe_heel: false, L_R_direction_idx: null },
  angle_dict: {}, angle_names: [], visible_side: ['auto'],
  pose: {
    pose_model: 'test', mode: 'test', det_frequency: 4, keypoint_likelihood_threshold: 0.3,
    average_likelihood_threshold: 0.5, keypoint_number_threshold: 0.5, match_by: 'keypoints', min_iou: 0.2,
    max_distance: 250, max_unseen_time: 1.0, predict_displacement: false,
  },
  models: { detector: { file: '', input_size: [], score_thr: 0.3 }, pose: { file: '', input_size: [] } },
  realtime: { fps: FPS, smoothing: { enabled: true, min_cutoff: 1, beta: 0, d_cutoff: 1 } },
};
// no session is run: the constructor only wraps the models
const engine = new eng.PoseEngine(cfg, { rt: {}, detectorSession: {}, poseSession: {} });
const maxUnseen = Math.trunc(cfg.pose.max_unseen_time * FPS);

const person = (x, y) => [[x, y], [x + 10, y], [x, y + 10]];
const scores = () => [[0.9, 0.9, 0.9]];
const emptyFrames = (session, n) => { for (let f = 0; f < n; f++) engine.track([], [], session); };

// 1. short gap (below max_unseen_time): the same person keeps slot 0 and its smoothing state
{
  const s = new eng.FrameSession();
  engine.track([person(100, 100)], scores(), s);
  s.smoothers.set(0, { apply: () => [] });
  emptyFrames(s, maxUnseen - 2);
  const out = engine.track([person(102, 100)], scores(), s);
  check('short gap: same person keeps slot 0', out.keypoints.length === 1 && out.keypoints[0][0][0] === 102,
    JSON.stringify(out.keypoints[0]?.[0]));
  check('short gap: smoothing state of slot 0 is kept', s.smoothers.has(0));
}

// 2. empty frames age the counter, and the output of an empty frame is empty
{
  const s = new eng.FrameSession();
  engine.track([person(100, 100)], scores(), s);
  const out = engine.track([], [], s);
  check('empty frame: no persons in the output', out.keypoints.length === 0 && out.scores.length === 0);
  check('empty frame: unseen counter advances', s.framesSinceLastSeen?.[0] === 1, `fsls=${s.framesSinceLastSeen}`);
}

// 3. long gap (more than max_unseen_time of empty frames): the returning person gets a new slot and no old state
{
  const s = new eng.FrameSession();
  engine.track([person(100, 100)], scores(), s);
  s.smoothers.set(0, { apply: () => [] });
  emptyFrames(s, maxUnseen + 1);
  check('long gap: track 0 is expired after max_unseen_time', s.framesSinceLastSeen?.[0] >= maxUnseen,
    `fsls=${s.framesSinceLastSeen}`);
  check('long gap: smoothing state of the expired slot is dropped', !s.smoothers.has(0));
  // same place, within max_distance: only the staleness rule keeps it from matching the old row
  const out = engine.track([person(100, 100)], scores(), s);
  check('long gap: returning person does not take slot 0',
    out.keypoints.length === 2 && out.keypoints[0].every((p) => Number.isNaN(p[0])),
    `slots=${out.keypoints.length}`);
  check('long gap: returning person is slot 1 (new id)', out.keypoints[1]?.[0][0] === 100);
  check('long gap: no smoothing state for the new slot yet', !s.smoothers.has(1));
}

console.log(failures === 0 ? 'ALL EMPTY-FRAME CHECKS PASSED' : `${failures} FAILED`);
process.exitCode = failures === 0 ? 0 : 1;
