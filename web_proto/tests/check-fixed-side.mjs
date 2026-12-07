// The UI side selector is an override that does not depend on track slots: a patient who returns after
// their track expired (new slot) must still get the selected side. Runs the real processFrame with a
// fake detector, no models needed.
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
    pose_model: 'test', mode: 'test', det_frequency: 1, keypoint_likelihood_threshold: 0.3,
    average_likelihood_threshold: 0.5, keypoint_number_threshold: 0.5, match_by: 'keypoints', min_iou: 0.2,
    max_distance: 250, max_unseen_time: 1.0, predict_displacement: false,
  },
  models: { detector: { file: '', input_size: [], score_thr: 0.3 }, pose: { file: '', input_size: [] } },
  realtime: { fps: FPS, smoothing: { enabled: false, min_cutoff: 1, beta: 0, d_cutoff: 1 } },
};
const img = { data: new Uint8Array(640 * 480 * 3), width: 640, height: 480 };
const maxUnseen = Math.trunc(cfg.pose.max_unseen_time * FPS);

const person = (x, y) => [[x, y], [x + 10, y], [x, y + 10]];
const scores = () => [[0.9, 0.9, 0.9]];

/** Engine whose detector returns the next queued frame (keypoints and scores per person). */
function makeEngine(options) {
  const engine = new eng.PoseEngine(cfg, { rt: {}, detectorSession: {}, poseSession: {} }, options);
  let next = { keypoints: [], scores: [] };
  engine.detect = async () => next;
  return { engine, setFrame: (kpts, sc) => { next = { keypoints: kpts, scores: sc }; } };
}

async function runGap(options) {
  const { engine, setFrame } = makeEngine(options);
  const s = new eng.FrameSession();
  setFrame([person(100, 100)], scores());
  await engine.processFrame(img, s, 0);
  setFrame([], []);
  for (let f = 1; f <= maxUnseen + 1; f++) await engine.processFrame(img, s, f / FPS);
  setFrame([person(100, 100)], scores());
  return engine.processFrame(img, s, (maxUnseen + 2) / FPS);
}

// 1. the returning patient (slot 1) gets the fixed side, not the automatic fallback
{
  const out = await runGap({ fixedSide: 'front' });
  const back = out.persons.find((x) => x.id === 1);
  check('fixed side: returning patient is a new slot (id 1)', back !== undefined, `persons=${out.persons.map((x) => x.id)}`);
  check('fixed side: returning patient uses the selected side',
    back?.visible_side === 'front', `visible_side=${back?.visible_side}`);
}

// 2. without an override the per-index config still applies (auto for slot 1 here)
{
  const out = await runGap({ fixedSide: null });
  const back = out.persons.find((x) => x.id === 1);
  check('no override: returning patient falls back to the config side',
    back?.visible_side === 'right', `visible_side=${back?.visible_side}`);
}

// 3. configure() sets and clears the override
{
  const { engine, setFrame } = makeEngine({});
  const s = new eng.FrameSession();
  setFrame([person(100, 100)], scores());
  engine.configure({ fixedSide: 'left' });
  const a = await engine.processFrame(img, s, 0);
  engine.configure({ fixedSide: null });
  const b = await engine.processFrame(img, s, 0.1);
  check('configure: override applies to the next frame', a.persons[0].visible_side === 'left',
    `visible_side=${a.persons[0].visible_side}`);
  check('configure: null clears the override', b.persons[0].visible_side === 'right',
    `visible_side=${b.persons[0].visible_side}`);
}

console.log(failures === 0 ? 'ALL FIXED-SIDE CHECKS PASSED' : `${failures} FAILED`);
process.exitCode = failures === 0 ? 0 : 1;
