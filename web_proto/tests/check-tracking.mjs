// Micro-etapa 3: tracking options for weak PCs (single person, adaptive bbox, detector fallback),
// checked with a fake detector and a fake pose model. The defaults must stay rtmlib's behaviour.
import { buildSync } from 'esbuild';
import { fileURLToPath, pathToFileURL } from 'node:url';
import path from 'node:path';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const out = path.join(root, 'tests/.build/rtmlib.mjs');
buildSync({ entryPoints: [path.join(root, 'src/rtmlib.ts')], bundle: true, format: 'esm', platform: 'node', outfile: out, logLevel: 'silent' });
const rt = await import(pathToFileURL(out).href);

let failures = 0;
const check = (name, cond, extra = '') => { console.log(`${cond ? 'PASS' : 'FAIL'} ${name} ${extra}`); if (!cond) failures++; };
const near = (a, b, eps = 1e-9) => a.length === b.length && a.every((v, i) => Math.abs(v - b[i]) <= eps);

const img = { data: new Uint8Array(640 * 480 * 3), width: 640, height: 480 };
const A = [100, 100, 300, 400];

/** Six keypoints inside a box; with outlier, keypoint 5 is far away with a low score. */
function fakeKpts(b, score, outlier) {
  const [x1, y1, x2, y2] = b, w = x2 - x1, h = y2 - y1;
  const pts = [[0.2, 0.1], [0.8, 0.1], [0.5, 0.5], [0.3, 0.9], [0.7, 0.9], [0.5, 0.05]]
    .map(([u, v]) => [x1 + u * w, y1 + v * h]);
  const scores = pts.map(() => score);
  if (outlier) { pts[5] = [5000, 5000]; scores[5] = 0.1; }
  return { pts, scores };
}

function makeTracker(det, options = {}) {
  const log = { detectCalls: 0, poseBoxes: [] };
  const state = { boxes: [], score: 0.9, outlier: false };
  const detector = { detect: async () => { log.detectCalls += 1; return state.boxes.map((b) => [...b]); } };
  const pose = {
    estimate: async (_img, bboxes) => {
      log.poseBoxes.push(bboxes.map((b) => [...b]));
      const keypoints = [], scores = [];
      for (const b of bboxes) {
        const f = fakeKpts(b, state.score, state.outlier);
        keypoints.push(f.pts);
        scores.push(f.scores);
      }
      return { keypoints, scores };
    },
  };
  const tracker = new rt.PoseTracker(detector, pose, det, false);
  tracker.options = { ...rt.RTMLIB_TRACKING, ...options };
  return { tracker, log, state };
}

// 1. defaults: detector every 4 frames, next bbox = rtmlib pose_to_bbox (1.25) of all keypoints
{
  const { tracker, log, state } = makeTracker(4);
  state.boxes = [A];
  const r0 = await tracker.call(img);
  for (let f = 1; f < 5; f++) await tracker.call(img);
  check('defaults: detector runs at frames 0 and 4 only', log.detectCalls === 2, `calls=${log.detectCalls}`);
  check('defaults: pose box from all keypoints, margin 1.25',
    near(log.poseBoxes[1][0], rt.poseToBbox(r0.keypoints[0])), JSON.stringify(log.poseBoxes[1][0]));
}

// 2. adaptive: detector skipped while confident; box from valid keypoints only, 1.2 margin
{
  const { tracker, log, state } = makeTracker(15, { adaptive: true, margin: rt.ADAPTIVE_BBOX_MARGIN });
  state.boxes = [A];
  state.outlier = true;
  for (let f = 0; f < 6; f++) await tracker.call(img);
  const valid = fakeKpts(A, 0.9, true).pts.slice(0, 5);
  check('adaptive: detector only at frame 0 while confident', log.detectCalls === 1, `calls=${log.detectCalls}`);
  check('adaptive: box = valid keypoints with 1.2 margin (outlier excluded)',
    near(log.poseBoxes[1][0], rt.poseToBbox(valid, 1.2)), JSON.stringify(log.poseBoxes[1][0]));
  check('adaptive: outlier keypoint not in the box', log.poseBoxes[1][0][2] < 1000);
}

// 3. adaptive fallback: confidence drops at frame 2, detector runs at frame 3 (period is 15)
{
  const { tracker, log, state } = makeTracker(15, { adaptive: true, margin: rt.ADAPTIVE_BBOX_MARGIN });
  state.boxes = [A];
  await tracker.call(img);
  state.score = 0.9; await tracker.call(img);
  state.score = 0.2; await tracker.call(img);
  const callsAfterDrop = log.detectCalls;
  state.score = 0.9; await tracker.call(img);
  check('fallback: no detector on the frame where confidence drops', callsAfterDrop === 1, `calls=${callsAfterDrop}`);
  check('fallback: detector runs on the next frame', log.detectCalls === 2, `calls=${log.detectCalls}`);
}

// 4. person lost: detector finds nothing, no pose model call, detector again on the next frame
{
  const { tracker, log, state } = makeTracker(15, { adaptive: true, margin: rt.ADAPTIVE_BBOX_MARGIN });
  state.boxes = [];
  const r0 = await tracker.call(img);
  check('lost: no pose call when nothing is detected', log.poseBoxes.length === 0 && r0.keypoints.length === 0);
  state.boxes = [A];
  await tracker.call(img);
  check('lost: detector runs again on the next frame', log.detectCalls === 2, `calls=${log.detectCalls}`);
  check('lost: pose runs once the person is back', log.poseBoxes.length === 1);
}

// 5. single person: one detector box goes to pose; the main person keeps its identity over a bigger bystander
{
  const { tracker, log, state } = makeTracker(2, { singlePerson: true });
  const B = [560, 20, 620, 80];   // small, far from the centre
  state.boxes = [A, B];
  await tracker.call(img);
  check('single: only one box reaches the pose model', log.poseBoxes[0].length === 1, `boxes=${log.poseBoxes[0].length}`);
  check('single: first pick is the large, central person', near(log.poseBoxes[0][0], A));

  await tracker.call(img);            // frame 1: no detection, box from the keypoints of frame 0
  const A2 = [110, 110, 310, 410];    // same person, moved by 10 px
  const D = [0, 300, 300, 480];       // bigger bystander at the bottom left
  state.boxes = [D, A2];
  await tracker.call(img);            // frame 2: detection
  check('single: keeps the same person (overlap) over a bigger bystander',
    log.poseBoxes[2].length === 1 && near(log.poseBoxes[2][0], A2), JSON.stringify(log.poseBoxes[2]));
}

// 6. single person, nothing detected: pose model not called
{
  const { tracker, log, state } = makeTracker(2, { singlePerson: true });
  state.boxes = [];
  await tracker.call(img);
  check('single: no detection, no pose call', log.poseBoxes.length === 0);
}

// 7. reset: a new session detects on its first frame, even mid-period and at another resolution
{
  const { tracker, log, state } = makeTracker(15);
  const img2 = { data: new Uint8Array(480 * 360 * 3), width: 480, height: 360 };
  const B2 = [50, 40, 200, 300];
  state.boxes = [A];
  for (let f = 0; f < 3; f++) await tracker.call(img);   // detection at frame 0 only
  const before = log.detectCalls;
  tracker.reset();
  state.boxes = [B2];
  await tracker.call(img2);
  const lastPose = log.poseBoxes[log.poseBoxes.length - 1];
  check('reset: detector runs on the first frame after reset', log.detectCalls === before + 1, `calls=${log.detectCalls}`);
  check('reset: pose gets the new detection, not the cached box of the old resolution',
    lastPose.length === 1 && near(lastPose[0], B2), JSON.stringify(lastPose));
  check('reset: frame counter restarts at 1', tracker.frameCnt === 1, `frameCnt=${tracker.frameCnt}`);
}

// 8. singlePerson switched on between detections: the next frame (no detection) already sends one box
{
  const { tracker, log, state } = makeTracker(15);
  const B = [560, 20, 620, 80];        // small bystander listed first: position must not pick it
  state.boxes = [B, A];
  const r0 = await tracker.call(img);  // frame 0: both people, singlePerson off
  check('cache: frame 0 sends both people', log.poseBoxes[0].length === 2, `boxes=${log.poseBoxes[0].length}`);
  tracker.setOptions({ singlePerson: true });
  await tracker.call(img);             // frame 1: no detection, cached boxes
  const cached = log.poseBoxes[1];
  check('cache: frame 1 (no detection) sends one box', log.detectCalls === 1 && cached.length === 1,
    `calls=${log.detectCalls} boxes=${cached.length}`);
  check('cache: the one box is the main person (large, central)', near(cached[0], rt.poseToBbox(r0.keypoints[1])),
    JSON.stringify(cached[0]));
}

console.log(failures === 0 ? 'ALL TRACKING CHECKS PASSED' : `${failures} FAILED`);
process.exitCode = failures === 0 ? 0 : 1;
