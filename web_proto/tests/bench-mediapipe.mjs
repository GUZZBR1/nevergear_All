// Measurement, not a pass/fail gate: MediaPipe Pose Landmarker vs RTMPose (the contract) on the 12 fixture frames.
// There is no ground truth here, so this measures agreement between the two, not accuracy.
// Needs the fixtures (python web_proto/export_fixtures.py) and the server: uvicorn web_proto.server:app --port 8000
import { chromium } from 'playwright-core';
import { copyFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const seq = JSON.parse(readFileSync(path.join(root, 'tests/fixtures/sequence.json'), 'utf8'));
mkdirSync(path.join(root, 'browser/.bench'), { recursive: true });
copyFileSync(path.join(root, 'tests/fixtures/frames.bin'), path.join(root, 'browser/.bench/frames.bin'));
// MediaPipe model, downloaded once (MediaPipe's public model storage)
const model = process.env.MP_MODEL ?? 'full', conf = Number(process.env.MP_CONF ?? 0.5);
const modelPath = path.join(root, `browser/models/pose_landmarker_${model}.task`);
if (!existsSync(modelPath)) {
  mkdirSync(path.dirname(modelPath), { recursive: true });
  const res = await fetch(`https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_${model}/float16/latest/pose_landmarker_${model}.task`);
  if (!res.ok) throw new Error(`model download: HTTP ${res.status}`);
  writeFileSync(modelPath, Buffer.from(await res.arrayBuffer()));
}

const browser = await chromium.launch({ headless: true });
const page = await browser.newPage();
const errors = [];
page.on('pageerror', (e) => errors.push(e.message));
await page.goto('http://127.0.0.1:8000/browser/bench-mediapipe.html');
await page.waitForFunction(() => typeof window.runBench === 'function', null, { timeout: 60000 });
const mp = await page.evaluate(([m, c]) => window.runBench({ model: m, conf: c }), [model, conf]);
console.log(`model=${model} conf=${conf}`);
await browser.close();
if (errors.length) console.log('page errors:', errors);

// Halpe26 index -> MediaPipe index (same body side in both)
const HALPE_TO_MP = { 0: 0, 5: 11, 6: 12, 7: 13, 8: 14, 9: 15, 10: 16, 11: 23, 12: 24, 13: 25, 14: 26, 15: 27, 16: 28, 20: 31, 21: 32, 24: 29, 25: 30 };
const NAMES = { 0: 'Nose', 5: 'LShoulder', 6: 'RShoulder', 7: 'LElbow', 8: 'RElbow', 9: 'LWrist', 10: 'RWrist', 11: 'LHip', 12: 'RHip', 13: 'LKnee', 14: 'RKnee', 15: 'LAnkle', 16: 'RAnkle', 20: 'LBigToe', 21: 'RBigToe', 24: 'LHeel', 25: 'RHeel' };
const PELVIS = 19; // Halpe "Hip" (pelvis centre), used to pick the RTMPose person that matches MediaPipe

const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const ang = (a, b, c) => {
  const u = [a[0] - b[0], a[1] - b[1]], v = [c[0] - b[0], c[1] - b[1]];
  return Math.acos(Math.max(-1, Math.min(1, (u[0] * v[0] + u[1] * v[1]) / (Math.hypot(...u) * Math.hypot(...v))))) * 180 / Math.PI;
};
const med = (xs) => {
  const s = [...xs].sort((a, b) => a - b);
  if (!s.length) return NaN;
  const mid = Math.floor(s.length / 2);
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
};
const p90 = (xs) => { const s = [...xs].sort((a, b) => a - b); return s.length ? s[Math.min(s.length - 1, Math.floor(0.9 * s.length))] : NaN; };

const perJoint = Object.fromEntries(Object.keys(HALPE_TO_MP).map((k) => [k, []]));
const knee = { R: [], L: [] };
let detectedFrames = 0, comparable = 0;
seq.steps.forEach((step, f) => {
  const persons = mp[f].persons;
  if (persons.length) detectedFrames++;
  // Pair each MediaPipe person with the nearest RTMPose person by pelvis; keep pairs closer than 120 px
  for (const mpp of persons) {
    const m = mpp.image;
    const hipMp = [(m[23][0] + m[24][0]) / 2, (m[23][1] + m[24][1]) / 2];
    let best = null, bestD = Infinity;
    step.raw_keypoints.forEach((kp, p) => { const d = dist(kp[PELVIS], hipMp); if (d < bestD) { bestD = d; best = p; } });
    if (best === null || bestD > 120) continue;
    comparable++;
    const rt = step.raw_keypoints[best];
    for (const [h, mi] of Object.entries(HALPE_TO_MP)) perJoint[h].push(dist(rt[+h], m[mi]));
    knee.R.push(Math.abs(ang(rt[12], rt[14], rt[16]) - ang(m[24], m[26], m[28])));
    knee.L.push(Math.abs(ang(rt[11], rt[13], rt[15]) - ang(m[23], m[25], m[27])));
  }
});

console.log(`frames: ${seq.steps.length}, frames with a MediaPipe person: ${detectedFrames}, person pairs compared: ${comparable}`);
console.log('joint          median px   p90 px');
for (const [h, xs] of Object.entries(perJoint)) {
  console.log(`${(NAMES[h] ?? h).padEnd(14)} ${med(xs).toFixed(1).padStart(8)} ${p90(xs).toFixed(1).padStart(10)}`);
}
console.log(`knee angle diff (deg)  R median ${med(knee.R).toFixed(1)} p90 ${p90(knee.R).toFixed(1)} | L median ${med(knee.L).toFixed(1)} p90 ${p90(knee.L).toFixed(1)}`);
mkdirSync(path.join(root, 'tests/.build'), { recursive: true });
writeFileSync(path.join(root, `tests/.build/mediapipe-${model}-${conf}.json`), JSON.stringify(mp));
