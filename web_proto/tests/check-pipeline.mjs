// Micro-etapa 2.4: full per-frame contract in JS (engine.ts) vs Python process_frame, 12 frames.
import { buildSync } from 'esbuild';
import { readFileSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import path from 'node:path';
import * as ort from 'onnxruntime-node';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const out = path.join(root, 'tests/.build/engine.mjs');
buildSync({ entryPoints: [path.join(root, 'src/engine.ts')], bundle: true, format: 'esm', platform: 'node', outfile: out, logLevel: 'silent' });
const eng = await import(pathToFileURL(out).href);
const cfg = JSON.parse(readFileSync(path.join(root, 'browser/data/config.json'), 'utf8'));
const seq = JSON.parse(readFileSync(path.join(root, 'tests/fixtures/sequence.json'), 'utf8'));
const frames = readFileSync(path.join(root, 'tests/fixtures/frames.bin'));
const fb = seq.height * seq.width * 3;

const rt = { Tensor: ort.Tensor };
const detectorSession = await ort.InferenceSession.create(path.join(root, 'browser/models/yolox_tiny.onnx'));
const poseSession = await ort.InferenceSession.create(path.join(root, 'browser/models/rtmpose_s_halpe26.onnx'));
const engine = new eng.PoseEngine(cfg, { rt, detectorSession, poseSession });
const session = new eng.FrameSession();

const stats = { personsMismatch: 0, kptMax: 0, kptNullMismatch: 0, scoreMax: 0, angleMax: 0, externalAngleMax: 0, angleNullMismatch: 0, sideMismatch: 0, nCmpAngles: 0 };
const perFrame = [];
for (let f = 0; f < seq.n_frames; f++) {
  const img = { data: new Uint8Array(frames.buffer, frames.byteOffset + f * fb, fb), width: seq.width, height: seq.height };
  const got = await engine.processFrame(img, session, seq.timestamps[f]);
  const ref = seq.steps[f].result;
  if (got.persons.length !== ref.persons.length) stats.personsMismatch++;
  let fk = 0, fa = 0;
  got.persons.forEach((gp, p) => {
    const rp = ref.persons[p];
    if (!rp) return;
    if (gp.visible_side !== rp.visible_side) stats.sideMismatch++;
    const externalAngles = engine.anglesFromKeypoints(gp.keypoints, gp.visible_side).angles;
    for (const [name, refAngle] of Object.entries(gp.angles)) {
      const computed = externalAngles[name];
      if (refAngle !== null && computed !== null && computed !== undefined) {
        const d = Math.abs(computed - refAngle);
        stats.externalAngleMax = Math.max(stats.externalAngleMax, d);
      }
    }
    gp.keypoints.forEach((k, i) => {
      const r = rp.keypoints[i];
      if ((k === null) !== (r === null)) { stats.kptNullMismatch++; return; }
      if (k && r) { const d = Math.max(Math.abs(k[0] - r[0]), Math.abs(k[1] - r[1])); stats.kptMax = Math.max(stats.kptMax, d); fk = Math.max(fk, d); }
    });
    gp.scores.forEach((s, i) => { const r = rp.scores[i]; if (s !== null && r !== null) stats.scoreMax = Math.max(stats.scoreMax, Math.abs(s - r)); });
    for (const name of Object.keys(rp.angles)) {
      const g = gp.angles[name], r = rp.angles[name];
      if ((g === null) !== (r === null)) { stats.angleNullMismatch++; continue; }
      if (g !== null) { stats.nCmpAngles++; const d = Math.abs(g - r); stats.angleMax = Math.max(stats.angleMax, d); fa = Math.max(fa, d); }
    }
  });
  perFrame.push(`f${f}: kpt ${fk.toFixed(2)}px angle ${fa.toFixed(2)}deg`);
}
console.log(perFrame.join(' | '));
console.log({ ...stats, kptMax: +stats.kptMax.toFixed(3), scoreMax: +stats.scoreMax.toFixed(4), angleMax: +stats.angleMax.toFixed(3), externalAngleMax: +stats.externalAngleMax.toFixed(3) });
const ok = stats.personsMismatch === 0 && stats.kptNullMismatch === 0 && stats.angleNullMismatch === 0 && stats.sideMismatch === 0
  && stats.kptMax <= 1.0 && stats.scoreMax <= 0.1 && stats.angleMax <= 5.0 && stats.externalAngleMax <= 1.5;
console.log(ok ? 'PASS pipeline contract' : 'FAIL pipeline contract');
process.exitCode = ok ? 0 : 1;
