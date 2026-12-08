// Micro-etapa 2.1: detector + pose tracker in JS (onnxruntime-node) vs rtmlib in Python, same frames.
import { buildSync } from 'esbuild';
import { readFileSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import path from 'node:path';
import * as ort from 'onnxruntime-node';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const out = path.join(root, 'tests/.build/rtmlib.mjs');
buildSync({ entryPoints: [path.join(root, 'src/rtmlib.ts')], bundle: true, format: 'esm', platform: 'node', outfile: out, logLevel: 'silent' });
const rt = await import(pathToFileURL(out).href);

const fx = path.join(root, 'tests/fixtures');
const seq = JSON.parse(readFileSync(path.join(fx, 'sequence.json'), 'utf8'));
const frames = readFileSync(path.join(fx, 'frames.bin'));
const frameBytes = seq.height * seq.width * 3;

const detSession = await ort.InferenceSession.create(path.join(root, 'browser/models/yolox_tiny.onnx'));
const poseSession = await ort.InferenceSession.create(path.join(root, 'browser/models/rtmpose_s_halpe26.onnx'));
const runtime = { Tensor: ort.Tensor };
const tracker = new rt.PoseTracker(rt.createDetector(detSession, runtime), rt.createPoseModel(poseSession, runtime), 4, false);

let maxBox = 0, maxKpt = 0, maxScore = 0, nBoxFrames = 0, failedFrames = [];
for (let i = 0; i < seq.n_frames; i++) {
  const data = new Uint8Array(frames.buffer, frames.byteOffset + i * frameBytes, frameBytes);
  const img = { data, width: seq.width, height: seq.height };
  const { keypoints, scores } = await tracker.call(img);
  const ref = seq.steps[i];
  if (ref.det_boxes !== null) {
    nBoxFrames++;
    // detector boxes: compare the raw detector output by re-running it
    const boxes = await tracker.detector.detect(img);
    const refBoxes = ref.det_boxes;
    if (boxes.length !== refBoxes.length) failedFrames.push(`frame ${i}: ${boxes.length} boxes vs ${refBoxes.length}`);
    boxes.forEach((b, j) => refBoxes[j] && b.forEach((v, k) => { maxBox = Math.max(maxBox, Math.abs(v - refBoxes[j][k])); }));
  }
  if (keypoints.length !== ref.raw_keypoints.length) failedFrames.push(`frame ${i}: ${keypoints.length} persons vs ${ref.raw_keypoints.length}`);
  keypoints.forEach((kp, p) => kp.forEach(([x, y], k) => {
    const [rx, ry] = ref.raw_keypoints[p][k];
    maxKpt = Math.max(maxKpt, Math.abs(x - rx), Math.abs(y - ry));
  }));
  scores.forEach((sc, p) => sc.forEach((s, k) => { maxScore = Math.max(maxScore, Math.abs(s - ref.raw_scores[p][k])); }));
  console.log(`frame ${i}: det=${ref.det_boxes !== null} persons=${keypoints.length} kpt_max_so_far=${maxKpt.toFixed(3)}px`);
}
console.log({ maxBoxDiffPx: maxBox.toFixed(3), maxKeypointDiffPx: maxKpt.toFixed(3), maxScoreDiff: maxScore.toFixed(4), detFrames: nBoxFrames, failedFrames });
// tolerances: the detector box is compared in px. ONNX Runtime CPU kernels differ by OS: measured maxBoxDiffPx 0.231 on
// ubuntu-latest and 1.044 on windows-latest, so the box gate allows 2 px. Keypoints are reported only, not gated.
const ok = failedFrames.length === 0 && maxBox <= 2;
console.log(ok ? 'PASS detector+tracker' : 'FAIL detector+tracker');
process.exitCode = ok ? 0 : 1;
