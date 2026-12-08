// Unit tests for causal 2D->3D ONNX lifter runtime (web_proto/src/lifterOnnx.ts).
// Verifies Halpe26 <-> H36M-17 mapping, strictly causal windowing (no future-frame leakage),
// and preservation of Halpe26 foot landmarks (Heel, BigToe, SmallToe).

import assert from 'node:assert/strict';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import esbuild from 'esbuild';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '..');

const bundled = await esbuild.build({
  entryPoints: [path.join(ROOT, 'src/lifterOnnx.ts')],
  bundle: true,
  format: 'esm',
  write: false,
});
const { CausalWindowBuffer, sports2DToH36MFrame, h36MToSports2D3D } = await import(
  'data:text/javascript;base64,' + Buffer.from(bundled.outputFiles[0].text).toString('base64')
);

// 1. Causal window buffer: warmup padding + strict causality (no future leakage)
{
  const buf = new CausalWindowBuffer(27, 3);
  const f0 = new Float32Array(17 * 3).fill(1);
  const f1 = new Float32Array(17 * 3).fill(2);

  const w0 = buf.push(f0);
  assert.equal(w0.length, 27 * 17 * 3);
  // All 27 slots padded with f0 on frame 0
  assert.equal(w0[0], 1);
  assert.equal(w0[26 * 17 * 3], 1);

  const w1 = buf.push(f1);
  // First 26 slots are f0, last slot (index 26) is f1
  assert.equal(w1[0], 1);
  assert.equal(w1[25 * 17 * 3], 1);
  assert.equal(w1[26 * 17 * 3], 2);

  // Pushing 30 more frames shifts out f0 completely
  for (let i = 0; i < 30; i++) buf.push(new Float32Array(17 * 3).fill(i + 10));
  const wLast = buf.push(new Float32Array(17 * 3).fill(99));
  assert.equal(wLast[26 * 17 * 3], 99);
  assert.equal(wLast[0], 14); // 30 + 1 - 27 + 10 = 14
}

// 2. Sports2D -> H36M-17 normalization + Spine midpoint synthesis
{
  const kpts = new Array(22).fill(null);
  kpts[0] = [320, 300];  // Hip -> (0, 60/320)
  kpts[13] = [320, 180]; // Neck -> (0, -60/320)
  const scores = new Array(22).fill(0.9);
  const frame = sports2DToH36MFrame(kpts, scores, 640, 480, 3);
  // Spine (H36M idx 7) should be midpoint of Hip and Neck = (320, 240) -> (0, 0)
  assert(Math.abs(frame[7 * 3]) < 1e-6, 'Spine x normalized to 0');
  assert(Math.abs(frame[7 * 3 + 1]) < 1e-6, 'Spine y normalized to 0');
  assert(Math.abs(frame[7 * 3 + 2] - 0.9) < 1e-6, 'Spine score preserved');
}

// 3. H36M-17 3D -> Sports2D 22 3D preserves Halpe26 foot landmarks
{
  const h36m = new Float32Array(17 * 3);
  // Set RAnkle (H36M idx 3) to (0.1, 0.8, 0.2) in Y-down -> (0.1, -0.8, 0.2) in Y-up
  h36m[3 * 3] = 0.1; h36m[3 * 3 + 1] = 0.8; h36m[3 * 3 + 2] = 0.2;
  const kpts2d = new Array(22).fill(null);
  kpts2d[0] = [320, 200];  // Hip
  kpts2d[13] = [320, 100]; // Neck (gives valid pxPerM)
  kpts2d[3] = [300, 400];  // RAnkle
  kpts2d[4] = [330, 410];  // RBigToe
  kpts2d[6] = [290, 410];  // RHeel

  const out3d = h36MToSports2D3D(h36m, kpts2d, 1.75);
  assert(out3d[3] !== null, 'RAnkle mapped');
  assert(Math.abs(out3d[3][1] - (-0.8)) < 1e-6, 'Y flipped to Y-up');
  assert(out3d[4] !== null && out3d[6] !== null, 'Halpe26 RBigToe and RHeel preserved in 3D');
  assert(out3d[4][0] > out3d[3][0], 'RBigToe offset preserved relative to RAnkle');
}

console.log('lifterOnnx: ok (causal window, Halpe26<->H36M-17, foot landmarks preserved)');
