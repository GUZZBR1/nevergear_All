// Known-response unit test for src/lift3d.ts (anthropometric 2D -> 3D monocular lifter).
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdirSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath, pathToFileURL } from 'node:url';
import path from 'node:path';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const outFile = path.join(root, 'tests/.build/lift3d.mjs');
mkdirSync(path.dirname(outFile), { recursive: true });
// Run esbuild's Node launcher directly: 'npx' is npx.cmd on Windows and spawnSync cannot find it without a shell.
const require = createRequire(import.meta.url);
execFileSync(process.execPath, [require.resolve('esbuild/bin/esbuild'), path.join(root, 'src/lift3d.ts'), '--bundle', '--format=esm', '--platform=node', `--outfile=${outFile}`]);
const { liftPose2Dto3D, estimatePxPerMeter } = await import(pathToFileURL(outFile).href);

// Synthetic 1.75 m person at 200 px/m:
// Trunk (Hip->Neck) lies in image plane (sets exact scale = 200 px/m);
// Right femur is tilted 60 deg out of plane (projected 2D length = L * cos(60) = 0.5 * L).
const H = 1.75;
const pxPerM = 200;
const trunkPx = 0.288 * H * pxPerM;
const hipW = 0.053 * H * pxPerM;
const femurM = 0.245 * H;
const theta = Math.PI / 3; // 60 deg out of plane
const femurProjPx = femurM * Math.cos(theta) * pxPerM;

const kp = new Array(22).fill(null);
kp[0] = [320, 240];                       // Hip
kp[13] = [320, 240 - trunkPx];            // Neck (vertical in plane)
kp[1] = [320 - hipW, 240];                // RHip (horizontal in plane)
kp[2] = [320 - hipW, 240 + femurProjPx];  // RKnee (foreshortened by cos(60))

assert.ok(Math.abs(estimatePxPerMeter(kp, H) - pxPerM) < 1e-9);
const p3 = liftPose2Dto3D(kp, H);
assert.deepEqual(p3[0], [0, 0, 0]);
const rHip = p3[1], rKnee = p3[2];
const dz = rKnee[2] - rHip[2];
const expectedDz = femurM * Math.sin(theta);
assert.ok(Math.abs(dz - expectedDz) < 1e-6, `dz=${dz}, expected=${expectedDz}`);
const len3d = Math.hypot(rKnee[0] - rHip[0], rKnee[1] - rHip[1], rKnee[2] - rHip[2]);
assert.ok(Math.abs(len3d - femurM) < 1e-6, `3D femur length=${len3d}, expected=${femurM}`);

// Negative Z continuity
const prevZ = new Array(22).fill(null);
prevZ[2] = -0.1;
const p3Neg = liftPose2Dto3D(kp, H, prevZ);
assert.ok(Math.abs((p3Neg[2][2] - p3Neg[1][2]) + expectedDz) < 1e-6);

console.log('lift3d: ok (exact out-of-plane depth recovery, 3D bone length preserved, Z sign continuity)');
