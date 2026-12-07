// Unit test for src/avatar.ts pure functions + GLB mesh matching against fullbody_muscles_skin.glb.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import path from 'node:path';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const outFile = path.join(root, 'tests/.build/avatar.mjs');
mkdirSync(path.dirname(outFile), { recursive: true });
execFileSync('npx', ['esbuild', path.join(root, 'src/avatar.ts'), '--bundle', '--format=esm', '--platform=node', '--external:three', `--outfile=${outFile}`]);
const { anglesToJointRotations, activationToColor, matchMuscleMeshes } = await import(pathToFileURL(outFile).href);

// 1. anglesToJointRotations
const rots = anglesToJointRotations({
  'right hip': 30,
  'left knee': 90,
  'right ankle': 90,
  'right shoulder': 45,
  'left elbow': 60,
  trunk: 10,
  'left hip': null,
});
assert.ok(Math.abs(rots.femur_r[2] - Math.PI / 6) < 1e-12);
assert.ok(Math.abs(rots.tibia_l[2] - (-Math.PI / 2)) < 1e-12);
assert.ok(Math.abs(rots.talus_r[2]) < 1e-12);
assert.ok(Math.abs(rots.humerus_r[2] - Math.PI / 4) < 1e-12);
assert.ok(Math.abs(rots.ulna_l[2] - Math.PI / 3) < 1e-12);
assert.ok(Math.abs(rots.torso[2] - (10 * Math.PI / 180)) < 1e-12);
assert.equal(rots.femur_l, undefined);

// 2. activationToColor
const c0 = activationToColor(0);
const c5 = activationToColor(0.5);
const c1 = activationToColor(1);
assert.ok(c0[0] < c5[0] && c5[0] <= c1[0]);
assert.ok(c1[0] === 1 && c1[1] < 0.2);
assert.deepEqual(activationToColor(-5), c0);
assert.deepEqual(activationToColor(99), c1);

// 3. matchMuscleMeshes: GLTFLoader sanitized underscore names + unsuffixed right-arm actuators (MyoSim 0.2.5)
const sanitizedSample = [
  'Acromial_part_of_left_deltoid_FJ1467M',
  'Acromial_part_of_right_deltoid_FJ1467',
  'Long_head_of_left_biceps_brachii_FJ1482M',
  'Long_head_of_right_biceps_brachii_FJ1482',
];
assert.deepEqual(matchMuscleMeshes('DELT1', sanitizedSample), ['Acromial_part_of_right_deltoid_FJ1467']);
assert.deepEqual(matchMuscleMeshes('DELT1_l', sanitizedSample), ['Acromial_part_of_left_deltoid_FJ1467M']);
assert.deepEqual(matchMuscleMeshes('BIClong', sanitizedSample), ['Long_head_of_right_biceps_brachii_FJ1482']);
assert.deepEqual(matchMuscleMeshes('BIClong_l', sanitizedSample), ['Long_head_of_left_biceps_brachii_FJ1482M']);

// 4. matchMuscleMeshes against real GLB mesh names (if downloaded)
const glbPath = path.join(root, 'browser/models/myosuite/fullbody_muscles_skin.glb');
if (existsSync(glbPath)) {
  const buf = readFileSync(glbPath);
  const jsonLen = buf.readUInt32LE(12);
  const gltf = JSON.parse(buf.subarray(20, 20 + jsonLen).toString('utf8'));
  const meshNames = gltf.meshes.map((m) => m.name);
  assert.equal(meshNames.length, 417, 'expected Skin + 416 muscles');
  for (const act of ['DELT1_r', 'BIClong_l', 'TRIlong_r', 'PECM1_r', 'rect_fem_r', 'vas_lat_l', 'glmax1_r']) {
    const matched = matchMuscleMeshes(act, meshNames);
    assert.ok(matched.length >= 1, `expected at least 1 mesh match for ${act}`);
  }
  console.log('avatar: ok (rotations, heatmap, 7/7 real GLB muscle families matched)');
} else {
  console.log('avatar: ok (rotations, heatmap; GLB not downloaded)');
}
