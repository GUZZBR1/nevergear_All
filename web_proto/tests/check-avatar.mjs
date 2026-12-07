// Unit test for src/avatar.ts pure functions + GLB mesh matching against fullbody_muscles_skin.glb.
import assert from 'node:assert/strict';
import { buildSync } from 'esbuild';
import { existsSync, mkdirSync, readFileSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import path from 'node:path';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const outFile = path.join(root, 'tests/.build/avatar.mjs');
mkdirSync(path.dirname(outFile), { recursive: true });
buildSync({ entryPoints: [path.join(root, 'src/avatar.ts')], bundle: true, format: 'esm', platform: 'node', external: ['three'], outfile: outFile, logLevel: 'silent' });
const { anglesToJointRotations, activationToColor, matchMuscleMeshes, classifyMuscleRegion } = await import(pathToFileURL(outFile).href);

// 1. anglesToJointRotations (Sports2D: ankle 0 = neutral, trunk 90 = upright)
const rots = anglesToJointRotations({
  'right hip': 30,
  'left knee': 90,
  'right ankle': 0,
  'right shoulder': 45,
  'left elbow': 60,
  trunk: 90,
  'left hip': null,
});
assert.ok(Math.abs(rots.femur_r[1] - Math.PI / 6) < 1e-12);
assert.ok(Math.abs(rots.tibia_l[1] - (-Math.PI / 2)) < 1e-12);
assert.ok(Math.abs(rots.talus_r[1]) < 1e-12);
assert.ok(Math.abs(rots.humerus_r[1] - Math.PI / 4) < 1e-12);
assert.ok(Math.abs(rots.ulna_l[1] - Math.PI / 3) < 1e-12);
assert.ok(Math.abs(rots.torso[1]) < 1e-12);
assert.equal(rots.femur_l, undefined);
const rots2 = anglesToJointRotations({ 'left ankle': 20, trunk: 100 });
assert.ok(Math.abs(rots2.talus_l[1] - (20 * Math.PI / 180)) < 1e-12);
assert.ok(Math.abs(rots2.torso[1] - (10 * Math.PI / 180)) < 1e-12);
// Forward lean (trunk < 90) must give a negative torso angle: rotation about +Y leans the upper body backward.
const rots3 = anglesToJointRotations({ trunk: 80 });
assert.ok(Math.abs(rots3.torso[1] - (-10 * Math.PI / 180)) < 1e-12);

// 2. activationToColor
const c0 = activationToColor(0);
const c5 = activationToColor(0.5);
const c1 = activationToColor(1);
assert.ok(c0[0] < c5[0] && c5[0] <= c1[0]);
assert.ok(c1[0] === 1 && c1[1] < 0.2);
assert.deepEqual(activationToColor(-5), c0);
assert.deepEqual(activationToColor(99), c1);

// 3. matchMuscleMeshes through a real GLTFLoader.parse() scene (sanitized names + userData.name)
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
globalThis.ProgressEvent ??= Event;

const miniGltf = {
  asset: { version: '2.0' },
  scene: 0,
  scenes: [{ nodes: [0, 1, 2, 3] }],
  nodes: [
    { name: 'Acromial part of left deltoid [FJ1467M]', mesh: 0 },
    { name: 'Acromial part of right deltoid [FJ1467]', mesh: 0 },
    { name: 'Long head of left biceps brachii [FJ1482M]', mesh: 0 },
    { name: 'Long head of right biceps brachii [FJ1482]', mesh: 0 },
  ],
  meshes: [{ primitives: [{ attributes: { POSITION: 0 } }] }],
  buffers: [{ uri: 'data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAA', byteLength: 36 }],
  bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: 36 }],
  accessors: [{ bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [0, 0, 0], max: [1, 1, 0] }],
};

const parsed = await new Promise((resolve, reject) => {
  new GLTFLoader().parse(JSON.stringify(miniGltf), '', resolve, reject);
});
const loaderMeshNames = [];
parsed.scene.traverse((obj) => {
  if (obj.isMesh) loaderMeshNames.push(obj.userData?.name || obj.name);
});
assert.equal(loaderMeshNames.length, 4);
assert.deepEqual(matchMuscleMeshes('DELT1', loaderMeshNames), ['Acromial part of right deltoid [FJ1467]']);
assert.deepEqual(matchMuscleMeshes('DELT1_l', loaderMeshNames), ['Acromial part of left deltoid [FJ1467M]']);
assert.deepEqual(matchMuscleMeshes('BIClong', loaderMeshNames), ['Long head of right biceps brachii [FJ1482]']);
assert.deepEqual(matchMuscleMeshes('BIClong_l', loaderMeshNames), ['Long head of left biceps brachii [FJ1482M]']);

// 3b. classifyMuscleRegion
assert.equal(classifyMuscleRegion('Acromial part of right deltoid [FJ1467]'), 'upper');
assert.equal(classifyMuscleRegion('Right rectus femoris [FJ1500]'), 'lower');
assert.equal(classifyMuscleRegion('Right external oblique [FJ1501]'), 'core');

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
