// Check MuJoCo's Hill force law, actuator-to-generalized-torque identity, and diagnostic fit cost.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import esbuild from 'esbuild';
import loadMujoco from '@mujoco/mujoco';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '..');
const XML_PATH = path.join(ROOT, 'browser/models/myosuite/myofullbody_physics.xml');
const META_PATH = path.join(ROOT, 'browser/models/myosuite/myofullbody_meta.json');
if (!fs.existsSync(XML_PATH) || !fs.existsSync(META_PATH)) {
  console.log('mujoco-wasm: skipped (run scripts/export-myofullbody-mjb.py to generate the physics XML)');
  process.exit(0);
}

const out = path.join(ROOT, 'tests/.build/muscleSolver.mjs');
await esbuild.build({
  entryPoints: [path.join(ROOT, 'src/muscleSolver.ts')], bundle: true,
  format: 'esm', platform: 'node', outfile: out, logLevel: 'silent',
});
const { StaticOptimizationSolver } = await import(pathToFileURL(out).href);
const meta = JSON.parse(fs.readFileSync(META_PATH, 'utf8'));
const mujoco = await loadMujoco();
try { mujoco.FS.mkdir('/myo'); } catch {}
mujoco.FS.writeFile('/myo/model.xml', fs.readFileSync(XML_PATH, 'utf8'));
const model = mujoco.MjModel.mj_loadXML('/myo/model.xml');
assert.equal(model.nq, meta.nq);
assert.equal(model.nv, meta.nv);
assert.equal(model.nu, meta.nu);
const data = new mujoco.MjData(model);

const dofList = Object.values(meta.joints).flatMap((joint) => Object.values(joint).map((dof) => dof.dofadr));
const dofToRow = new Map(dofList.map((dof, index) => [dof, index]));
const nDofs = dofList.length;
const nAct = model.nu;
data.qpos[meta.joints.femur_r.flexion.qposadr] = 0.6;
data.qpos[meta.joints.tibia_r.flexion.qposadr] = 0.9;
data.qpos[meta.joints.ulna_r.flexion.qposadr] = 1.2;
data.act?.fill(0);
data.ctrl?.fill(0);

const start = performance.now();
for (let i = 0; i < 30; i++) {
  mujoco.mj_forward(model, data);
  mujoco.mj_inverse(model, data);
}
const forwardInverseMs = (performance.now() - start) / 30;
const tau = Float32Array.from(dofList, (dof) => data.qfrc_inverse[dof]);

const momentMap = new Float64Array(nDofs * nAct);
const rownnz = data.moment_rownnz;
const rowadr = data.moment_rowadr;
const colind = data.moment_colind;
const moment = data.actuator_moment;
for (let act = 0; act < nAct; act++) {
  for (let k = 0; k < rownnz[act]; k++) {
    const row = dofToRow.get(colind[rowadr[act] + k]);
    if (row !== undefined) momentMap[row * nAct + act] = moment[rowadr[act] + k];
  }
}

// The actual force at zero activation is passive tension; the delta to activation one
// includes MuJoCo's state-dependent active length-velocity response.
data.act?.fill(0);
mujoco.mj_forward(model, data);
const force0 = Float64Array.from(data.actuator_force);
data.act?.fill(1);
mujoco.mj_forward(model, data);
const forceCapacity = Float64Array.from(data.actuator_force, (force, index) => force - force0[index]);
const capacityMap = new Float32Array(nDofs * nAct);
const activeTarget = new Float32Array(nDofs);
for (let i = 0; i < nDofs; i++) {
  let passive = 0;
  for (let j = 0; j < nAct; j++) {
    const arm = momentMap[i * nAct + j];
    passive += arm * force0[j];
    capacityMap[i * nAct + j] = arm * forceCapacity[j];
  }
  activeTarget[i] = tau[i] - passive;
}

const solver = new StaticOptimizationSolver(nDofs, nAct);
const solveStart = performance.now();
let residual = 0;
for (let i = 0; i < 40; i++) residual = solver.solve(capacityMap, activeTarget, 1, 40);
const fitMs = (performance.now() - solveStart) / 40;
for (const activation of solver.activations) assert(activation >= 0 && activation <= 1);

data.act?.set(solver.activations);
data.ctrl?.fill(0);
mujoco.mj_forward(model, data);
let forceMapErr = 0, forceMapNorm = 0, affineErr = 0, forceNorm = 0;
for (let i = 0; i < nDofs; i++) {
  let mapped = 0;
  for (let j = 0; j < nAct; j++) mapped += momentMap[i * nAct + j] * data.actuator_force[j];
  const qfrc = data.qfrc_actuator[dofList[i]];
  forceMapErr += (mapped - qfrc) ** 2;
  forceMapNorm += qfrc ** 2;
}
for (let j = 0; j < nAct; j++) {
  const predicted = force0[j] + forceCapacity[j] * solver.activations[j];
  const error = predicted - data.actuator_force[j];
  affineErr += error * error;
  forceNorm += data.actuator_force[j] ** 2;
}
const forceMapCheck = Math.sqrt(forceMapErr) / Math.max(1, Math.sqrt(forceMapNorm));
const affineCheck = Math.sqrt(affineErr) / Math.max(1, Math.sqrt(forceNorm));
assert(forceMapCheck < 1e-8, `MuJoCo force map mismatch: ${forceMapCheck}`);
assert(affineCheck < 1e-8, `MuJoCo Hill response mismatch: ${affineCheck}`);
assert(Number.isFinite(residual));

const nullityLowerBound = Math.max(0, nAct - nDofs);
assert(nullityLowerBound > 0, 'pose torque map should be underdetermined');
data.delete();
model.delete();
console.log(
  `mujoco-wasm: ok (nq=${meta.nq}, nu=${nAct}, at least ${nullityLowerBound} unconstrained activation dimensions | ` +
  `mj_forward+inverse=${forwardInverseMs.toFixed(2)} ms | diagnostic fit=${fitMs.toFixed(2)} ms | ` +
  `force-map=${forceMapCheck.toExponential(1)} | Hill-affine=${affineCheck.toExponential(1)} | residual=${residual.toFixed(3)}; no estimates exported)`,
);
