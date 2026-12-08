import assert from 'node:assert/strict';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import esbuild from 'esbuild';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const out = path.join(root, 'tests/.build/muscleData.mjs');
await esbuild.build({
  entryPoints: [path.join(root, 'src/muscleData.ts')], bundle: true, format: 'esm', platform: 'node', outfile: out, logLevel: 'silent',
});
const { hasValidatedMuscleEstimates, isMuscleDynamicsPayload } = await import(pathToFileURL(out).href);
const estimates = {
  activations: { biceps: 0.4 }, forces_N: { biceps: 120 }, muscle_lengths_m: { biceps: 0.31 },
  muscle_velocities_m_s: { biceps: -0.02 }, joint_loads_N: { elbow: 25 },
};
const payload = {
  model: 'test', fps: 30,
  estimability: {
    status: 'validated', reasons: [], activation_estimates_available: true,
    force_estimates_available: true, external_forces_supplied: true,
  },
  frames: [{ time: 0, estimates, diagnostics: { relative_torque_residual: 0.01 } }],
};
assert.equal(isMuscleDynamicsPayload(payload), true);
assert.equal(hasValidatedMuscleEstimates(payload), true);

const unavailable = structuredClone(payload);
unavailable.estimability.status = 'unavailable';
unavailable.estimability.activation_estimates_available = false;
unavailable.frames[0].estimates = null;
assert.equal(isMuscleDynamicsPayload(unavailable), true);
assert.equal(hasValidatedMuscleEstimates(unavailable), false);

const legacy = { model: 'legacy', fps: 30, frames: [{ time: 0, activations: { biceps: 0.9 } }] };
assert.equal(isMuscleDynamicsPayload(legacy), false);
console.log('muscleData: ok (unavailable candidates remain hidden; only validated estimates can be displayed)');
