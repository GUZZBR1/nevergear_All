// Forward->inverse dynamics consistency on the full MyoFullBody in MuJoCo WASM.
// Ground truth is MuJoCo's own forward simulation (synthetic, physics-consistent): pick activations a_true,
// compute qacc_true by forward dynamics, then verify the inverse pipeline recovers the muscle joint torques
// (qfrc_actuator) from (qpos, qvel, qacc_true). Also quantifies the earlier pipeline bug where mj_forward
// overwrote the measured qacc before mj_inverse.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import loadMujoco from '@mujoco/mujoco';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const XML = path.join(ROOT, 'browser/models/myosuite/myofullbody_physics.xml');
if (!fs.existsSync(XML)) { console.log('mujoco-inverse: skipped (no model)'); process.exit(0); }
const mj = await loadMujoco();
try { mj.FS.mkdir('/m'); } catch {}
mj.FS.writeFile('/m/a.xml', fs.readFileSync(XML, 'utf8'));
const model = mj.MjModel.mj_loadXML('/m/a.xml');
const d = new mj.MjData(model);
const { nq, nv, nu } = model;

let seed = 12345;
const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 2 ** 32; };
const rel = (a, b) => { let n = 0, s = 0; for (let i = 0; i < a.length; i++) { n += (a[i] - b[i]) ** 2; s += b[i] ** 2; } return Math.sqrt(n / (s + 1e-12)); };

const meta = JSON.parse(fs.readFileSync(path.join(ROOT, 'browser/models/myosuite/myofullbody_meta.json'), 'utf8'));
const q = new Float64Array(nq); q.set(d.qpos);
for (const dm of Object.values(meta.joints)) for (const a of Object.values(dm)) q[a.qposadr] = (rnd() - 0.5) * 0.8;
const v = new Float64Array(nv);
for (const dm of Object.values(meta.joints)) for (const a of Object.values(dm)) v[a.dofadr] = (rnd() - 0.5) * 2;
const aTrue = new Float64Array(nu);
for (let j = 0; j < nu; j++) aTrue[j] = rnd() < 0.15 ? rnd() : 0;

// ground truth forward dynamics
d.qpos.set(q); d.qvel.set(v); d.act.set(aTrue); d.ctrl.set(aTrue);
mj.mj_forward(model, d);
const qaccTrue = Float64Array.from(d.qacc);
const tauTrue = Float64Array.from(d.qfrc_actuator);

// FIXED inverse pipeline: forward (zero act) -> assign measured qacc -> inverse
d.act.fill(0); d.ctrl.fill(0);
d.qpos.set(q); d.qvel.set(v);
mj.mj_forward(model, d);
d.qacc.set(qaccTrue);
mj.mj_inverse(model, d);
const errFixed = rel(d.qfrc_inverse, tauTrue);

// BUGGY pipeline (previous code): qacc assigned, then mj_forward overwrote it before mj_inverse
d.act.fill(0); d.ctrl.fill(0);
d.qpos.set(q); d.qvel.set(v); d.qacc.set(qaccTrue);
mj.mj_forward(model, d);
mj.mj_inverse(model, d);
const errBuggy = rel(d.qfrc_inverse, tauTrue);

assert(errFixed < 1e-6, `fixed inverse must recover muscle torque, rel err ${errFixed}`);
assert(errBuggy > 100 * errFixed, 'buggy ordering should be clearly worse');
console.log(`mujoco-inverse: ok (forward->inverse torque rel.err fixed=${errFixed.toExponential(2)} vs previous ordering=${errBuggy.toExponential(2)})`);
d.delete(); model.delete();
