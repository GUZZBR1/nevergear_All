// Micro-etapa 2.2: angle maths in JS vs Python, fed with the Python contract keypoints of each frame.
import { buildSync } from 'esbuild';
import { readFileSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import path from 'node:path';
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const out = path.join(root, 'tests/.build/poseMath.mjs');
buildSync({ entryPoints: [path.join(root, 'src/poseMath.ts')], bundle: true, format: 'esm', platform: 'node', outfile: out, logLevel: 'silent' });
const pm = await import(pathToFileURL(out).href);
const cfg = JSON.parse(readFileSync(path.join(root, 'browser/data/config.json'), 'utf8'));
const seq = JSON.parse(readFileSync(path.join(root, 'tests/fixtures/sequence.json'), 'utf8'));
const names = cfg.skeleton.keypoint_names;
const ids = names.map((_, i) => i);
const idx = (n) => names.indexOf(n);
const LR = ['LBigToe', 'LHeel', 'RBigToe', 'RHeel'].every((n) => idx(n) >= 0) ? [idx('LBigToe'), idx('LHeel'), idx('RBigToe'), idx('RHeel')] : null;
let maxDiff = 0, nCompared = 0, nNanMismatch = 0, sideMismatch = 0;
const worst = [];
for (const [f, step] of seq.steps.entries()) {
  for (const [p, person] of step.result.persons.entries()) {
    const X = person.keypoints.map((k) => (k ? k[0] : NaN));
    const Y = person.keypoints.map((k) => (k ? k[1] : NaN));
    const r = pm.computeAnglesForPerson(X, Y, person.visible_side, cfg.skeleton.has_toe_heel, ids, names, cfg.angle_names, cfg.angle_dict, LR);
    if (r.visibleSideFrame !== person.visible_side) sideMismatch++;
    cfg.angle_names.forEach((name, a) => {
      const ref = person.angles[name];
      const got = r.angles[a];
      if (ref === null || Number.isNaN(got)) { if ((ref === null) !== Number.isNaN(got)) nNanMismatch++; return; }
      const d = Math.abs(got - ref);
      nCompared++;
      if (d > maxDiff) { maxDiff = d; worst.push({ frame: f, person: p, name, got: +got.toFixed(3), ref }); }
    });
  }
}
console.log({ nCompared, maxAngleDiffDeg: +maxDiff.toFixed(4), nanMismatch: nNanMismatch, visibleSideMismatch: sideMismatch });
console.log('worst', worst.slice(-3));

// Second check: JS on the rounded contract inputs vs Python on the same inputs (formula parity only)
const pyRef = JSON.parse(readFileSync(path.join(root, 'tests/fixtures/angles_on_rounded.json'), 'utf8'));
let maxFormula = 0, sideBad = 0, n2 = 0;
for (const [f, step] of seq.steps.entries()) {
  for (const [p, person] of step.result.persons.entries()) {
    const X = person.keypoints.map((k) => (k ? k[0] : NaN));
    const Y = person.keypoints.map((k) => (k ? k[1] : NaN));
    const r = pm.computeAnglesForPerson(X, Y, person.visible_side, cfg.skeleton.has_toe_heel, ids, names, cfg.angle_names, cfg.angle_dict, LR);
    const ref = pyRef[f][p];
    if (ref.side !== r.visibleSideFrame) sideBad++;
    r.angles.forEach((g, a) => {
      const pr = ref.angles[a];
      if (pr === null || Number.isNaN(g)) return;
      n2++; maxFormula = Math.max(maxFormula, Math.abs(g - pr));
    });
  }
}
console.log({ formulaCheck_n: n2, maxDiffVsPythonOnSameInputsDeg: +maxFormula.toExponential(2), sideBad });
const okF = maxFormula < 1e-6 && sideBad === 0;
console.log(okF ? 'PASS angle formula' : 'FAIL angle formula');
process.exitCode = okF ? 0 : 1;
