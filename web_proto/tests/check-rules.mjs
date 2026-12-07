// Micro-etapa 2.5: rules in JS, synthetic sequences with known answers.
import { buildSync } from 'esbuild';
import { fileURLToPath, pathToFileURL } from 'node:url';
import path from 'node:path';
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const out = path.join(root, 'tests/.build/rules.mjs');
buildSync({ entryPoints: [path.join(root, 'src/rules.ts')], bundle: true, format: 'esm', platform: 'node', outfile: out, logLevel: 'silent' });
const R = await import(pathToFileURL(out).href);
let failures = 0;
const check = (name, cond, extra = '') => { console.log(`${cond ? 'PASS' : 'FAIL'} ${name} ${extra}`); if (!cond) failures++; };

// 2 full repetitions of knee flexion: 170 -> 80 -> 170 -> 80 -> 170, with noise between low and high
const rules = new R.MotionRules({ angle: 'right knee', low: 90, high: 160 }, { 'right knee': [60, 175] });
const seq = [170, 150, 120, 85, 60, 85, 120, 150, 165, 170, 150, 100, 80, 100, 170];
const events = [];
for (const v of seq) events.push(...rules.update({ 'right knee': v, 'left knee': v + 5 }));
const reps = events.filter((e) => e.type === 'rep');
check('two reps counted', reps.length === 2 && rules.reps.count === 2, `count=${rules.reps.count}`);
check('rep min angle recorded', reps[0].minAngle === 60 && reps[1].minAngle === 80, JSON.stringify(reps.map((r) => r.minAngle)));
check('ADM min/max', rules.romOf('right knee').min === 60 && rules.romOf('right knee').max === 170);

// starting already flexed must not count until it extends and flexes again
const r2 = new R.RepCounter({ angle: 'x', low: 90, high: 160 });
for (const v of [80, 70, 100]) r2.update(v);
check('no rep from starting flexed', r2.count === 0);
for (const v of [170, 80, 170]) r2.update(v);
// each return to extended after a flexion counts one rep: 170 (1), then 80 -> 170 (2)
check('each return to extended counts one rep', r2.count === 2, `count=${r2.count}`);

// null values are ignored and do not reset the cycle
const r3 = new R.RepCounter({ angle: 'x', low: 90, high: 160 });
for (const v of [170, 80, null, null, 170]) r3.update(v);
check('nulls ignored', r3.count === 1);

// range alerts: once per exit, and a back-in-range event
const alerts = events.filter((e) => e.type === 'out_of_range');
const back = events.filter((e) => e.type === 'back_in_range');
check('range alert fires once per exit (60 is inside, 175 never exceeded)', alerts.length === 0 && back.length === 0, `alerts=${alerts.length}`);
const ra = new R.RangeAlerts({ 'right knee': [60, 175] });
const ev2 = [];
for (const v of [100, 180, 185, 170, 50, 40, 70]) ev2.push(...ra.update({ 'right knee': v }));
check('alert once on exit above, once on exit below, back-in events', ev2.map((e) => e.type).join(',') === 'out_of_range,back_in_range,out_of_range,back_in_range', ev2.map((e) => `${e.type}:${e.value}`).join(' '));

// reset clears out-of-range memory so re-entering out-of-range fires again
const mr = new R.MotionRules({ angle: 'right knee', low: 90, high: 160 }, { 'right knee': [60, 175] });
const beforeReset = mr.update({ 'right knee': 180 });
mr.reset();
const afterReset = mr.update({ 'right knee': 180 });
check('MotionRules.reset clears RangeAlerts state',
  beforeReset.some((e) => e.type === 'out_of_range') && afterReset.some((e) => e.type === 'out_of_range'));

// symmetry
check('symmetry equal', R.limbSymmetry(-40, 40) === 100);
check('symmetry 50%', Math.abs(R.limbSymmetry(40, 20) - 50) < 1e-9);
check('symmetry null propagates', R.limbSymmetry(null, 30) === null);
check('symmetry both zero', R.limbSymmetry(0, 0) === 100);

console.log(failures === 0 ? 'ALL RULE CHECKS PASSED' : `${failures} FAILED`);
process.exitCode = failures === 0 ? 0 : 1;
