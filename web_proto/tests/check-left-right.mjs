// Left/right swap fix: the browser (engine.ts fixLeftRight) must give exactly the Python decision
// (realtime._fix_left_right) on the synthetic cases in fixtures/lr_vectors.json.
import { buildSync } from 'esbuild';
import { readFileSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import path from 'node:path';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const out = path.join(root, 'tests/.build/engine.mjs');
buildSync({ entryPoints: [path.join(root, 'src/engine.ts')], bundle: true, format: 'esm', platform: 'node', outfile: out, logLevel: 'silent' });
const eng = await import(pathToFileURL(out).href);
const cfg = JSON.parse(readFileSync(path.join(root, 'browser/data/config.json'), 'utf8'));
const vec = JSON.parse(readFileSync(path.join(root, 'tests/fixtures/lr_vectors.json'), 'utf8'));

const toNum = (v) => (v === null ? NaN : v);
const toPoints = (rows) => rows.map(([x, y]) => [toNum(x), toNum(y)]);
const same = (a, b) => Number.isNaN(a) ? Number.isNaN(b) : a === b;

// the groups the browser derives from its own config must match the Python ones
const groups = eng.leftRightPairs(cfg.skeleton.named_names, cfg.skeleton.named_ids, eng.LR_GROUPS);
const groupsOk = JSON.stringify(groups) === JSON.stringify(vec.groups);

let failures = [], nSwapped = 0;
vec.cases.forEach((c, i) => {
  const prev = c.prev.map(([x, y]) => [toNum(x), toNum(y)]);
  const res = eng.fixLeftRight(toPoints(c.kpts), c.scores.map(toNum), prev, vec.groups, vec.threshold);
  const expK = toPoints(c.expected_kpts), expS = c.expected_scores.map(toNum);
  const swapped = res.keypoints !== undefined && res.keypoints.some((p, k) => !same(p[0], toPoints(c.kpts)[k][0]) || !same(p[1], toPoints(c.kpts)[k][1]));
  if (c.swapped) nSwapped++;
  const ok = res.keypoints.every((p, k) => same(p[0], expK[k][0]) && same(p[1], expK[k][1]))
    && res.scores.every((s, k) => same(s, expS[k])) && swapped === c.swapped;
  if (!ok) failures.push(i);
});

const ok = groupsOk && failures.length === 0 && nSwapped >= 50;
console.log({ cases: vec.cases.length, swappedCases: nSwapped, groupsMatch: groupsOk, failures: failures.slice(0, 10), nFailures: failures.length });
console.log(ok ? 'PASS left-right fix' : 'FAIL left-right fix');
process.exitCode = ok ? 0 : 1;
