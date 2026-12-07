// Micro-etapa 2.3: One Euro filter in JS vs Python, with NaN gaps.
import { buildSync } from 'esbuild';
import { readFileSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import path from 'node:path';
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const out = path.join(root, 'tests/.build/poseMath.mjs');
buildSync({ entryPoints: [path.join(root, 'src/poseMath.ts')], bundle: true, format: 'esm', platform: 'node', outfile: out, logLevel: 'silent' });
const pm = await import(pathToFileURL(out).href);
const fx = JSON.parse(readFileSync(path.join(root, 'tests/fixtures/oneeuro.json'), 'utf8'));
const filt = new pm.OneEuroArray(fx.min_cutoff, fx.beta, fx.d_cutoff);
let maxDiff = 0, nanBad = 0, n = 0;
fx.inputs.forEach((frame, t) => {
  const flat = frame.flat().map((v) => (v === null ? NaN : v));
  const got = filt.apply(flat, fx.timestamps[t]);
  const ref = fx.outputs[t].flat().map((v) => (v === null ? NaN : v));
  got.forEach((g, i) => {
    if (Number.isNaN(ref[i]) || Number.isNaN(g)) { if (Number.isNaN(ref[i]) !== Number.isNaN(g)) nanBad++; return; }
    n++; maxDiff = Math.max(maxDiff, Math.abs(g - ref[i]));
  });
});
console.log({ compared: n, maxAbsDiff: maxDiff, nanMismatches: nanBad });
const ok = maxDiff < 1e-9 && nanBad === 0;
console.log(ok ? 'PASS one euro' : 'FAIL one euro');
process.exitCode = ok ? 0 : 1;
