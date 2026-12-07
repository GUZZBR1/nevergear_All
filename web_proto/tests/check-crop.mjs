// prepareCrop (rtmlib.ts) must never throw: a zero-area or non-finite bbox gives a zero tensor,
// while a valid bbox still takes the normal warp path. Runs the real rtmlib.ts, no models needed.
import { buildSync } from 'esbuild';
import { fileURLToPath, pathToFileURL } from 'node:url';
import path from 'node:path';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const out = path.join(root, 'tests/.build/rtmlib.mjs');
buildSync({ entryPoints: [path.join(root, 'src/rtmlib.ts')], bundle: true, format: 'esm', platform: 'node', outfile: out, logLevel: 'silent' });
const rt = await import(pathToFileURL(out).href);

let failures = 0;
const check = (name, cond, extra = '') => { console.log(`${cond ? 'PASS' : 'FAIL'} ${name} ${extra}`); if (!cond) failures++; };

const img = { data: new Uint8Array(640 * 480 * 3), width: 640, height: 480 };
const plane = rt.POSE_INPUT_W * rt.POSE_INPUT_H;
const allZero = (chw) => chw.every((v) => v === 0);
const allFinite = (arr) => arr.every((v) => Number.isFinite(v));

const run = (bbox) => {
  try { return { res: rt.prepareCrop(img, bbox), err: null }; } catch (e) { return { res: null, err: e }; }
};

// 1. zero-area bbox (point): the reshaped scale is 0, which made getAffineTransform throw before the fix
{
  const { res, err } = run([100, 100, 100, 100]);
  check('prepareCrop does not throw: zero-area bbox', err === null && res !== null, err ? String(err) : '');
  if (res) {
    check('prepareCrop zero-area bbox: chw has the model input size', res.chw.length === 3 * plane, `len=${res.chw.length}`);
    check('prepareCrop zero-area bbox: chw is zero', allZero(res.chw));
    check('prepareCrop zero-area bbox: center and scale finite', allFinite([...res.center, ...res.scale]),
      JSON.stringify({ center: res.center, scale: res.scale }));
  }
}

// 2. inverted bbox (negative size) and NaN bbox: also must not throw and give the zero tensor
for (const [name, bbox] of Object.entries({ 'inverted bbox': [300, 400, 100, 100], 'NaN bbox': [NaN, 100, 300, 400] })) {
  const { res, err } = run(bbox);
  check(`prepareCrop does not throw: ${name}`, err === null && res !== null && allZero(res.chw), err ? String(err) : '');
}

// 3. one zero dimension: the aspect reshape gives a positive scale, so it is a normal crop, as in rtmlib
for (const [name, bbox] of Object.entries({ 'zero height': [100, 100, 300, 100], 'zero width': [100, 100, 100, 400] })) {
  const { res, err } = run(bbox);
  check(`prepareCrop does not throw: ${name}`, err === null && res !== null, err ? String(err) : '');
  if (res) check(`prepareCrop ${name}: scale is positive`, res.scale[0] > 0 && res.scale[1] > 0, JSON.stringify(res.scale));
}

// 4. valid bbox: unchanged path. A zero image normalises to (0 - mean) / std, which is not zero.
{
  const res = rt.prepareCrop(img, [100, 100, 300, 400]);
  check('prepareCrop valid bbox: chw is not the zero fallback', !allZero(res.chw));
  check('prepareCrop valid bbox: scale is positive', res.scale[0] > 0 && res.scale[1] > 0, JSON.stringify(res.scale));
  check('prepareCrop valid bbox: scale keeps the model aspect ratio',
    Math.abs(res.scale[0] / res.scale[1] - rt.POSE_INPUT_W / rt.POSE_INPUT_H) < 1e-9, JSON.stringify(res.scale));
}

console.log(failures === 0 ? 'ALL CROP CHECKS PASSED' : `${failures} FAILED`);
process.exitCode = failures === 0 ? 0 : 1;
