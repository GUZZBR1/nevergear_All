// Copy onnxruntime-web runtime files next to the app, so wasmPaths='./ort/' works without a CDN.
import { copyFileSync, mkdirSync, readdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const dist = path.join(root, 'node_modules/onnxruntime-web/dist');
const dest = path.join(root, 'browser/ort');
mkdirSync(dest, { recursive: true });
let n = 0;
for (const f of readdirSync(dist)) {
  if (/^ort-wasm-simd-threaded.*\.(wasm|mjs)$/.test(f)) { copyFileSync(path.join(dist, f), path.join(dest, f)); n++; }
}
console.log(`copied ${n} onnxruntime-web files to browser/ort/`);

// Copy @mujoco/mujoco WebAssembly binary next to browser/worker.js for static hosting
const mjWasm = path.join(root, 'node_modules/@mujoco/mujoco/mujoco.wasm');
try {
  copyFileSync(mjWasm, path.join(root, 'browser/mujoco.wasm'));
  console.log('copied mujoco.wasm to browser/');
} catch {
  // optional if @mujoco/mujoco is not installed
}
