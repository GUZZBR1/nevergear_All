// Compare the shipped mixed-FP16 InstantHMR graph with a lossless-storage FP32 graph on CPU.
import ort from 'onnxruntime-node';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { performance } from 'node:perf_hooks';

const originalModel = path.resolve(process.argv[2]);
const convertedModel = path.resolve(process.argv[3]);
const imagePath = path.resolve(process.argv[4]);
const outputPath = path.resolve(process.argv[5] ?? 'experiments/browser_performance/fp16_to_fp32_parity.json');
const image = new Uint8Array(readFileSync(imagePath));
if (image.length !== 288 * 288 * 3) throw new Error(`Expected 288x288x3 RGB raw frame, found ${image.length} bytes`);
const camera = { image: new ort.Tensor('uint8', image, [1, 288, 288, 3]),
  cliff_cond: new ort.Tensor('float32', Float32Array.from([-0.25, -0.49, 0.46]), [1, 3]),
  crop_box: new ort.Tensor('float32', Float32Array.from([90, -25, 390, 275]), [1, 4]),
  cam: new ort.Tensor('float32', Float32Array.from([640, 320, 240]), [1, 3]) };
function summarize(values) {
  const abs = values.map(Math.abs);
  const sorted = [...abs].sort((a, b) => a - b);
  const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
  return { n: values.length, mean_abs: abs.reduce((sum, value) => sum + value, 0) / abs.length,
    rmse: Math.sqrt(values.reduce((sum, value) => sum + value * value, 0) / values.length),
    max_abs: sorted.at(-1), p95_abs: sorted[Math.floor((sorted.length - 1) * 0.95)], mean_signed: mean };
}
function compare(original, converted) {
  const rows = {};
  for (const key of Object.keys(original)) {
    const a = original[key].data, b = converted[key].data;
    if (a.length !== b.length) throw new Error(`${key} length mismatch: ${a.length} vs ${b.length}`);
    const diff = new Array(a.length);
    for (let i = 0; i < a.length; i++) diff[i] = Number(b[i]) - Number(a[i]);
    rows[key] = { dims: original[key].dims, ...summarize(diff) };
  }
  return rows;
}
async function infer(modelPath, inputs, reps = 30) {
  const session = await ort.InferenceSession.create(modelPath, { executionProviders: ['cpu'], graphOptimizationLevel: 'all', intraOpNumThreads: 2 });
  for (let i = 0; i < 4; i++) await session.run(inputs);
  const times = [];
  let output;
  for (let i = 0; i < reps; i++) {
    const start = performance.now(); output = await session.run(inputs); times.push(performance.now() - start);
  }
  await session.release();
  const mean = times.reduce((sum, value) => sum + value, 0) / times.length;
  const sorted = [...times].sort((a, b) => a - b);
  return { output, latency_ms: { n: reps, mean, p50: sorted[Math.floor((reps - 1) * 0.5)], p95: sorted[Math.floor((reps - 1) * 0.95)] } };
}
function hash(file) { return createHash('sha256').update(readFileSync(file)).digest('hex'); }

async function main() {
  const originalHmr = await infer(originalModel, camera);
  const fp32Hmr = await infer(convertedModel, camera);
  const bodyModel = path.join(path.dirname(originalModel), 'mhr_body.onnx');
  const bodyInputs = (out) => ({ mhr_params: out.mhr_params, shape_params: out.shape_params });
  const originalBody = await infer(bodyModel, bodyInputs(originalHmr.output), 15);
  const fp32Body = await infer(bodyModel, bodyInputs(fp32Hmr.output), 15);
  const report = {
    hardware: { platform: process.platform, arch: process.arch, cpu_model: os.cpus()[0]?.model, cpu_count: os.cpus().length },
    runtime: 'onnxruntime-node CPUExecutionProvider; graphOptimizationLevel=all; 2 intra-op threads',
    sample: { source: 'first frame of the repository fake_camera.y4m fixture; manually bounded subject crop to 288x288 RGB', sha256: hash(imagePath) },
    model_hashes: { fp16: hash(originalModel), fp32: hash(convertedModel), mhr_body: hash(bodyModel) },
    latency_ms: { instanthmr_fp16: originalHmr.latency_ms, instanthmr_fp32: fp32Hmr.latency_ms,
      mhr_body_from_fp16_params: originalBody.latency_ms, mhr_body_from_fp32_params: fp32Body.latency_ms },
    parity: { instanthmr_outputs: compare(originalHmr.output, fp32Hmr.output),
      mhr_body_outputs: compare(originalBody.output, fp32Body.output) },
  };
  mkdirSync(path.dirname(outputPath), { recursive: true });
  writeFileSync(outputPath, JSON.stringify(report, null, 2));
  console.log(JSON.stringify({ output: outputPath, latency_ms: report.latency_ms, parity: report.parity }, null, 2));
}
main().catch((error) => { console.error(error); process.exitCode = 1; });
