// CPU operator and latency profile for the ONNX graphs used by the main worktree.
// This provides local evidence without consuming Colab compute units.
import ort from 'onnxruntime-node';
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { performance } from 'node:perf_hooks';

const args = process.argv.slice(2);
function option(name, fallback) {
  const index = args.indexOf(name);
  return index >= 0 ? args[index + 1] : fallback;
}
const modelDir = path.resolve(option('--model-dir', '/home/lucas_coimbra/nevergear_All/web_proto/browser/models'));
const outputPath = path.resolve(option('--output', 'experiments/browser_performance/instanthmr_cpu_profile.json'));
const reps = Number(option('--reps', '40'));
const warmup = Number(option('--warmup', '5'));
const levels = option('--optimization', 'disabled,all').split(',');
const profileDir = mkdtempSync(path.join(os.tmpdir(), 'nevergear-ort-profile-'));

function quantile(values, p) {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.min(sorted.length - 1, Math.floor((sorted.length - 1) * p))] ?? null;
}
function summarize(values) {
  const mean = values.reduce((sum, value) => sum + value, 0) / Math.max(1, values.length);
  return {
    n: values.length,
    mean_ms: mean,
    p50_ms: quantile(values, 0.50),
    p95_ms: quantile(values, 0.95),
    p99_ms: quantile(values, 0.99),
    throughput_fps: 1000 / mean,
  };
}
function profileOperators(files) {
  const groups = new Map();
  let eventCount = 0;
  for (const file of files) {
    let rows;
    try { rows = JSON.parse(readFileSync(file, 'utf8')); } catch { continue; }
    for (const row of rows) {
      if (row.cat !== 'Node' && !String(row.name).includes('_kernel_time')) continue;
      const args = row.args ?? {};
      const name = args.op_name ?? args.node_name ?? row.name;
      const provider = args.provider ?? args.execution_provider ?? 'unspecified';
      const key = `${provider}::${name}`;
      const group = groups.get(key) ?? { provider, operator: name, count: 0, duration_us: [] };
      group.count += 1;
      group.duration_us.push(Number(row.dur) || 0);
      groups.set(key, group);
      eventCount += 1;
    }
  }
  const operators = [...groups.values()].map((row) => ({
    provider: row.provider,
    operator: row.operator,
    count: row.count,
    total_ms: row.duration_us.reduce((sum, value) => sum + value, 0) / 1000,
    p95_us: quantile(row.duration_us, 0.95),
  })).sort((a, b) => b.total_ms - a.total_ms);
  return { event_count: eventCount, operators: operators.slice(0, 40) };
}
function makeInputs(modelName, mhr) {
  if (modelName === 'instanthmr') {
    const image = new Uint8Array(1 * 288 * 288 * 3);
    let state = 0x12345678;
    for (let i = 0; i < image.length; i++) {
      state ^= state << 13; state ^= state >>> 17; state ^= state << 5;
      image[i] = state & 255;
    }
    return {
      image: new ort.Tensor('uint8', image, [1, 288, 288, 3]),
      cliff_cond: new ort.Tensor('float32', Float32Array.from([0, 0, 0.55]), [1, 3]),
      crop_box: new ort.Tensor('float32', Float32Array.from([0, 0, 640, 640]), [1, 4]),
      cam: new ort.Tensor('float32', Float32Array.from([640, 320, 240]), [1, 3]),
    };
  }
  return {
    mhr_params: mhr.mhr_params,
    shape_params: mhr.shape_params,
  };
}
async function benchmark(name, modelFile, level, inputFactory) {
  const prefix = path.join(profileDir, `${name}_${level}`);
  const session = await ort.InferenceSession.create(modelFile, {
    executionProviders: ['cpu'],
    graphOptimizationLevel: level,
    enableProfiling: true,
    profileFilePrefix: prefix,
    intraOpNumThreads: 2,
    interOpNumThreads: 1,
  });
  const inputs = inputFactory();
  let output;
  for (let i = 0; i < warmup; i++) output = await session.run(inputs);
  const times = [];
  for (let i = 0; i < reps; i++) {
    const start = performance.now();
    output = await session.run(inputs);
    times.push(performance.now() - start);
  }
  session.endProfiling();
  await session.release();
  const profiles = readdirSync(profileDir)
    .filter((file) => file.startsWith(`${name}_${level}`) && file.endsWith('.json'))
    .map((file) => path.join(profileDir, file));
  return {
    model: path.basename(modelFile),
    graph_optimization_level: level,
    inputs: session.inputNames,
    outputs: session.outputNames,
    latency: summarize(times),
    operator_profile: profileOperators(profiles),
    profile_files: profiles.map((file) => path.basename(file)),
    tensors: Object.fromEntries(Object.entries(output).map(([key, tensor]) => [key, {
      type: tensor.type,
      dims: tensor.dims,
      finite_fraction: Array.from(tensor.data).filter(Number.isFinite).length / tensor.data.length,
    }])),
    output,
  };
}

async function main() {
  if (!Number.isInteger(reps) || reps < 1 || !Number.isInteger(warmup) || warmup < 0) throw new Error('Invalid warmup/repetitions');
  const results = [];
  let finalHmr = null;
  for (const level of levels) {
    const hmr = await benchmark('instanthmr', path.join(modelDir, 'instanthmr.onnx'), level, () => makeInputs('instanthmr'));
    finalHmr = hmr.output;
    delete hmr.output;
    results.push(hmr);
    const body = await benchmark('mhr_body', path.join(modelDir, 'mhr_body.onnx'), level,
      () => makeInputs('mhr_body', finalHmr));
    delete body.output;
    results.push(body);
  }
  const payload = {
    hardware: { platform: process.platform, arch: process.arch, cpu_count: os.cpus().length, cpu_model: os.cpus()[0]?.model },
    runtime: { name: 'onnxruntime-node', version: ort.version ?? 'unknown', provider: 'CPUExecutionProvider' },
    fixture: 'deterministic synthetic uint8 input; latency/operator profile only, not model accuracy validation',
    warmup, repetitions: reps, optimization_levels: levels,
    results,
  };
  mkdirSync(path.dirname(outputPath), { recursive: true });
  writeFileSync(outputPath, JSON.stringify(payload, null, 2), 'utf8');
  console.log(JSON.stringify({ output: outputPath, profile_dir: profileDir,
    results: results.map(({ model, graph_optimization_level, latency, operator_profile }) => ({ model, graph_optimization_level, latency, operator_events: operator_profile.event_count, top_operators: operator_profile.operators.slice(0, 5) })) }, null, 2));
}
main().catch((error) => { console.error(error); process.exitCode = 1; });
