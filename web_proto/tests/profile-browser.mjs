// Real Chromium/ORT browser profiler. Serve /browser with COOP/COEP headers first.
// PROFILE_URL may include ?profile=1, ?mixed=1 or ?graph=1. A fake webcam file keeps runs repeatable.
import { chromium } from 'playwright-core';
import { writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const y4m = process.env.E2E_Y4M ?? path.join(root, 'tests/fixtures/fake_camera.y4m');
const url = process.env.PROFILE_URL ?? 'http://127.0.0.1:8000/browser/index.html?profile=1';
const warmup = Number(process.env.PROFILE_WARMUP ?? 10);
const seconds = Number(process.env.PROFILE_SECONDS ?? 30);
const args = [
  '--no-sandbox', '--disable-dev-shm-usage', '--ignore-gpu-blocklist',
  '--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan',
  '--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream',
  `--use-file-for-fake-video-capture=${y4m}`, '--autoplay-policy=no-user-gesture-required',
];
if (process.env.DISABLE_WEBGPU === '1') args.push('--disable-webgpu');

const browser = await chromium.launch({ headless: true, executablePath: process.env.CHROME_PATH || undefined, args });
const page = await browser.newPage({ viewport: { width: 1300, height: 900 } });
const logs = [];
const errors = [];
page.on('console', (message) => logs.push({ source: 'page', type: message.type(), text: message.text() }));
page.on('pageerror', (error) => errors.push(error.message));
page.on('worker', (worker) => worker.on('console', (message) => logs.push({ source: 'worker', type: message.type(), text: message.text() })));
await page.goto(url);
const adapter = await page.evaluate(async () => {
  if (!navigator.gpu) return { available: false };
  try {
    const value = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!value) return { available: true, adapter: false };
    return { available: true, adapter: true, fallback: value.isFallbackAdapter, info: value.info };
  } catch (e) {
    return { available: true, error: String(e) };
  }
});
// The settings selector is collapsed in the 1300px benchmark viewport; set it as the UI does.
await page.evaluate(() => {
  const select = document.querySelector('#profile');
  select.value = 'fisioterapia';
  select.dispatchEvent(new Event('change', { bubbles: true }));
});
await page.click('#start');
await page.waitForFunction(() => document.querySelector('#status').textContent.includes('quadros/s'), null, { timeout: 300000 });
await page.waitForTimeout(warmup * 1000);
const samples = [];
for (let i = 0; i < seconds; i++) {
  await page.waitForTimeout(1000);
  samples.push({ fps: Number(await page.textContent('#fpsValue')), ms: Number(await page.textContent('#msValue')) });
}
const status = await page.textContent('#status');
const frameRows = await page.evaluate(() => (window.__nevergearProfile ?? []).slice());
const quantile = (values, p) => {
  const sorted = values.filter(Number.isFinite).sort((a, b) => a - b);
  return sorted.length ? sorted[Math.min(sorted.length - 1, Math.floor((sorted.length - 1) * p))] : null;
};
const frameSummary = {};
for (const key of ['canvas_ms', 'pixel_readback_ms', 'rgba_to_bgr_ms', 'worker_roundtrip_ms', 'model_pipeline_ms', 'frame_total_ms']) {
  const values = frameRows.map((row) => row[key]);
  frameSummary[key] = { n: values.length, p50: quantile(values, 0.50), p95: quantile(values, 0.95), p99: quantile(values, 0.99) };
}
const validFps = samples.map((row) => row.fps).filter((v) => Number.isFinite(v) && v > 0);
const validPipelineMs = samples.map((row) => row.ms).filter((v) => Number.isFinite(v) && v > 0);
const endToEnd = frameRows.map((row) => row.frame_total_ms).filter(Number.isFinite);
const report = {
  url,
  chromium_version: browser.version(),
  adapter,
  status,
  wasm_threads: await page.evaluate(() => crossOriginIsolated ? navigator.hardwareConcurrency : 1),
  samples_seconds: samples.length,
  fps_mean: validFps.length ? validFps.reduce((a, b) => a + b, 0) / validFps.length : null,
  fps_p05: quantile(validFps, 0.05),
  fps_p50: quantile(validFps, 0.50),
  fps_p95: quantile(validFps, 0.95),
  seconds_below_30_fps: validFps.filter((v) => v < 30).length,
  pipeline_mean_ms: validPipelineMs.length ? validPipelineMs.reduce((a, b) => a + b, 0) / validPipelineMs.length : null,
  pipeline_ms_p50: quantile(validPipelineMs, 0.50),
  pipeline_ms_p95: quantile(validPipelineMs, 0.95),
  pipeline_ms_p99: quantile(validPipelineMs, 0.99),
  end_to_end_over_100ms_fraction: endToEnd.length ? endToEnd.filter((v) => v >= 100).length / endToEnd.length : null,
  end_to_end_ms_p95: quantile(endToEnd, 0.95),
  frame_profile: frameSummary,
  runtime_logs: logs.filter((row) => /ORT_SESSION_DIAGNOSTICS|ORT_WEBGPU_PROFILE_SUMMARY|profile|execution.?provider|fallback|CPUExecutionProvider|WebGPU|WASM|wasm|kernel/i.test(row.text)),
  page_errors: errors,
};
const out = process.env.PROFILE_OUTPUT ?? '/tmp/nevergear_browser_profile.json';
writeFileSync(out, JSON.stringify(report, null, 2));
console.log(JSON.stringify(report, null, 2));
console.log('PROFILE_OUTPUT', out);
await page.close();
await browser.close();
