// Benchmark of /browser/ in WASM (Chromium headless, no WebGPU, fake webcam from tests/fixtures/fake_camera.y4m).
// Needs the server running: .venv/bin/uvicorn web_proto.server:app --port 8000
// Each case runs on a fresh page: warm-up, then one sample of the perf panel per second. Reports the mean.
// BENCH_SECONDS / BENCH_WARMUP change the sampling window (defaults 30 s after 10 s).
import { chromium } from 'playwright-core';

const url = process.env.E2E_URL ?? 'http://127.0.0.1:8000/browser/index.html';
const WARMUP_S = Number(process.env.BENCH_WARMUP ?? 10);
const SAMPLE_S = Number(process.env.BENCH_SECONDS ?? 30);
const CASES = [
  { name: 'det_frequency 4, 640x480, várias pessoas (padrão)', profile: 'padrao' },
  { name: 'det_frequency 15 só (640x480, várias pessoas)', profile: 'padrao', detFreq: '15' },
  { name: 'otimizado: det 15, 1 pessoa, 480x360, bbox pela pose', profile: 'fisioterapia' },
];

const browser = await chromium.launch({
  headless: true,
  args: ['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream', `--use-file-for-fake-video-capture=${process.env.E2E_Y4M ?? new URL('../tests/fixtures/fake_camera.y4m', import.meta.url).pathname}`, '--autoplay-policy=no-user-gesture-required'],
});

const results = [];
for (const c of CASES) {
  const page = await browser.newPage({ viewport: { width: 1300, height: 900 } });
  await page.goto(url);
  await page.selectOption('#profile', c.profile);
  if (c.detFreq) await page.selectOption('#detFreq', c.detFreq);
  await page.click('#start');
  await page.waitForFunction(() => document.querySelector('#status').textContent.includes('quadros/s'), null, { timeout: 300000 });
  await page.waitForTimeout(WARMUP_S * 1000);
  const fps = [], ms = [];
  for (let s = 0; s < SAMPLE_S; s++) {
    await page.waitForTimeout(1000);
    fps.push(Number(await page.textContent('#fpsValue')));
    ms.push(Number(await page.textContent('#msValue')));
  }
  const status = await page.textContent('#status');
  await page.close();
  const valid = fps.filter((v) => v > 0);
  const mean = (a) => a.reduce((x, y) => x + y, 0) / Math.max(1, a.length);
  results.push({
    case: c.name,
    fps: mean(valid),
    fpsMin: Math.min(...valid),
    fpsMax: Math.max(...valid),
    msPerFrame: mean(ms.filter((v) => v > 0)),
    status: status.replace(/inferência: [^·]*· /, '').trim(),
  });
  console.log(`${c.name}: ${mean(valid).toFixed(1)} quadros/s (min ${Math.min(...valid).toFixed(1)}, max ${Math.max(...valid).toFixed(1)}), ${mean(ms.filter((v) => v > 0)).toFixed(0)} ms/quadro`);
}
await browser.close();

console.log('\n| Caso | FPS médio | ms/quadro | min–max FPS |');
console.log('|---|---|---|---|');
for (const r of results) {
  console.log(`| ${r.case} | ${r.fps.toFixed(1)} | ${r.msPerFrame.toFixed(0)} | ${r.fpsMin.toFixed(1)}–${r.fpsMax.toFixed(1)} |`);
}
