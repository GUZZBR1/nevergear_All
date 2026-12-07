// End-to-end: real Chromium, fake webcam fed by tests/fixtures/fake_camera.y4m (from demo.mp4).
// Needs the server running: .venv/bin/uvicorn web_proto.server:app --port 8000
// Runs each profile on a fresh page: 'padrao' (config values) and 'fisioterapia' (weak PC profile).
// E2E_PROFILES=padrao to run only one.
import { chromium } from 'playwright-core';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import os from 'node:os';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const y4m = path.join(root, 'tests/fixtures/fake_camera.y4m');
const shot = process.env.E2E_SHOT ?? path.join(os.tmpdir(), 'sports2d-e2e.png');
const url = process.env.E2E_URL ?? 'http://127.0.0.1:8000/browser/index.html';
const profiles = (process.env.E2E_PROFILES ?? 'padrao,fisioterapia').split(',');
const EXPECT = {
  padrao: { resolution: '640x480', detector: 'detector a cada 4', people: 'várias pessoas' },
  fisioterapia: { resolution: '480x360', detector: 'detector a cada 15', people: '1 pessoa' },
};

const browser = await chromium.launch({
  headless: true,
  args: ['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream', `--use-file-for-fake-video-capture=${y4m}`, '--autoplay-policy=no-user-gesture-required'],
});

async function runProfile(profile) {
  const page = await browser.newPage({ viewport: { width: 1300, height: 900 } });
  const problems = [];
  page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') problems.push(`${m.type()}: ${m.text()}`); });
  page.on('pageerror', (e) => problems.push(`pageerror: ${e.message}`));
  await page.goto(url);
  await page.selectOption('#profile', profile);
  await page.click('#start');
  if (process.env.E2E_SIDE) await page.selectOption('#side', process.env.E2E_SIDE);
  await page.waitForFunction(() => document.querySelector('#status').textContent.includes('quadros/s'), null, { timeout: 300000 });
  await page.waitForTimeout(8000);
  const status = await page.textContent('#status');
  const rows = await page.$$eval('#angles tr', (rs) => rs.map((r) => r.innerText.replace(/\s+/g, ' ')));
  const reps = await page.textContent('#reps');
  const fpsText = await page.textContent('#fpsValue');
  const workerLoaded = await page.evaluate(() => performance.getEntriesByType('resource').some((r) => r.name.endsWith('/browser/worker.js')));
  const shotPath = profiles.length === 1 ? shot : shot.replace(/\.png$/, `-${profile}.png`);
  await page.screenshot({ path: shotPath, fullPage: true });
  await page.close();

  console.log(`--- profile: ${profile}`);
  console.log('STATUS:', status);
  console.log('FPS (perf panel):', fpsText);
  console.log('ROWS:', rows.slice(0, 7));
  console.log('REPS:', reps);
  console.log('WORKER LOADED:', workerLoaded);
  console.log('SCREENSHOT:', shotPath);
  console.log('PROBLEMS:', problems.length, problems.slice(0, 8));

  // pass/fail: a person was tracked, angles are numbers, the worker ran, the profile settings are in effect,
  // no page errors, and no failure other than the known missing-WebGPU-adapter warning
  const hasNumbers = rows.some((r) => /-?\d+\.?\d*°/.test(r));
  const persons = Number((status.match(/Pessoas: (\d+)/) ?? [])[1] ?? 0);
  const fatal = problems.filter((p) => p.startsWith('pageerror') || (p.startsWith('error') && !p.includes('adapter')));
  const expect = EXPECT[profile];
  const settingsOk = !expect || (status.includes(expect.resolution) && status.includes(expect.detector) && status.includes(expect.people));
  const singleOk = profile !== 'fisioterapia' || persons === 1;
  const ok = persons >= 1 && hasNumbers && fatal.length === 0 && workerLoaded && settingsOk && singleOk;
  console.log(ok ? `E2E PASSED (${profile})` : `E2E FAILED (${profile})`, { persons, hasNumbers, fatal: fatal.length, workerLoaded, settingsOk, singleOk });
  return ok;
}

let allOk = true;
for (const profile of profiles) {
  allOk = (await runProfile(profile)) && allOk;
}
await browser.close();
process.exitCode = allOk ? 0 : 1;
