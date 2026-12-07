// End-to-end: real Chromium, fake webcam fed by tests/fixtures/fake_camera.y4m (from demo.mp4).
// Needs the server running: .venv/bin/uvicorn web_proto.server:app --port 8000
import { chromium } from 'playwright-core';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import os from 'node:os';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const y4m = path.join(root, 'tests/fixtures/fake_camera.y4m');
const shot = process.env.E2E_SHOT ?? path.join(os.tmpdir(), 'sports2d-e2e.png');
const url = process.env.E2E_URL ?? 'http://127.0.0.1:8000/browser/index.html';

const browser = await chromium.launch({
  headless: true,
  args: ['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream', `--use-file-for-fake-video-capture=${y4m}`, '--autoplay-policy=no-user-gesture-required'],
});
const page = await browser.newPage({ viewport: { width: 1300, height: 900 } });
const problems = [];
page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') problems.push(`${m.type()}: ${m.text()}`); });
page.on('pageerror', (e) => problems.push(`pageerror: ${e.message}`));
await page.goto(url);
await page.click('#start');
if (process.env.E2E_SIDE) await page.selectOption('#side', process.env.E2E_SIDE);
await page.waitForFunction(() => document.querySelector('#status').textContent.includes('quadros/s'), null, { timeout: 300000 });
await page.waitForTimeout(8000);
const status = await page.textContent('#status');
const rows = await page.$$eval('#angles tr', (rs) => rs.map((r) => r.innerText.replace(/\s+/g, ' ')));
const reps = await page.textContent('#reps');
await page.screenshot({ path: shot, fullPage: true });
console.log('STATUS:', status);
console.log('ROWS:', rows.slice(0, 7));
console.log('REPS:', reps);
console.log('SCREENSHOT:', shot);
console.log('PROBLEMS:', problems.length, problems.slice(0, 8));
await browser.close();

// pass/fail: a person was tracked, angles are numbers, no page errors, no GPU-less failure other than the known adapter warning
const hasNumbers = rows.some((r) => /-?\d+\.?\d*°/.test(r));
const persons = Number((status.match(/Pessoas: (\d+)/) ?? [])[1] ?? 0);
const fatal = problems.filter((p) => p.startsWith('pageerror') || (p.startsWith('error') && !p.includes('adapter')));
const ok = persons >= 1 && hasNumbers && fatal.length === 0;
console.log(ok ? 'E2E PASSED' : 'E2E FAILED', { persons, hasNumbers, fatal: fatal.length });
process.exitCode = ok ? 0 : 1;
