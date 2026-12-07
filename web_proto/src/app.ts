/*
 * Browser app: webcam -> PoseEngine (onnxruntime-web, WebGPU with WASM fallback) -> overlay, angle
 * panel, physiotherapy rules and feedback. Same UI as the WebSocket prototype (web_proto/index.html),
 * no server needed for inference.
 */

import * as ort from 'onnxruntime-web';
import { BrowserConfig, FrameOut, FrameSession, PoseEngine } from './engine';
import { ImageBgr, RuntimeLike, SessionLike } from './rtmlib';
import { MotionRules, RuleEvent, limbSymmetry } from './rules';

const CAPTURE_W = 640, CAPTURE_H = 480;
const JOINT_PT: Record<string, string> = {
  ankle: 'Tornozelo', knee: 'Joelho', hip: 'Quadril', shoulder: 'Ombro', elbow: 'Cotovelo', wrist: 'Punho',
};
const VERTEX: Record<string, string> = {
  ankle: 'Ankle', knee: 'Knee', hip: 'Hip', shoulder: 'Shoulder', elbow: 'Elbow', wrist: 'Wrist',
};
const SIDE_PREFIX: Record<string, string> = { right: 'R', left: 'L' };
const PERSON_COLORS = ['#3498db', '#e67e22', '#9b59b6', '#1abc9c'];

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const video = $<HTMLVideoElement>('video');
const overlay = $<HTMLCanvasElement>('overlay');
const octx = overlay.getContext('2d') as CanvasRenderingContext2D;
const capture = document.createElement('canvas');
capture.width = CAPTURE_W;
capture.height = CAPTURE_H;
const cctx = capture.getContext('2d', { willReadFrequently: true }) as CanvasRenderingContext2D;

let engine: PoseEngine | null = null;
let config: BrowserConfig | null = null;
let session = new FrameSession();
let rules: MotionRules | null = null;
let stream: MediaStream | null = null;
let running = false;
let fpsCount = 0, fpsSince = performance.now(), fps = 0;

// ---------------------------------------------------------------- runtime (onnxruntime-web)
/** WebGPU when the browser exposes an adapter, otherwise WASM. */
async function pickProviders(): Promise<Array<'webgpu' | 'wasm'>> {
  const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu;
  if (!gpu) return ['wasm'];
  try {
    return (await gpu.requestAdapter()) ? ['webgpu', 'wasm'] : ['wasm'];
  } catch {
    return ['wasm'];
  }
}

async function loadModels(cfg: BrowserConfig): Promise<{ rt: RuntimeLike; detectorSession: SessionLike; poseSession: SessionLike; backend: string }> {
  ort.env.wasm.wasmPaths = './ort/';
  // threads need cross-origin isolation (COOP/COEP headers, set by web_proto/server.py for /browser)
  ort.env.wasm.numThreads = crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  const modelBase = './models/';
  const providers = await pickProviders();
  const create = (file: string) => ort.InferenceSession.create(modelBase + file, { executionProviders: providers });
  const detectorSession = await create(cfg.models.detector.file.replace('models/', ''));
  const poseSession = await create(cfg.models.pose.file.replace('models/', ''));
  return {
    rt: ort as unknown as RuntimeLike,
    detectorSession: detectorSession as unknown as SessionLike,
    poseSession: poseSession as unknown as SessionLike,
    backend: `${providers[0]}, ${ort.env.wasm.numThreads} thread(s)`,
  };
}

/** Main subject. Keeps the same index while it stays tracked with enough keypoints (the tracker keeps
 * indices stable across frames); otherwise picks the person with the largest keypoint span. */
let primaryIdx: number | null = null;
function primaryPerson(out: FrameOut): FrameOut['persons'][number] | undefined {
  const usable = (p: FrameOut['persons'][number]) => p.keypoints.filter((k) => k !== null).length >= 5;
  if (primaryIdx !== null && out.persons[primaryIdx] && usable(out.persons[primaryIdx])) {
    return out.persons[primaryIdx];
  }
  let best: FrameOut['persons'][number] | undefined;
  let bestArea = -1;
  out.persons.forEach((person, i) => {
    if (!usable(person)) return;
    const pts = person.keypoints.filter((k): k is [number, number] => k !== null);
    const xs = pts.map((k) => k[0]), ys = pts.map((k) => k[1]);
    const area = (Math.max(...xs) - Math.min(...xs)) * (Math.max(...ys) - Math.min(...ys));
    if (area > bestArea) { best = person; bestArea = area; primaryIdx = i; }
  });
  if (!best) primaryIdx = null;
  return best;
}

// ---------------------------------------------------------------- drawing
function scoreColor(s: number | null): string {
  if (s === null) return '#777';
  return s >= 0.7 ? '#2ecc71' : s >= 0.5 ? '#f1c40f' : '#e74c3c';
}

function draw(out: FrameOut, main: FrameOut['persons'][number] | undefined): void {
  if (!engine) return;
  octx.clearRect(0, 0, overlay.width, overlay.height);
  const names = engine.keypointNames;
  out.persons.forEach((person) => {
    const isMain = person === main;
    octx.lineWidth = isMain ? 3 : 1.5;
    octx.strokeStyle = isMain ? '#3498db' : '#95a5a6';
    for (const [a, b] of engine!.edges) {
      const A = person.keypoints[a], B = person.keypoints[b];
      if (!A || !B || person.scores[a] === null || person.scores[b] === null) continue;
      octx.beginPath();
      octx.moveTo(A[0], A[1]);
      octx.lineTo(B[0], B[1]);
      octx.stroke();
    }
    person.keypoints.forEach((P, k) => {
      if (!P) return;
      octx.beginPath();
      octx.arc(P[0], P[1], 3, 0, 2 * Math.PI);
      octx.fillStyle = scoreColor(person.scores[k]);
      octx.fill();
    });
    octx.font = '14px system-ui, sans-serif';
    octx.fillStyle = '#fff';
    for (const [name, value] of Object.entries(person.angles)) {
      if (value === null) continue;
      const [side, joint] = name.split(' ');
      const vertex = names.indexOf((SIDE_PREFIX[side] ?? '') + (VERTEX[joint] ?? ''));
      const P = person.keypoints[vertex];
      if (P) octx.fillText(`${value.toFixed(0)}°`, P[0] + 8, P[1] - 8);
    }
  });
}

// ---------------------------------------------------------------- panel and feedback
function fmt(v: number | null | undefined): string {
  return v === null || v === undefined ? '–' : `${v.toFixed(1)}°`;
}

function updatePanel(person: FrameOut['persons'][number] | undefined): void {
  const tbody = $('angles');
  if (!person || !rules) {
    tbody.innerHTML = '<tr><td colspan="5" class="muted">Sem pessoa detectada</td></tr>';
    return;
  }
  const rows: string[] = [];
  for (const joint of Object.keys(JOINT_PT)) {
    const d = `right ${joint}`, e = `left ${joint}`;
    if (!(d in person.angles) && !(e in person.angles)) continue;
    const romText = (name: string) => {
      const r = rules!.romOf(name);
      return r ? `${r.min.toFixed(0)}–${r.max.toFixed(0)}°` : '–';
    };
    const sym = limbSymmetry(person.angles[d] ?? null, person.angles[e] ?? null);
    rows.push(`<tr><td>${JOINT_PT[joint]}</td><td>${fmt(person.angles[d])}</td><td>${fmt(person.angles[e])}</td>` +
      `<td>${romText(d)} / ${romText(e)}</td><td>${sym === null ? '–' : sym.toFixed(0) + '%'}</td></tr>`);
  }
  tbody.innerHTML = rows.join('') || '<tr><td colspan="5" class="muted">Sem ângulos</td></tr>';
}

let audio: AudioContext | null = null;
function beep(): void {
  try {
    audio = audio ?? new AudioContext();
    const osc = audio.createOscillator();
    const gain = audio.createGain();
    osc.frequency.value = 880;
    gain.gain.value = 0.05;
    osc.connect(gain).connect(audio.destination);
    osc.start();
    osc.stop(audio.currentTime + 0.12);
  } catch {
    // audio can be blocked until the user interacts; the visual feedback still shows
  }
}

function flash(text: string, color: string): void {
  const el = $('events');
  el.textContent = text;
  el.style.color = color;
  el.style.opacity = '1';
  window.setTimeout(() => { el.style.opacity = '0.6'; }, 1200);
}

function handleEvents(events: RuleEvent[]): void {
  for (const ev of events) {
    if (ev.type === 'rep') {
      $('reps').textContent = String(ev.count);
      flash(`Repetição ${ev.count} (ângulo mínimo ${ev.minAngle.toFixed(0)}°)`, '#2ecc71');
      beep();
    } else if (ev.type === 'out_of_range') {
      flash(`Fora da faixa: ${ev.angle} = ${ev.value.toFixed(0)}° (faixa ${ev.range[0]}–${ev.range[1]}°)`, '#e74c3c');
    } else {
      flash(`De volta à faixa: ${ev.angle}`, '#f1c40f');
    }
  }
}

// ---------------------------------------------------------------- frame loop
function rgbaToBgr(rgba: Uint8ClampedArray, width: number, height: number): Uint8Array {
  const bgr = new Uint8Array(width * height * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    bgr[j] = rgba[i + 2];
    bgr[j + 1] = rgba[i + 1];
    bgr[j + 2] = rgba[i];
  }
  return bgr;
}

async function loop(): Promise<void> {
  if (!running || !engine || !rules) return;
  if (video.readyState >= 2) {
    cctx.drawImage(video, 0, 0, CAPTURE_W, CAPTURE_H);
    const rgba = cctx.getImageData(0, 0, CAPTURE_W, CAPTURE_H).data;
    const img: ImageBgr = { data: rgbaToBgr(rgba, CAPTURE_W, CAPTURE_H), width: CAPTURE_W, height: CAPTURE_H };
    const out = await engine.processFrame(img, session, performance.now() / 1000);
    const person = primaryPerson(out);
    draw(out, person);
    updatePanel(person);
    if (person) handleEvents(rules.update(person.angles));
    fpsCount += 1;
    const now = performance.now();
    if (now - fpsSince >= 1000) {
      fps = (fpsCount * 1000) / (now - fpsSince);
      fpsCount = 0;
      fpsSince = now;
    }
    $('status').textContent = `Pessoas: ${out.persons.length} · lado visível: ${person?.visible_side ?? '–'} · ` +
      `inferência: ${out.processing_ms} ms · ${fps.toFixed(1)} quadros/s · ${lastBackend}`;
  }
  // next frame only after this one is done: no queue builds up
  window.requestAnimationFrame(() => { void loop(); });
}

let lastBackend = '';

// ---------------------------------------------------------------- setup and controls
function setRepControls(cfg: BrowserConfig): void {
  const select = $<HTMLSelectElement>('repAngle');
  select.innerHTML = cfg.angle_names.filter((n) => n.includes('knee') || n.includes('elbow') || n.includes('hip') || n.includes('shoulder'))
    .map((n) => `<option value="${n}">${n}</option>`).join('');
  select.value = 'right knee';
}

function makeRules(): MotionRules {
  const angle = $<HTMLSelectElement>('repAngle').value;
  const low = Number($<HTMLInputElement>('repLow').value);
  const high = Number($<HTMLInputElement>('repHigh').value);
  return new MotionRules({ angle, low, high }, {});
}

async function start(): Promise<void> {
  if (running) return;
  $('status').textContent = 'Carregando modelos...';
  if (!config) {
    config = (await (await fetch('./data/config.json')).json()) as BrowserConfig;
    setRepControls(config);
  }
  if (!engine) {
    const models = await loadModels(config);
    lastBackend = models.backend;
    engine = new PoseEngine(config, models);
  }
  stream = await navigator.mediaDevices.getUserMedia({ video: { width: CAPTURE_W, height: CAPTURE_H }, audio: false });
  video.srcObject = stream;
  await video.play();
  overlay.width = CAPTURE_W;
  overlay.height = CAPTURE_H;
  session = new FrameSession();
  rules = makeRules();
  running = true;
  $('start').toggleAttribute('disabled', true);
  $('stop').toggleAttribute('disabled', false);
  void loop();
}

function stop(): void {
  running = false;
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  octx.clearRect(0, 0, overlay.width, overlay.height);
  $('start').toggleAttribute('disabled', false);
  $('stop').toggleAttribute('disabled', true);
  $('status').textContent = 'Parado.';
}

$('start').addEventListener('click', () => {
  start().catch((err: unknown) => { $('status').textContent = `Erro: ${(err as Error).message}`; });
});
$('stop').addEventListener('click', stop);
$('reset').addEventListener('click', () => {
  rules = makeRules();
  session = new FrameSession();
  primaryIdx = null;
  $('reps').textContent = '0';
  updatePanel(undefined);
});
$('side').addEventListener('change', () => {
  if (config) config.visible_side = [$<HTMLSelectElement>('side').value];
  session = new FrameSession();
  primaryIdx = null;
  rules = makeRules();
  $('reps').textContent = '0';
});
$('repAngle').addEventListener('change', () => { rules = makeRules(); $('reps').textContent = '0'; });
$('repLow').addEventListener('change', () => { rules = makeRules(); $('reps').textContent = '0'; });
$('repHigh').addEventListener('change', () => { rules = makeRules(); $('reps').textContent = '0'; });
