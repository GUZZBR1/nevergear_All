/*
 * Browser app: webcam -> PoseProvider (pose engine in a Web Worker, see worker.ts) -> overlay, angle
 * panel, physiotherapy rules and feedback. This thread only captures frames and draws; inference runs
 * in the worker, so the page and the canvas keep responding on weak PCs.
 */

import { BrowserConfig, EngineOptions, FrameOut, PersonPose } from './engine';
import { ImageBgr } from './rtmlib';
import { MotionRules, RuleEvent, limbSymmetry } from './rules';
import { PoseProvider } from './provider';
import { WorkerPoseProvider } from './workerClient';
import type { BodyRegion, MyoSuiteViewer } from './avatar';
import { liftPose2Dto3D } from './lift3d';
import { solveKinematics3D } from './kinematics3d';
import { hasValidatedMuscleEstimates, isMuscleDynamicsPayload } from './muscleData';
import type { MuscleDynamicsPayload } from './muscleData';

declare global {
  interface Window { __nevergearProfile?: Array<Record<string, number>> }
}

const JOINT_PT: Record<string, string> = {
  ankle: 'Tornozelo', knee: 'Joelho', hip: 'Quadril', shoulder: 'Ombro', elbow: 'Cotovelo', wrist: 'Punho',
};
const VERTEX: Record<string, string> = {
  ankle: 'Ankle', knee: 'Knee', hip: 'Hip', shoulder: 'Shoulder', elbow: 'Elbow', wrist: 'Wrist',
};
const SIDE_PREFIX: Record<string, string> = { right: 'R', left: 'L' };
/** Physiotherapy profile: detector every 15 frames (the config value stays the default elsewhere). */
const PHYSIO_DET_FREQUENCY = 15;

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const video = $<HTMLVideoElement>('video');
const overlay = $<HTMLCanvasElement>('overlay');
const octx = overlay.getContext('2d') as CanvasRenderingContext2D;
const capture = document.createElement('canvas');
const cctx = capture.getContext('2d', { willReadFrequently: true }) as CanvasRenderingContext2D;

let captureW = 640, captureH = 480;
function setCaptureSize(width: number, height: number): void {
  captureW = width;
  captureH = height;
  capture.width = width;
  capture.height = height;
  overlay.width = width;
  overlay.height = height;
}
setCaptureSize(640, 480);

/**
 * The camera may not deliver the requested mode (e.g. 16:9 for 640x480). Fit the real video into the
 * profile box (boxW x boxH) keeping its aspect ratio, so X and Y keep the same scale for the angles,
 * and make the stage follow the capture size.
 */
function fitCaptureToVideo(boxW: number, boxH: number): void {
  const vw = video.videoWidth, vh = video.videoHeight;
  if (!vw || !vh) return;
  const scale = Math.min(boxW / vw, boxH / vh);
  setCaptureSize(Math.round(vw * scale), Math.round(vh * scale));
  $('stage').style.aspectRatio = `${captureW} / ${captureH}`;
}

let config: BrowserConfig | null = null;
let provider: PoseProvider | null = null;
let providerReady: Promise<PoseProvider> | null = null;
let rules: MotionRules | null = null;
let stream: MediaStream | null = null;
let running = false;
let starting = false;
/** Bumped on stop, start, reset and side change: a frame still in flight from an older epoch is dropped. */
let sessionEpoch = 0;
/** Identifies the live frame loop: stop() and each start() bump it, so an older loop chain ends at its next check. */
let loopToken = 0;
let flashTimer = 0;
/** Side chosen in the selector; null keeps the config default (one side per person index). */
let fixedSide: string | null = null;
let fpsCount = 0, fpsSince = performance.now(), fps = 0;
let msSum = 0, msCount = 0;
const collectFrameProfile = new URLSearchParams(location.search).has('profile');
if (collectFrameProfile) window.__nevergearProfile = [];
let lastBackend = '';
let avatar: MyoSuiteViewer | null = null;
let avatarLoading = false;
let prevZ3D: Array<number | null> | undefined;
let heatmapTimer: number | null = null;
let recordingDynamics = false;
let recordedSteps: Array<{ result: { contract: number; persons: PersonPose[] } }> = [];

// ---------------------------------------------------------------- profiles and settings
type Profile = 'padrao' | 'fisioterapia';

interface Settings {
  resolution: string; // '640x480' or '480x360'
  detFrequency: number;
  singlePerson: boolean;
  adaptive: boolean;
}

/** 'padrao' = config values, the parity setup of the tests. 'fisioterapia' = weak PC profile. */
function profileSettings(profile: Profile, cfg: BrowserConfig): Settings {
  if (profile === 'fisioterapia') {
    return { resolution: '480x360', detFrequency: PHYSIO_DET_FREQUENCY, singlePerson: true, adaptive: true };
  }
  return { resolution: '640x480', detFrequency: cfg.pose.det_frequency, singlePerson: false, adaptive: false };
}

function readSettings(): Settings {
  return {
    resolution: $<HTMLSelectElement>('resolution').value,
    detFrequency: Number($<HTMLSelectElement>('detFreq').value),
    singlePerson: $<HTMLInputElement>('singlePerson').checked,
    adaptive: $<HTMLInputElement>('adaptive').checked,
  };
}

function writeSettings(s: Settings): void {
  const freq = $<HTMLSelectElement>('detFreq');
  if (!Array.from(freq.options).some((o) => o.value === String(s.detFrequency))) {
    freq.add(new Option(String(s.detFrequency), String(s.detFrequency)));
  }
  $<HTMLSelectElement>('resolution').value = s.resolution;
  freq.value = String(s.detFrequency);
  $<HTMLInputElement>('singlePerson').checked = s.singlePerson;
  $<HTMLInputElement>('adaptive').checked = s.adaptive;
}

function engineOptions(s: Settings): Partial<EngineOptions> {
  return { detFrequency: s.detFrequency, singlePerson: s.singlePerson, adaptive: s.adaptive };
}

function sideOption(): Partial<EngineOptions> {
  return { fixedSide };
}

/** Runtime options go to the worker live; the resolution is applied when the camera starts. */
function pushOptions(): void {
  provider?.configure({ ...engineOptions(readSettings()), ...sideOption() });
}

function setRunningUi(on: boolean): void {
  $('start').toggleAttribute('disabled', on);
  $('stop').toggleAttribute('disabled', !on);
  $('resolution').toggleAttribute('disabled', on);
  $('profile').toggleAttribute('disabled', on);
}

// ---------------------------------------------------------------- main subject
/** Main subject. Keeps the same index while it stays tracked with enough keypoints (the tracker keeps
 * indices stable across frames); otherwise picks the person with the largest keypoint span. */
let primaryIdx: number | null = null;
function primaryPerson(out: FrameOut): PersonPose | undefined {
  const usable = (p: PersonPose) => p.keypoints.filter((k) => k !== null).length >= 5;
  if (primaryIdx !== null && out.persons[primaryIdx] && usable(out.persons[primaryIdx])) {
    return out.persons[primaryIdx];
  }
  let best: PersonPose | undefined;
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

function draw(out: FrameOut, main: PersonPose | undefined): void {
  if (!config) return;
  octx.clearRect(0, 0, overlay.width, overlay.height);
  const mirrorX = (x: number) => overlay.width - x;
  const names = config.skeleton.keypoint_names;
  out.persons.forEach((person) => {
    const isMain = person === main;
    octx.lineWidth = isMain ? 3 : 1.5;
    octx.strokeStyle = isMain ? '#3498db' : '#95a5a6';
    for (const [a, b] of config!.skeleton.edges) {
      const A = person.keypoints[a], B = person.keypoints[b];
      if (!A || !B || person.scores[a] === null || person.scores[b] === null) continue;
      octx.beginPath();
      octx.moveTo(mirrorX(A[0]), A[1]);
      octx.lineTo(mirrorX(B[0]), B[1]);
      octx.stroke();
    }
    person.keypoints.forEach((P, k) => {
      if (!P) return;
      octx.beginPath();
      octx.arc(mirrorX(P[0]), P[1], 3, 0, 2 * Math.PI);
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
      if (P) octx.fillText(`${value.toFixed(0)}°`, mirrorX(P[0]) + 8, P[1] - 8);
    }
  });
}

// ---------------------------------------------------------------- panel and feedback
function fmt(v: number | null | undefined): string {
  return v === null || v === undefined ? '–' : `${v.toFixed(1)}°`;
}

/** Escape HTML so config/angle strings (external to this app) cannot inject markup. */
function esc(s: string): string {
  return s.replace(/[&<>"']/g, (c) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[c] ?? c));
}

/** Replace a node's children with rows, escaping every interpolated string. */
function setTableBody(tbody: HTMLElement, rowsHtml: string[], emptyHtml: string): void {
  const html = rowsHtml.length ? rowsHtml.join('') : emptyHtml;
  // A <template> parses <tr>/<td> correctly; a <div> would drop the table tags.
  const template = document.createElement('template');
  template.innerHTML = html;
  tbody.textContent = '';
  tbody.append(template.content);
}

function updatePanel(person: PersonPose | undefined): void {
  const tbody = $('angles');
  if (!person || !rules) {
    setTableBody(tbody, [], '<tr><td colspan="5" class="muted">Sem pessoa detectada</td></tr>');
    return;
  }
  const rows: string[] = [];
  for (const joint of Object.keys(JOINT_PT)) {
    const d = `right ${joint}`, e = `left ${joint}`;
    if (!(d in person.angles) && !(e in person.angles)) continue;
    const romText = (name: string) => {
      const r = rules!.romOf(name);
      return r ? `${esc(r.min.toFixed(0))}–${esc(r.max.toFixed(0))}°` : '–';
    };
    const sym = limbSymmetry(person.angles[d] ?? null, person.angles[e] ?? null);
    rows.push(`<tr><td>${esc(JOINT_PT[joint])}</td><td>${esc(fmt(person.angles[d]))}</td><td>${esc(fmt(person.angles[e]))}</td>` +
      `<td>${romText(d)} / ${romText(e)}</td><td>${sym === null ? '–' : esc(sym.toFixed(0) + '%')}</td></tr>`);
  }
  setTableBody(tbody, rows, '<tr><td colspan="5" class="muted">Sem ângulos</td></tr>');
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
  // cancel the fade of the previous message, or it would dim this one before 1200 ms
  window.clearTimeout(flashTimer);
  flashTimer = window.setTimeout(() => { el.style.opacity = '0.6'; }, 1200);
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

async function loop(token: number): Promise<void> {
  if (!running || token !== loopToken || !provider || !rules) return;
  try {
    if (video.readyState >= 2) {
      const frameStarted = performance.now();
      // Preserve source camera aspect ratio via center-crop so 16:9 streams are not stretched into 4:3
      const vw = video.videoWidth || captureW;
      const vh = video.videoHeight || captureH;
      const targetAspect = captureW / captureH;
      const srcAspect = vw / vh;
      let sx = 0, sy = 0, sw = vw, sh = vh;
      if (srcAspect > targetAspect) {
        sw = Math.round(vh * targetAspect);
        sx = Math.round((vw - sw) / 2);
      } else if (srcAspect < targetAspect) {
        sh = Math.round(vw / targetAspect);
        sy = Math.round((vh - sh) / 2);
      }
      const tCanvas = performance.now();
      cctx.drawImage(video, sx, sy, sw, sh, 0, 0, captureW, captureH);
      const tPixels = performance.now();
      const rgba = cctx.getImageData(0, 0, captureW, captureH).data;
      const tConvert = performance.now();
      const img: ImageBgr = { data: rgbaToBgr(rgba, captureW, captureH), width: captureW, height: captureH };
      const tWorker = performance.now();
      const epoch = sessionEpoch;
      const out = await provider.process(img, performance.now() / 1000);
      const tResult = performance.now();
      if (collectFrameProfile) {
        window.__nevergearProfile?.push({
          canvas_ms: tPixels - tCanvas,
          pixel_readback_ms: tConvert - tPixels,
          rgba_to_bgr_ms: tWorker - tConvert,
          worker_roundtrip_ms: tResult - tWorker,
          model_pipeline_ms: out.processing_ms,
          frame_total_ms: tResult - frameStarted,
        });
      }
      if (!running || token !== loopToken) return;
      // reset, side change, stop or start during the await: this frame is stale, drop it, keep the loop
      if (epoch === sessionEpoch) {
        const person = primaryPerson(out);
        draw(out, person);
        updatePanel(person);
        if (person) {
          handleEvents(rules.update(person.angles));
          const heightMeters = Number($<HTMLInputElement>('subjectHeight')?.value ?? 1.75);
          const pts3d = person.keypoints_3d ?? liftPose2Dto3D(person.keypoints, heightMeters, prevZ3D);
          prevZ3D = pts3d.map((p) => (p ? p[2] : null));
          const kin3d = solveKinematics3D(pts3d, { scores: person.scores, provenance: 'estimated' });
          if (Object.keys(kin3d.joints).length > 0) {
            avatar?.updateFromKinematics3D(kin3d);
          } else {
            avatar?.updateFromAngles(person.angles);
          }
          if (person.muscle_dynamics) {
            $('avatar-status').textContent = `Estimativas musculares indisponíveis: ${person.muscle_dynamics.estimability.reasons[0]}`;
          }
          if (recordingDynamics) recordedSteps.push({ result: { contract: 1, persons: [person] } });
        } else {
          prevZ3D = undefined;
          avatar?.resetPose();
          avatar?.applyMuscleHeatmap({});
        }

        // real inference rate: completed frames per second, and the mean time per frame
        fpsCount += 1;
        msSum += out.processing_ms;
        msCount += 1;
        const now = performance.now();
        if (now - fpsSince >= 1000) {
          fps = (fpsCount * 1000) / (now - fpsSince);
          $('fpsValue').textContent = fps.toFixed(1);
          $('msValue').textContent = (msSum / msCount).toFixed(0);
          fpsCount = 0;
          msSum = 0;
          msCount = 0;
          fpsSince = now;
        }
        const s = readSettings();
        $('status').textContent = `Pessoas: ${out.persons.length} · lado visível: ${person?.visible_side ?? '–'} · ` +
          `inferência: ${out.processing_ms} ms · ${fps.toFixed(1)} quadros/s · ${lastBackend} · ` +
          `${captureW}x${captureH} · detector a cada ${s.detFrequency} · ${s.singlePerson ? '1 pessoa' : 'várias pessoas'}`;
      }
    }
  } catch (err) {
    stop();
    // a crashed worker is replaced by the next start (providerReady was cleared by onDeath)
    provider = null;
    $('status').textContent = `Erro na inferência: ${(err as Error).message}`;
    return;
  }
  // next frame only after this one is done: no queue builds up
  if (!running || token !== loopToken) return;
  window.requestAnimationFrame(() => { void loop(token); });
}

// ---------------------------------------------------------------- setup and controls
function setRepControls(cfg: BrowserConfig): void {
  const select = $<HTMLSelectElement>('repAngle');
  const options = cfg.angle_names.filter((n) => n.includes('knee') || n.includes('elbow') || n.includes('hip') || n.includes('shoulder'));
  select.textContent = '';
  for (const n of options) {
    const option = document.createElement('option');
    option.value = n;
    option.textContent = n;
    select.append(option);
  }
  if (options.includes('right knee')) {
    select.value = 'right knee';
  } else if (options.length > 0) {
    select.value = options[0];
  }
}

function makeRules(): MotionRules {
  const angle = $<HTMLSelectElement>('repAngle').value;
  const low = Number($<HTMLInputElement>('repLow').value);
  const high = Number($<HTMLInputElement>('repHigh').value);
  return new MotionRules({ angle, low, high }, {});
}

const configReady: Promise<BrowserConfig> = fetch('./data/config.json')
  .then((r) => r.json() as Promise<BrowserConfig>)
  .then((cfg) => {
    config = cfg;
    setRepControls(cfg);
    writeSettings(profileSettings(($<HTMLSelectElement>('profile').value as Profile), cfg));
    return cfg;
  });
configReady.catch((err: unknown) => { $('status').textContent = `Erro ao carregar a configuração: ${(err as Error).message}`; });

/** The worker is created once and keeps the models; it is reused by every start. */
function getProvider(cfg: BrowserConfig): Promise<PoseProvider> {
  if (!providerReady) {
    // a crashed worker drops the cached promise, so the next start creates a new worker
    providerReady = WorkerPoseProvider.create(cfg, () => { providerReady = null; })
      .then(({ provider: p, backend }) => {
        const heightMeters = Number($<HTMLInputElement>('subjectHeight')?.value ?? 1.75);
        p.calibrate(Number.isFinite(heightMeters) ? heightMeters : 1.75);
        lastBackend = backend;
        return p;
      })
      .catch((err: unknown) => { providerReady = null; throw err; });
  }
  return providerReady;
}

async function start(): Promise<void> {
  if (running || starting) return;
  starting = true;
  $('start').toggleAttribute('disabled', true);
  try {
    $('status').textContent = 'Carregando modelos...';
    const cfg = await configReady;
    const s = readSettings();
    const p = await getProvider(cfg);
    p.configure({ ...engineOptions(s), ...sideOption() });
    provider = p;

    const [w, h] = s.resolution.split('x').map(Number);
    setCaptureSize(w, h);
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: w, height: h }, audio: false });
    video.srcObject = stream;
    await video.play();
    fitCaptureToVideo(w, h);
    p.reset();
    rules = makeRules();
    // FPS and ms are measured from this start, not from the last run (the camera may have been off)
    fpsCount = 0;
    msSum = 0;
    msCount = 0;
    fps = 0;
    fpsSince = performance.now();
    $('fpsValue').textContent = '0.0';
    $('msValue').textContent = '–';
    sessionEpoch++;
    loopToken++;
    running = true;
    setRunningUi(true);
    void loop(loopToken);
  } catch (err) {
    stop();
    throw err;
  } finally {
    starting = false;
  }
}

function stop(): void {
  running = false;
  sessionEpoch++;
  loopToken++;
  primaryIdx = null;
  const activeStream = stream ?? (video.srcObject as MediaStream | null);
  activeStream?.getTracks().forEach((t) => t.stop());
  video.srcObject = null;
  stream = null;
  octx.clearRect(0, 0, overlay.width, overlay.height);
  setRunningUi(false);
  stopHeatmap();
  avatar?.resetPose();
  $('status').textContent = 'Parado.';
}

$('start').addEventListener('click', () => {
  start().catch((err: unknown) => { $('status').textContent = `Erro: ${(err as Error).message}`; });
});
$('stop').addEventListener('click', stop);
$('reset').addEventListener('click', () => {
  sessionEpoch++;
  rules = makeRules();
  provider?.reset();
  primaryIdx = null;
  $('reps').textContent = '0';
  updatePanel(undefined);
  stopHeatmap();
  avatar?.resetPose();
});
$('side').addEventListener('change', () => {
  fixedSide = $<HTMLSelectElement>('side').value;
  sessionEpoch++;
  provider?.configure(sideOption());
  provider?.reset();
  primaryIdx = null;
  rules = makeRules();
  $('reps').textContent = '0';
});
$('profile').addEventListener('change', () => {
  void configReady.then((cfg) => {
    writeSettings(profileSettings($<HTMLSelectElement>('profile').value as Profile, cfg));
    pushOptions();
  }, () => undefined);
});
for (const id of ['detFreq', 'singlePerson', 'adaptive']) {
  $(id).addEventListener('change', pushOptions);
}
$('repAngle').addEventListener('change', () => { sessionEpoch++; rules = makeRules(); $('reps').textContent = '0'; });
$('repLow').addEventListener('change', () => { sessionEpoch++; rules = makeRules(); $('reps').textContent = '0'; });
$('repHigh').addEventListener('change', () => { sessionEpoch++; rules = makeRules(); $('reps').textContent = '0'; });

// ---------------------------------------------------------------- MyoSuite 3D viewer (loaded on demand)
const AVATAR_BODY_URL = './models/myosuite/fullbody_muscles_skin.glb';

const syncVis = () => {
  avatar?.setVisibility({
    skin: $<HTMLInputElement>('showSkin').checked,
    muscles: $<HTMLInputElement>('showMuscles').checked,
    bones: $<HTMLInputElement>('showBones').checked,
  });
};
$('showSkin').addEventListener('change', syncVis);
$('showMuscles').addEventListener('change', syncVis);
$('showBones').addEventListener('change', syncVis);
$('regionFilter').addEventListener('change', () => {
  avatar?.setRegionFilter($<HTMLSelectElement>('regionFilter').value as BodyRegion);
});

$('recordDynamics').addEventListener('click', async () => {
  const btn = $('recordDynamics');
  if (!recordingDynamics) {
    recordedSteps = [];
    recordingDynamics = true;
    btn.textContent = 'Parar gravação';
    $('avatar-status').textContent = 'Gravando trajetória para diagnóstico biomecânico...';
    return;
  }
  recordingDynamics = false;
  btn.textContent = 'Gravar (análise)';
  if (!recordedSteps.length) {
    $('avatar-status').textContent = 'Nenhum quadro gravado. Inicie a câmera antes de gravar.';
    return;
  }
  $('avatar-status').textContent = `Calculando diagnóstico dinâmico (${recordedSteps.length} quadros)...`;
  try {
    const res = await fetch('/api/dynamics', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ fps: Math.max(5, Math.round(fps || 30)), steps: recordedSteps }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    if (!isMuscleDynamicsPayload(data)) {
      avatar?.clearMuscleHeatmap();
      $('avatar-status').textContent = 'Análise sem contrato de identificabilidade; nenhuma ativação ou força será exibida.';
      return;
    }
    playHeatmap(data);
  } catch (err: unknown) {
    $('avatar-status').textContent = `Erro na análise MuJoCo: ${(err as Error).message}`;
  }
});

/**
 * Loads the optional MyoSuite viewer when the user asks for it. Doing it at page load would send a HEAD
 * request that returns 404 whenever the GLB was not downloaded, which shows up as a console error.
 */
async function loadAvatar(): Promise<void> {
  if (avatar || avatarLoading) return;
  const statusEl = $('avatar-status');
  const btn = $<HTMLButtonElement>('loadAvatar');
  avatarLoading = true;
  btn.disabled = true;
  statusEl.textContent = 'Carregando modelo anatômico MyoSuite...';
  try {
    const head = await fetch(AVATAR_BODY_URL, { method: 'HEAD' });
    if (!head.ok) {
      statusEl.textContent = "Modelo 3D MyoSuite opcional não baixado. Rode 'npm run models:myosuite' em web_proto/.";
      return;
    }
    const { MyoSuiteViewer: Viewer } = await import('./avatar');
    const viewer = new Viewer($('avatar-stage'));
    if (!viewer.hasWebGL) {
      statusEl.textContent = 'WebGL indisponível neste navegador: o modelo 3D não foi carregado.';
      return;
    }
    try {
      const info = await viewer.load(AVATAR_BODY_URL);
      viewer.onSelect((pick) => {
        if (pick.kind === 'bone') {
          const load = pick.jointLoadN !== undefined ? ` · carga: ${pick.jointLoadN.toFixed(0)} N` : '';
          $('avatar-status').textContent = `Osso: ${pick.name}${load}`;
        } else {
          const act = pick.activation !== undefined ? ` · ativação: ${(pick.activation * 100).toFixed(0)}%` : '';
          $('avatar-status').textContent = `Músculo: ${pick.name}${act}`;
        }
      });
      // The region filter may have been changed while the model was loading; apply the current value.
      viewer.setRegionFilter($<HTMLSelectElement>('regionFilter').value as BodyRegion);
      avatar = viewer;
      syncVis(); // checkboxes may have changed while the model was loading
      statusEl.textContent = `MyoSuite pronto: ${info.joints} joints · ${info.muscles} músculos · ${info.bones} grupos ósseos.`;
    } catch (err) {
      viewer.dispose();
      throw err;
    }
  } catch (err: unknown) {
    statusEl.textContent = `Erro ao carregar MyoSuite: ${(err as Error).message}`;
  } finally {
    avatarLoading = false;
    btn.disabled = avatar !== null;
  }
}
$('loadAvatar').addEventListener('click', () => { void loadAvatar(); });
const sendCalibration = () => {
  const hEl = $<HTMLInputElement>('subjectHeight');
  const h = Number(hEl?.value ?? 1.75);
  try {
    localStorage.setItem('nevergear.heightM', String(h));
  } catch { /* ignore storage errors */ }
  if (provider && 'calibrate' in provider && typeof (provider as { calibrate?: (h: number) => void }).calibrate === 'function') {
    (provider as { calibrate: (h: number) => void }).calibrate(h);
  }
};
try {
  const savedH = localStorage.getItem('nevergear.heightM');
  if (savedH && $('subjectHeight')) $<HTMLInputElement>('subjectHeight').value = savedH;
} catch { /* ignore storage errors */ }
$('subjectHeight')?.addEventListener('change', sendCalibration);

// Auto-load the 3D avatar when the optional MyoSuite GLB is present on the server (no 404 in console when absent).
fetch('/api/myosuite/available')
  .then((r) => (r.ok ? r.json() : null))
  .then((d: { available?: boolean } | null) => { if (d?.available) void loadAvatar(); })
  .catch(() => undefined);

function stopHeatmap(): void {
  if (heatmapTimer === null) return;
  window.clearInterval(heatmapTimer);
  heatmapTimer = null;
}

function playHeatmap(payload: MuscleDynamicsPayload): void {
  const statusEl = $('avatar-status');
  if (!avatar) {
    statusEl.textContent = 'Carregue o modelo 3D antes de tocar um mapa de calor.';
    return;
  }
  stopHeatmap();
  avatar.clearMuscleHeatmap();
  if (!hasValidatedMuscleEstimates(payload)) {
    const reasons = payload.estimability.reasons.join(' ') ||
      'A origem não informa identificabilidade e validação independente das ativações.';
    statusEl.textContent = `Mapa muscular indisponível: ${reasons}`;
    return;
  }
  let idx = 0;
  const apply = () => {
    const f = payload.frames[idx % payload.frames.length];
    const estimates = f.estimates;
    if (!estimates) return;
    const colored = avatar?.applyMuscleHeatmap(estimates.activations, estimates.joint_loads_N) ?? 0;
    const peakLoad = estimates.joint_loads_N
      ? Object.entries(estimates.joint_loads_N).sort((a, b) => b[1] - a[1])[0]
      : null;
    statusEl.textContent = `Mapa de calor (${payload.model}) · t=${f.time.toFixed(2)}s · ` +
      `${colored} músculos ativos` + (peakLoad ? ` · carga pico ${peakLoad[0]}: ${peakLoad[1].toFixed(0)} N` : '');
    idx += 1;
  };
  apply();
  heatmapTimer = window.setInterval(apply, Math.max(33, Math.round(1000 / (payload.fps || 30))));
}

$('heatmapFile').addEventListener('change', async () => {
  const file = $<HTMLInputElement>('heatmapFile').files?.[0];
  if (!file) return;
  try {
    const payload: unknown = JSON.parse(await file.text());
    if (!isMuscleDynamicsPayload(payload)) {
      $('avatar-status').textContent = 'JSON inválido: esperado o contrato de dinâmica muscular com estimabilidade e diagnósticos.';
      return;
    }
    playHeatmap(payload);
  } catch (err: unknown) {
    $('avatar-status').textContent = `Não foi possível ler o JSON: ${(err as Error).message}`;
  }
});
