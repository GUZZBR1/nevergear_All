/*
 * Pose engine in a Web Worker: onnxruntime-web (WebGPU when the worker gets an adapter, WASM otherwise),
 * the rtmlib port and the Sports2D per-frame pipeline. The UI thread sends BGR frames and gets FrameOut
 * back, so inference never blocks the page or the canvas. Built to browser/worker.js by `npm run build`.
 */

import { BrowserConfig, FrameOut, FrameSession, PoseEngine } from './engine';
import { ImageBgr, RuntimeLike, SessionLike } from './rtmlib';
import { WorkerRequest, WorkerResponse } from './provider';

interface WorkerScope {
  postMessage(message: WorkerResponse, transfer?: Transferable[]): void;
  onmessage: ((event: MessageEvent<WorkerRequest>) => void) | null;
}
const scope = self as unknown as WorkerScope;

let engine: PoseEngine | null = null;
let session = new FrameSession();

/** WebGPU when the browser exposes an adapter to the worker, otherwise WASM. */
async function pickProviders(): Promise<Array<'webgpu' | 'wasm'>> {
  const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu;
  if (!gpu) return ['wasm'];
  try {
    return (await gpu.requestAdapter()) ? ['webgpu'] : ['wasm'];
  } catch {
    return ['wasm'];
  }
}

type Ort = typeof import('onnxruntime-web');

/**
 * Only the /webgpu entry registers the WebGPU execution provider, so it is loaded for WebGPU sessions alone.
 * It also pulls the Asyncify runtime, which CPU sessions do not need: they use the default entry.
 */
async function loadOrt(webgpu: boolean): Promise<Ort> {
  const mod = webgpu ? await import('onnxruntime-web/webgpu') : await import('onnxruntime-web');
  return mod as unknown as Ort;
}

function configureEnv(ort: Ort, base: URL): void {
  // absolute URLs: this worker is served from /browser/worker.js, next to ./ort/ and ./models/
  ort.env.wasm.wasmPaths = new URL('./ort/', base).href;
  // threads need cross-origin isolation (COOP/COEP headers, set by web_proto/server.py for /browser)
  ort.env.wasm.numThreads = crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
}

async function createSessions(ort: Ort, cfg: BrowserConfig, base: URL, providers: Array<'webgpu' | 'wasm'>): Promise<{ detectorSession: SessionLike; poseSession: SessionLike }> {
  const create = (file: string) => ort.InferenceSession.create(new URL(file, base).href, { executionProviders: providers });
  const detectorSession = await create(cfg.models.detector.file);
  try {
    const poseSession = await create(cfg.models.pose.file);
    return {
      detectorSession: detectorSession as unknown as SessionLike,
      poseSession: poseSession as unknown as SessionLike,
    };
  } catch (err) {
    // do not keep the detector on the GPU when the pose session fails: the caller may retry on WASM
    await detectorSession.release();
    throw err;
  }
}

async function loadModels(cfg: BrowserConfig): Promise<{ rt: RuntimeLike; detectorSession: SessionLike; poseSession: SessionLike; backend: string }> {
  const base = new URL('./', self.location.href);
  let providers = await pickProviders();
  let ort = await loadOrt(providers[0] === 'webgpu');
  configureEnv(ort, base);
  let sessions: { detectorSession: SessionLike; poseSession: SessionLike };
  try {
    sessions = await createSessions(ort, cfg, base, providers);
  } catch (err) {
    // a WebGPU adapter can exist and still fail to build a session (driver, shader, memory): retry on WASM
    // so Start never stalls. A failure on WASM is final.
    if (providers[0] !== 'webgpu') throw err;
    providers = ['wasm'];
    ort = await loadOrt(false);
    configureEnv(ort, base);
    sessions = await createSessions(ort, cfg, base, providers);
  }
  return {
    rt: ort as unknown as RuntimeLike,
    detectorSession: sessions.detectorSession,
    poseSession: sessions.poseSession,
    backend: `${providers[0]}, ${ort.env.wasm.numThreads} thread(s)`,
  };
}

function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

async function init(msg: Extract<WorkerRequest, { type: 'init' }>): Promise<void> {
  try {
    const models = await loadModels(msg.cfg);
    engine = new PoseEngine(msg.cfg, models, msg.options);
    session = new FrameSession();
    scope.postMessage({ type: 'ready', backend: models.backend });
  } catch (err) {
    scope.postMessage({ type: 'error', message: errorText(err) });
  }
}

async function frame(msg: Extract<WorkerRequest, { type: 'frame' }>): Promise<void> {
  try {
    if (!engine) throw new Error('models are not loaded');
    const img: ImageBgr = { data: new Uint8Array(msg.data), width: msg.width, height: msg.height };
    const out: FrameOut = await engine.processFrame(img, session, msg.timestamp);
    scope.postMessage({ type: 'result', id: msg.id, out });
  } catch (err) {
    scope.postMessage({ type: 'error', id: msg.id, message: errorText(err) });
  }
}

scope.onmessage = (event: MessageEvent<WorkerRequest>) => {
  const msg = event.data;
  switch (msg.type) {
    case 'init':
      void init(msg);
      break;
    case 'frame':
      void frame(msg);
      break;
    case 'configure':
      engine?.configure(msg.options);
      break;
    case 'reset':
      session = new FrameSession();
      engine?.tracker.reset();
      break;
  }
};
