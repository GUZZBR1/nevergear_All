/*
 * Pose engine in a Web Worker: onnxruntime-web (WebGPU when the worker gets an adapter, WASM otherwise),
 * the rtmlib port and the Sports2D per-frame pipeline. The UI thread sends BGR frames and gets FrameOut
 * back, so inference never blocks the page or the canvas. Built to browser/worker.js by `npm run build`.
 */

import { BrowserConfig, FrameOut, FrameSession, PoseEngine } from './engine';
import { ImageBgr, RuntimeLike, SessionLike } from './rtmlib';
import { WorkerRequest, WorkerResponse } from './provider';
import { CausalWindowBuffer, h36MToSports2D3D, refineLifted3DWith2DRays, sports2DToH36MFrame } from './lifterOnnx';
import { cropBgrToRgb288, HMR_INPUT_SIZE, hmrCliffCond, hmrCropBox, mhr70ToSports2D2D, mhr70ToSports2D3D } from './instantHmr';
import { solveKinematics3D } from './kinematics3d';
import { MujocoMuscleEngine } from './mujocoDynamics';

interface WorkerScope {
  postMessage(message: WorkerResponse, transfer?: Transferable[]): void;
  onmessage: ((event: MessageEvent<WorkerRequest>) => void) | null;
}
const scope = self as unknown as WorkerScope;

let engine: PoseEngine | null = null;
let session = new FrameSession();
let lifterSession: SessionLike | null = null;
let hmrSession: SessionLike | null = null;
let mhrBodySession: SessionLike | null = null;
let hmrLastBbox: [number, number, number, number] | null = null;
let hmrFrameCnt = 0;
const hmrRgbBuf = new Uint8Array(HMR_INPUT_SIZE * HMR_INPUT_SIZE * 3);
let lifterRt: RuntimeLike | null = null;
const lifterBuf = new CausalWindowBuffer(27, 3);
let muscleEngine: MujocoMuscleEngine | null = null;
let subjectHeightM = 1.75;
const profileEnabled = new URL(self.location.href).searchParams.has('profile');
const profiledSessions: SessionLike[] = [];
const gpuProfileRows: Array<Record<string, unknown>> = [];
let profiledFrames = 0;
let profilingFlushed = false;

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
  if (profileEnabled) {
    ort.env.logLevel = 'verbose';
    ort.env.webgpu.profiling = {
      mode: 'default',
      ondata: (row) => gpuProfileRows.push({
        kernelType: row.kernelType,
        kernelName: row.kernelName,
        programName: row.programName,
        durationMs: row.endTime - row.startTime,
        inputsMetadata: row.inputsMetadata,
        outputsMetadata: row.outputsMetadata,
      }),
    };
  }
}

async function createSessions(ort: Ort, cfg: BrowserConfig, base: URL, providers: Array<'webgpu' | 'wasm'>): Promise<{ detectorSession: SessionLike; poseSession: SessionLike }> {
  const options: import('onnxruntime-web').InferenceSession.SessionOptions = { executionProviders: providers };
  const flags = new URL(self.location.href).searchParams;
  if (profileEnabled) options.enableProfiling = true;
  if (flags.has('graph') && providers.length === 1 && providers[0] === 'webgpu') options.enableGraphCapture = true;
  const graphOptimizationLevel = flags.get('opt');
  if (graphOptimizationLevel && ['disabled', 'basic', 'extended', 'layout', 'all'].includes(graphOptimizationLevel)) {
    options.graphOptimizationLevel = graphOptimizationLevel as 'disabled' | 'basic' | 'extended' | 'layout' | 'all';
  }
  const create = (file: string) => ort.InferenceSession.create(new URL(file, base).href, options);
  const detectorSession = await create(cfg.models.detector.file);
  try {
    const poseSession = await create(cfg.models.pose.file);
    if (profileEnabled) profiledSessions.push(detectorSession as unknown as SessionLike, poseSession as unknown as SessionLike);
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
  if (providers[0] === 'webgpu' && new URL(self.location.href).searchParams.has('mixed')) providers = ['webgpu', 'wasm'];
  let ort = await loadOrt(providers[0] === 'webgpu');
  configureEnv(ort, base);
  let sessions: { detectorSession: SessionLike; poseSession: SessionLike };
  try {
    sessions = await createSessions(ort, cfg, base, providers);
  } catch (err) {
    // a WebGPU adapter can exist and still fail to build a session (driver, shader, memory): retry on WASM
    // so Start never stalls. Log the exact reason so users/devs can diagnose WebGPU fallback.
    console.warn('[Nevergear] WebGPU session failed, falling back to WASM:', err);
    if (providers[0] !== 'webgpu') throw err;
    providers = ['wasm'];
    ort = await loadOrt(false);
    configureEnv(ort, base);
    sessions = await createSessions(ort, cfg, base, providers);
  }
  console.info('ORT_SESSION_DIAGNOSTICS', JSON.stringify({
    model: 'detector+pose', providers, profile: profileEnabled,
    graphCapture: new URL(self.location.href).searchParams.has('graph'),
    graphOptimizationLevel: new URL(self.location.href).searchParams.get('opt') ?? 'all',
    wasmThreads: ort.env.wasm.numThreads,
  }));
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

async function flushProfilingAfterFrame(): Promise<void> {
  if (!profileEnabled || profilingFlushed || ++profiledFrames < 60) return;
  profilingFlushed = true;
  const groups = new Map<string, { count: number; sumMs: number; inputs: unknown; outputs: unknown }>();
  for (const row of gpuProfileRows) {
    const key = `${row.kernelType}:${row.programName}:${row.kernelName}`;
    const group = groups.get(key) ?? { count: 0, sumMs: 0, inputs: row.inputsMetadata, outputs: row.outputsMetadata };
    group.count += 1;
    group.sumMs += Number(row.durationMs) || 0;
    groups.set(key, group);
  }
  console.info('ORT_WEBGPU_PROFILE_SUMMARY', JSON.stringify([...groups.entries()].map(([kernel, value]) => ({ kernel, ...value }))));
  for (const session of profiledSessions) {
    try {
      await (session as SessionLike & { endProfiling?: () => Promise<unknown> }).endProfiling?.();
    } catch (err) {
      console.warn('[Nevergear] Could not close ORT profiling session:', errorText(err));
    }
  }
}

async function init(msg: Extract<WorkerRequest, { type: 'init' }>): Promise<void> {
  try {
    const models = await loadModels(msg.cfg);
    engine = new PoseEngine(msg.cfg, models, msg.options);
    session = new FrameSession();
    lifterBuf.reset();
    lifterRt = models.rt;
    lifterSession = null;
    const base = new URL('./', self.location.href);
    // Probe WebGPU independently for InstantHMR so a YOLOX/RTMPose WebGPU fallback never forces InstantHMR onto WASM!
    const hmrProviders = await pickProviders();
    if (hmrProviders[0] === 'webgpu' && new URL(self.location.href).searchParams.has('mixed')) hmrProviders.push('wasm');
    const hmrOrt = hmrProviders[0] === 'webgpu' ? await loadOrt(true) : (models.rt as unknown as Ort);
    configureEnv(hmrOrt, base);
    hmrSession = null;
    mhrBodySession = null;
    let hmrBackend = hmrProviders[0];
    try {
      const options: import('onnxruntime-web').InferenceSession.SessionOptions = { executionProviders: hmrProviders };
      const flags = new URL(self.location.href).searchParams;
      if (profileEnabled) options.enableProfiling = true;
      if (flags.has('graph') && hmrProviders.length === 1 && hmrProviders[0] === 'webgpu') options.enableGraphCapture = true;
      const graphOptimizationLevel = flags.get('opt');
      if (graphOptimizationLevel && ['disabled', 'basic', 'extended', 'layout', 'all'].includes(graphOptimizationLevel)) {
        options.graphOptimizationLevel = graphOptimizationLevel as 'disabled' | 'basic' | 'extended' | 'layout' | 'all';
      }
      hmrSession = (await hmrOrt.InferenceSession.create(new URL('./models/instanthmr.onnx', base).href, options)) as unknown as SessionLike;
      mhrBodySession = (await hmrOrt.InferenceSession.create(new URL('./models/mhr_body.onnx', base).href, options)) as unknown as SessionLike;
      if (profileEnabled) profiledSessions.push(hmrSession, mhrBodySession);
      lifterRt = hmrOrt as unknown as RuntimeLike;
    } catch (err) {
      await (hmrSession as (SessionLike & { release?: () => Promise<void> }) | null)?.release?.().catch(() => undefined);
      await (mhrBodySession as (SessionLike & { release?: () => Promise<void> }) | null)?.release?.().catch(() => undefined);
      hmrSession = null;
      mhrBodySession = null;
      if (hmrProviders[0] === 'webgpu') {
        console.warn('[Nevergear] InstantHMR WebGPU failed, falling back to WASM:', err);
        hmrBackend = 'wasm';
        try {
          const wasmOrt = models.rt as unknown as Ort;
          const wasmOptions: import('onnxruntime-web').InferenceSession.SessionOptions = { executionProviders: ['wasm'] };
          if (profileEnabled) wasmOptions.enableProfiling = true;
          hmrSession = (await wasmOrt.InferenceSession.create(new URL('./models/instanthmr.onnx', base).href, wasmOptions)) as unknown as SessionLike;
          mhrBodySession = (await wasmOrt.InferenceSession.create(new URL('./models/mhr_body.onnx', base).href, wasmOptions)) as unknown as SessionLike;
          if (profileEnabled) profiledSessions.push(hmrSession, mhrBodySession);
          lifterRt = wasmOrt as unknown as RuntimeLike;
        } catch {
          hmrSession = null;
          mhrBodySession = null;
        }
      } else {
        hmrSession = null;
        mhrBodySession = null;
      }
    }
    // Fallback 3D lifter (only loaded if InstantHMR is absent)
    lifterSession = null;
    if (!hmrSession) {
      try {
        const url = new URL('./models/motionagformer_xs.onnx', base).href;
        const ort = models.rt as unknown as Ort;
        lifterSession = (await ort.InferenceSession.create(url, { executionProviders: ['wasm'] })) as unknown as SessionLike;
      } catch {
        lifterSession = null;
      }
    }
    console.info('ORT_SESSION_DIAGNOSTICS', JSON.stringify({
      model: 'InstantHMR+mhr-body', backend: hmrBackend, profile: profileEnabled,
      graphCapture: new URL(self.location.href).searchParams.has('graph'),
      graphOptimizationLevel: new URL(self.location.href).searchParams.get('opt') ?? 'all',
    }));
    // Optional client-side MuJoCo WASM musculoskeletal dynamics engine (416 muscles)
    muscleEngine = await MujocoMuscleEngine.load(base);
    const suffix = (hmrSession ? ` + InstantHMR 3D (${hmrBackend})` : lifterSession ? ' + MotionAGFormer-XS 3D' : '') + (muscleEngine ? ' + MuJoCo WASM' : '');
    scope.postMessage({ type: 'ready', backend: `${models.backend}${suffix}` });
  } catch (err) {
    scope.postMessage({ type: 'error', message: errorText(err) });
  }
}

async function frame(msg: Extract<WorkerRequest, { type: 'frame' }>): Promise<void> {
  try {
    if (!engine) throw new Error('models are not loaded');
    const img: ImageBgr = { data: new Uint8Array(msg.data), width: msg.width, height: msg.height };

    // Fast path: when InstantHMR is active and we have a recent bbox, skip redundant RTMPose 2D
    // on 14/15 frames and run InstantHMR + mhr-body + MuJoCo WASM directly!
    if (hmrSession && mhrBodySession && lifterRt) {
      const t0 = performance.now();
      let bbox = hmrLastBbox;
      let out: FrameOut;
      if (!bbox || hmrFrameCnt % 15 === 0) {
        out = await engine.processFrame(img, session, msg.timestamp);
        if (out.persons.length > 0) {
          const p0 = out.persons[0];
          let x1 = Infinity, y1 = Infinity, x2 = -Infinity, y2 = -Infinity;
          for (let i = 0; i < p0.keypoints.length; i++) {
            const k = p0.keypoints[i];
            if (!k || (p0.scores[i] ?? 0) < 0.2) continue;
            if (k[0] < x1) x1 = k[0];
            if (k[1] < y1) y1 = k[1];
            if (k[0] > x2) x2 = k[0];
            if (k[1] > y2) y2 = k[1];
          }
          bbox = x2 > x1 && y2 > y1 ? [x1, y1, x2, y2] : null;
        } else {
          bbox = null;
        }
      } else {
        out = {
          contract: 1,
          processing_ms: 0,
          frame_shape: [msg.height, msg.width],
          persons: [{ id: 0, keypoints: new Array(22).fill(null), scores: new Array(22).fill(null), angles: {}, visible_side: 'auto' }],
        };
      }
      hmrFrameCnt += 1;

      if (bbox && out.persons.length > 0) {
        const p = out.persons[0];
        const crop = hmrCropBox(bbox);
        cropBgrToRgb288(img, crop, hmrRgbBuf);
        const cliff = hmrCliffCond(bbox, msg.width, msg.height);
        const cropBoxArr = new Float32Array([crop.x0, crop.y0, crop.x0 + crop.size, crop.y0 + crop.size]);
        const f = Math.max(msg.width, msg.height);
        const camArr = new Float32Array([f, msg.width * 0.5, msg.height * 0.5]);
        const TensorCtor = lifterRt.Tensor as unknown as new (type: string, data: ArrayBufferView, dims: number[]) => unknown;
        const hmrOut = await hmrSession.run({
          image: new TensorCtor('uint8', hmrRgbBuf, [1, HMR_INPUT_SIZE, HMR_INPUT_SIZE, 3]),
          cliff_cond: new lifterRt.Tensor('float32', cliff, [1, 3]),
          crop_box: new lifterRt.Tensor('float32', cropBoxArr, [1, 4]),
          cam: new lifterRt.Tensor('float32', camArr, [1, 3]),
        });
        const mhrParams = hmrOut[hmrSession.outputNames[0]].data as Float32Array;
        const shapeParams = hmrOut[hmrSession.outputNames[1]].data as Float32Array;
        const joints2dNorm = hmrOut[hmrSession.outputNames[3]].data as Float32Array;
        const kpts2d = mhr70ToSports2D2D(joints2dNorm, crop);
        const angleOut = engine.anglesFromKeypoints(kpts2d);
        p.angles = angleOut.angles;
        p.visible_side = angleOut.visibleSide;
        // Update bbox from InstantHMR's own 2D keypoints for the next frame
        let nx1 = Infinity, ny1 = Infinity, nx2 = -Infinity, ny2 = -Infinity;
        for (const k of kpts2d) {
          if (!k) continue;
          if (k[0] < nx1) nx1 = k[0];
          if (k[1] < ny1) ny1 = k[1];
          if (k[0] > nx2) nx2 = k[0];
          if (k[1] > ny2) ny2 = k[1];
        }
        hmrLastBbox = nx2 > nx1 && ny2 > ny1 ? [nx1, ny1, nx2, ny2] : null;
        p.keypoints = kpts2d;
        // InstantHMR provides no per-joint confidence. Do not reuse RTMPose scores or invent a value.
        p.scores = new Array(22).fill(null);

        const bodyOut = await mhrBodySession.run({
          mhr_params: new lifterRt.Tensor('float32', mhrParams, [1, 204]),
          shape_params: new lifterRt.Tensor('float32', shapeParams, [1, 45]),
        });
        const joints3d70 = bodyOut[mhrBodySession.outputNames[0]].data as Float32Array;
        p.keypoints_3d = mhr70ToSports2D3D(joints3d70);
        if (muscleEngine) {
          const kin = solveKinematics3D(p.keypoints_3d, { provenance: 'estimated' });
          p.muscle_dynamics = muscleEngine.step(kin, msg.timestamp);
        }
      } else {
        hmrLastBbox = null;
        muscleEngine?.reset();
      }
      out.processing_ms = performance.now() - t0;
      await flushProfilingAfterFrame();
      scope.postMessage({ type: 'result', id: msg.id, out });
      return;
    }

    const out: FrameOut = await engine.processFrame(img, session, msg.timestamp);
    if (lifterSession && lifterRt && out.persons.length > 0) {
      const tLift0 = performance.now();
      const p = out.persons[0];
      const h36mFrame = sports2DToH36MFrame(p.keypoints, p.scores, msg.width, msg.height, 3);
      const win = lifterBuf.push(h36mFrame);
      const inName = lifterSession.inputNames[0];
      const outName = lifterSession.outputNames[0];
      const feeds: Record<string, unknown> = { [inName]: new lifterRt.Tensor('float32', win, [1, 27, 17, 3]) };
      const res = await lifterSession.run(feeds);
      const outData = res[outName].data as Float32Array;
      // Strictly causal: extract ONLY the last frame (index 26)
      const lastFrame = outData.subarray(26 * 17 * 3, 27 * 17 * 3);
      const raw3d = h36MToSports2D3D(lastFrame, p.keypoints, subjectHeightM);
      p.keypoints_3d = refineLifted3DWith2DRays(raw3d, p.keypoints, p.scores, subjectHeightM);
      if (muscleEngine) {
        const kin = solveKinematics3D(p.keypoints_3d, { scores: p.scores, provenance: 'estimated' });
        p.muscle_dynamics = muscleEngine.step(kin, msg.timestamp);
      }
      // Include 3D lifter + MuJoCo time in processing_ms so the UI reports true end-to-end worker latency
      out.processing_ms += performance.now() - tLift0;
    } else if (out.persons.length === 0) {
      lifterBuf.reset();
      muscleEngine?.reset();
    }
    await flushProfilingAfterFrame();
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
    case 'calibrate':
      if (typeof msg.heightMeters === 'number' && Number.isFinite(msg.heightMeters) && msg.heightMeters >= 1.0 && msg.heightMeters <= 2.4) {
        subjectHeightM = msg.heightMeters;
      }
      break;
    case 'reset':
      session = new FrameSession();
      engine?.tracker.reset();
      lifterBuf.reset();
      muscleEngine?.reset();
      hmrLastBbox = null;
      hmrFrameCnt = 0;
      break;
  }
};
