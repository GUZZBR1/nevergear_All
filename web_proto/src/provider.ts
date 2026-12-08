/*
 * Pose backend contract. The app only talks to PoseProvider: frames in, FrameOut out, where every person
 * carries the PersonPose fields (keypoints, scores, angles, visible_side) read by poseMath and rules.
 * The default provider is the rtmlib port running in a Web Worker (worker.ts, client: workerClient.ts).
 * A lighter fallback (e.g. a MediaPipe lite provider, for PCs still under 12 FPS in WASM) only has to
 * implement PoseProvider and be created in place of WorkerPoseProvider.
 */

import type { BrowserConfig, EngineOptions, FrameOut } from './engine';
import type { ImageBgr } from './rtmlib';

export interface PoseProvider {
  /** One frame: BGR image and timestamp in seconds (the clock of the One Euro smoothing). */
  process(img: ImageBgr, timestamp: number): Promise<FrameOut>;
  /** Partial update of the runtime options, effective from the next frame. */
  configure(options: Partial<EngineOptions>): void;
  /** Clears the per-stream state (tracking memory and smoothing filters). */
  reset(): void;
}

/** UI thread -> worker.ts */
export type WorkerRequest =
  | { type: 'init'; cfg: BrowserConfig; options: Partial<EngineOptions> }
  | { type: 'frame'; id: number; data: ArrayBuffer; width: number; height: number; timestamp: number }
  | { type: 'configure'; options: Partial<EngineOptions> }
  | { type: 'calibrate'; heightMeters?: number }
  | { type: 'reset' };

/** worker.ts -> UI thread */
export type WorkerResponse =
  | { type: 'ready'; backend: string }
  | { type: 'result'; id: number; out: FrameOut }
  | { type: 'error'; id?: number; message: string };
