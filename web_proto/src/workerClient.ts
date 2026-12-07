/*
 * UI-thread side of the pose worker: a PoseProvider whose calls are messages to worker.ts.
 * Frames are transferred (not copied), and the app keeps one frame in flight at a time.
 */

import type { BrowserConfig, EngineOptions, FrameOut } from './engine';
import type { ImageBgr } from './rtmlib';
import type { PoseProvider, WorkerRequest, WorkerResponse } from './provider';

interface Waiter<T> {
  resolve: (value: T) => void;
  reject: (err: Error) => void;
}

export class WorkerPoseProvider implements PoseProvider {
  private nextId = 1;
  private readonly pending = new Map<number, Waiter<FrameOut>>();
  private ready: Waiter<string> | null = null;

  private constructor(private readonly worker: Worker) {
    worker.onmessage = (event: MessageEvent<WorkerResponse>) => this.onMessage(event.data);
    worker.onerror = (event: ErrorEvent) => this.rejectAll(new Error(event.message || 'worker error'));
  }

  /** Starts the worker and loads the models there. Resolves with the backend name once ready. */
  static create(cfg: BrowserConfig): Promise<{ provider: WorkerPoseProvider; backend: string }> {
    const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
    const provider = new WorkerPoseProvider(worker);
    return new Promise((resolve, reject) => {
      provider.ready = {
        resolve: (backend) => resolve({ provider, backend }),
        reject: (err) => { worker.terminate(); reject(err); },
      };
      provider.post({ type: 'init', cfg, options: {} });
    });
  }

  process(img: ImageBgr, timestamp: number): Promise<FrameOut> {
    const id = this.nextId++;
    const data = img.data.buffer as ArrayBuffer;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.post({ type: 'frame', id, data, width: img.width, height: img.height, timestamp }, [data]);
    });
  }

  configure(options: Partial<EngineOptions>): void {
    this.post({ type: 'configure', options });
  }

  reset(): void {
    this.post({ type: 'reset' });
  }

  private post(msg: WorkerRequest, transfer: Transferable[] = []): void {
    this.worker.postMessage(msg, transfer);
  }

  private onMessage(msg: WorkerResponse): void {
    if (msg.type === 'ready') {
      this.ready?.resolve(msg.backend);
      this.ready = null;
    } else if (msg.type === 'result') {
      const waiter = this.pending.get(msg.id);
      this.pending.delete(msg.id);
      waiter?.resolve(msg.out);
    } else if (msg.id !== undefined && this.pending.has(msg.id)) {
      const waiter = this.pending.get(msg.id)!;
      this.pending.delete(msg.id);
      waiter.reject(new Error(msg.message));
    } else if (this.ready) {
      this.ready.reject(new Error(msg.message));
      this.ready = null;
    } else {
      this.rejectAll(new Error(msg.message));
    }
  }

  private rejectAll(err: Error): void {
    for (const waiter of this.pending.values()) waiter.reject(err);
    this.pending.clear();
    if (this.ready) {
      this.ready.reject(err);
      this.ready = null;
    }
  }
}
