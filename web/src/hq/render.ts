/**
 * A pool of HQ synthesis workers (`render-worker.js`): each renders one coded channel of a window at a time.
 * Renders wait in the pool's queue until a worker is free, so a worker holds one render at most: a worker that
 * crashes fails only the render it holds (and so the decode it belongs to), is terminated, and the queue goes
 * to the workers left, or, once none is left, to each render's own fallback on the caller's thread.
 */

import { type HelperFault, startHelper } from './spawn.js';

interface Task {
  readonly head: Float32Array<ArrayBuffer>;
  readonly gains: Float32Array<ArrayBuffer> | null;
  readonly from: number;
  readonly to: number;
  /** The same render on the caller's thread, for when no worker is left. */
  readonly local: () => Float32Array;
  resolve(samples: Float32Array): void;
  reject(e: Error): void;
}

interface Slot {
  readonly worker: Worker;
  memory: number;
  task: Task | null;
}

export class RenderPool {
  private slots: Slot[];
  private readonly queue: Task[] = [];
  private stopped = false;
  /** Called when a crash leaves no worker (with why). */
  onEmpty: ((why: string) => void) | null = null;
  /** Called when a worker crashes and others are left (with why). */
  onShrink: ((why: string) => void) | null = null;

  private constructor(workers: Worker[]) {
    this.slots = workers.map((worker) => ({ worker, memory: 0, task: null }));
    for (const slot of this.slots) {
      slot.worker.addEventListener('message', (e: MessageEvent) => {
        const m = e.data as { type: string; samples?: Float32Array; message?: string; memory?: number };
        if (m.memory !== undefined) slot.memory = m.memory;
        const task = slot.task;
        slot.task = null;
        if (task) {
          if (m.type === 'done' && m.samples) task.resolve(m.samples);
          else task.reject(new Error(`render: ${m.message ?? 'failed'}`));
        }
        this.pump();
      });
      slot.worker.addEventListener('error', (e: ErrorEvent) => {
        e.preventDefault();
        this.crash(slot, `a render worker failed (${e.message || 'unknown error'})`);
      });
    }
  }

  /** Starts `count` workers from `url`, each with the module at `wasmUrl`; on any failure none is left. */
  static async create(url: string, count: number, wasmUrl: string, timeoutMs: number, fault: HelperFault = {}): Promise<RenderPool> {
    const init = (k: number): unknown => ({
      type: 'init',
      wasmUrl,
      stall: fault.stall ?? false,
      crashAfter: k === 0 ? (fault.crashAfter ?? null) : null,
    });
    return new RenderPool(await startHelper(url, count, init, timeoutMs));
  }

  private crash(slot: Slot, why: string): void {
    if (!this.slots.includes(slot)) return;
    this.slots = this.slots.filter((s) => s !== slot);
    slot.worker.terminate();
    slot.task?.reject(new Error(why));
    slot.task = null;
    // The queue first goes on (to the workers left, or here).
    this.pump();
    if (this.slots.length === 0) this.onEmpty?.(why);
    else this.onShrink?.(why);
  }

  /** Hands queued renders to free workers; with no worker left, runs them on this thread. */
  private pump(): void {
    if (this.stopped) return;
    if (this.slots.length === 0) {
      for (const task of this.queue.splice(0)) {
        try {
          task.resolve(task.local());
        } catch (e) {
          task.reject(e instanceof Error ? e : new Error(String(e)));
        }
      }
      return;
    }
    for (const slot of this.slots) {
      if (slot.task !== null) continue;
      const task = this.queue.shift();
      if (task === undefined) return;
      slot.task = task;
      const { head, gains, from, to } = task;
      const transfer = gains ? [head.buffer, gains.buffer] : [head.buffer];
      slot.worker.postMessage({ type: 'render', head, gains, from, to }, transfer);
    }
  }

  /** Workers running. */
  get size(): number {
    return this.slots.length;
  }

  /** Each worker's WebAssembly memory size, as last reported. */
  get memoryBytes(): number[] {
    return this.slots.map((s) => s.memory);
  }

  /**
   * Samples `from..to` of one coded channel's synthesis: `head` is `[frame][2050]`, `gains` `[frame][1025]`
   * when the channel has the post-filter. Both buffers may be transferred: the caller must not use them
   * again. `local` renders the same on the caller's thread, used when no worker is left.
   */
  render(head: Float32Array<ArrayBuffer>, gains: Float32Array<ArrayBuffer> | null, from: number, to: number, local: () => Float32Array): Promise<Float32Array> {
    if (this.stopped) return Promise.reject(new Error('the render workers were stopped'));
    return new Promise((resolve, reject) => {
      this.queue.push({ head, gains, from, to, local, resolve, reject });
      // A microtask later, so a caller that queues several renders sees them all start.
      queueMicrotask(() => this.pump());
    });
  }

  destroy(): void {
    this.stopped = true;
    const why = new Error('the render workers were stopped');
    for (const task of this.queue.splice(0)) task.reject(why);
    for (const s of this.slots) {
      s.task?.reject(why);
      s.task = null;
      s.worker.terminate();
    }
    this.slots = [];
  }
}
