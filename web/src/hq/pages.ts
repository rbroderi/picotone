/**
 * A pool of cx2 page workers (`cx2-worker.js`) that range-decode an HQ file's pages ahead of the engine, so
 * cx2 runs beside the network and the post stage instead of on the engine's own thread. A decode opens a
 * {@link PageJob}: its pages are dealt round-robin, each worker decoding its share in index order; a worker
 * with several jobs open (decodes running at once) takes them in turn, a page at a time.
 *
 * A page a worker cannot decode (a damaged page, say) is handed back to the engine, with the rest of that
 * worker's share of the job: the engine's own module decodes it when the decode reaches it, so the audio
 * before it and the error are those of a decode without helpers. A worker that crashes is terminated: the
 * job whose page it was decoding fails, the other jobs' pages it held go back to the engine, and later jobs
 * use the workers left.
 */

import { type HelperFault, startHelper } from './spawn.js';

interface Waiter {
  resolve(codes: Uint16Array | null): void;
  reject(e: Error): void;
}

/**
 * One decode's pages, as they come back (in any order). A page is its codes, or null when the engine decodes
 * it itself. Ids keep a cancelled decode's pages out.
 */
export class PageJob {
  private readonly got = new Map<number, Uint16Array | null>();
  private readonly waiting = new Map<number, Waiter[]>();
  private failed: Error | null = null;
  /** Pages below this one were taken ({@link PageJob.drop}); late answers for them are ignored. */
  private below = 0;

  constructor(
    readonly id: number,
    private readonly onCancel: () => void,
  ) {}

  /** @internal Page `index`'s codes, or null: the engine decodes it. */
  page(index: number, codes: Uint16Array | null): void {
    if (this.failed !== null || index < this.below || this.got.has(index)) return;
    this.got.set(index, codes);
    for (const w of this.waiting.get(index) ?? []) w.resolve(codes);
    this.waiting.delete(index);
  }

  /** @internal */
  fail(e: Error): void {
    this.failed ??= e;
    for (const ws of this.waiting.values()) for (const w of ws) w.reject(e);
    this.waiting.clear();
  }

  /** Whether page `index` is back (or the job failed, so {@link PageJob.get} settles at once). */
  ready(index: number): boolean {
    return this.got.has(index) || this.failed !== null;
  }

  /**
   * Page `index`'s codes once they are back, or null when the engine is to decode it; kept until
   * {@link PageJob.drop}. Rejects when the job fails.
   */
  get(index: number): Promise<Uint16Array | null> {
    if (this.failed) return Promise.reject(this.failed);
    const codes = this.got.get(index);
    if (codes !== undefined) return Promise.resolve(codes);
    return new Promise((resolve, reject) => {
      const list = this.waiting.get(index) ?? [];
      list.push({ resolve, reject });
      this.waiting.set(index, list);
    });
  }

  /** Forgets page `index` and every page before it (the engine takes them in order). */
  drop(index: number): void {
    this.got.delete(index);
    this.below = Math.max(this.below, index + 1);
  }

  /** Stops the job: the workers drop its remaining pages, and pages still on their way are ignored. */
  cancel(): void {
    this.got.clear();
    this.fail(new Error('the page job was cancelled'));
    this.onCancel();
  }
}

/** One cx2 worker. */
interface Slot {
  readonly worker: Worker;
  memory: number;
  /** The page it is decoding, from its last `start`. */
  busy: { readonly job: number; readonly index: number } | null;
  /** Its pending `tables` reply. */
  tables: { resolve(): void; reject(e: Error): void } | null;
}

/** An open job: per worker, the pages of its share not yet back. */
interface Open {
  readonly job: PageJob;
  readonly share: Map<Slot, number[]>;
}

export class PagePool {
  private nextJob = 1;
  private readonly open = new Map<number, Open>();
  private slots: Slot[];
  /** Called when a crash leaves no worker (with why). */
  onEmpty: ((why: string) => void) | null = null;
  /** Called when a worker crashes and others are left (with why). */
  onShrink: ((why: string) => void) | null = null;

  private constructor(workers: Worker[]) {
    this.slots = workers.map((worker) => ({ worker, memory: 0, busy: null, tables: null }));
    for (const slot of this.slots) {
      slot.worker.addEventListener('message', (e: MessageEvent) => this.message(slot, e.data as Reply));
      slot.worker.addEventListener('error', (e: ErrorEvent) => {
        e.preventDefault();
        this.crash(slot, `a cx2 worker failed (${e.message || 'unknown error'})`);
      });
    }
  }

  /** Starts `count` workers from `url`, each with the module at `wasmUrl`; on any failure none is left. */
  static async create(url: string, count: number, wasmUrl: string, timeoutMs: number, fault: HelperFault = {}): Promise<PagePool> {
    const init = (k: number): unknown => ({
      type: 'init',
      wasmUrl,
      stall: fault.stall ?? false,
      crashAfter: k === 0 ? (fault.crashAfter ?? null) : null,
    });
    return new PagePool(await startHelper(url, count, (k) => ({ ...(init(k) as object), failTables: fault.failTables ?? 0 }), timeoutMs));
  }

  private message(slot: Slot, m: Reply): void {
    if (m.memory !== undefined) slot.memory = m.memory;
    if (m.type === 'tables' || (m.type === 'error' && m.job === -1)) {
      const t = slot.tables;
      slot.tables = null;
      if (m.type === 'tables') t?.resolve();
      else t?.reject(new Error(m.message ?? 'loading the cx2 tables failed'));
      return;
    }
    if (m.type === 'start') {
      slot.busy = { job: m.job, index: m.index };
      return;
    }
    slot.busy = null;
    const open = this.open.get(m.job);
    if (!open) return;
    const rest = open.share.get(slot) ?? [];
    if (m.type === 'page' && m.codes) {
      const at = rest.indexOf(m.index);
      if (at >= 0) rest.splice(at, 1);
      open.job.page(m.index, m.codes);
    } else if (m.type === 'error') {
      // This page and the rest of this worker's share go back to the engine, which decodes them (and fails
      // at this page, as it would without helpers, once it gets there).
      for (const p of rest) open.job.page(p, null);
      open.share.delete(slot);
    }
  }

  private crash(slot: Slot, why: string): void {
    if (!this.slots.includes(slot)) return;
    this.slots = this.slots.filter((s) => s !== slot);
    slot.worker.terminate();
    slot.tables?.reject(new Error(why));
    slot.tables = null;
    for (const [id, open] of this.open) {
      const rest = open.share.get(slot) ?? [];
      open.share.delete(slot);
      // The decode whose page it was decoding fails; the others' pages go back to the engine.
      if (slot.busy?.job === id) open.job.fail(new Error(why));
      else for (const p of rest) open.job.page(p, null);
    }
    slot.busy = null;
    if (this.slots.length === 0) this.onEmpty?.(why);
    else this.onShrink?.(why);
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
   * Loads `model`'s cx2 tables in every worker (from `modelsUrl`, through the Cache Storage bucket
   * `cacheName`), each checked against the hash `cx2-tables.json` gives it. Resolves with why each worker
   * that did not load them failed, once at least one did: those workers are stopped, the pool goes on with
   * the others. Rejects when none did; the workers that answered (with an error) are kept for another try,
   * and those that did not answer within `timeoutMs` are stopped.
   */
  async loadTables(modelsUrl: string, cacheName: string | null, model: string, timeoutMs: number): Promise<string[]> {
    const slots = [...this.slots];
    let timer: ReturnType<typeof setTimeout> | undefined;
    const answers = slots.map(
      (slot) =>
        new Promise<void>((resolve, reject) => {
          slot.tables = { resolve, reject };
          slot.worker.postMessage({ type: 'tables', modelsUrl, cacheName, model });
        }),
    );
    const late = new Set<Slot>();
    timer = setTimeout(() => {
      for (const slot of slots) {
        if (slot.tables === null) continue;
        late.add(slot);
        slot.tables.reject(new Error(`no answer within ${timeoutMs} ms`));
        slot.tables = null;
      }
    }, timeoutMs);
    const settled = await Promise.allSettled(answers);
    clearTimeout(timer);
    const failures = settled.flatMap((r) => (r.status === 'rejected' ? [r.reason instanceof Error ? r.reason.message : String(r.reason)] : []));
    const loaded = slots.filter((slot, k) => settled[k]?.status === 'fulfilled' && this.slots.includes(slot));
    // A worker that crashed meanwhile is already gone (crash()).
    const drop = (slot: Slot): void => {
      if (!this.slots.includes(slot)) return;
      this.slots = this.slots.filter((s) => s !== slot);
      slot.worker.terminate();
    };
    if (loaded.length === 0) {
      for (const slot of late) drop(slot);
      throw new Error(failures[0] ?? 'no cx2 worker is left');
    }
    for (const slot of slots) if (!loaded.includes(slot)) drop(slot);
    return failures;
  }

  /** Starts decoding pages `first..count` of `bytes` (copied to each worker, with `layer`). */
  openJob(bytes: Uint8Array, layer: Uint8Array | undefined, first: number, count: number): PageJob {
    const id = this.nextJob++;
    const job = new PageJob(id, () => {
      if (!this.open.delete(id)) return;
      for (const s of this.slots) s.worker.postMessage({ type: 'cancel', job: id });
    });
    const share = new Map<Slot, number[]>();
    this.open.set(id, { job, share });
    const n = this.slots.length;
    if (n === 0) {
      for (let p = first; p < count; p++) job.page(p, null);
      return job;
    }
    this.slots.forEach((slot, k) => {
      const pages: number[] = [];
      for (let p = first + k; p < count; p += n) pages.push(p);
      share.set(slot, [...pages]);
      slot.worker.postMessage({ type: 'open', job: id, bytes, layer: layer ?? null, pages });
    });
    return job;
  }

  destroy(): void {
    for (const { job } of this.open.values()) job.fail(new Error('the cx2 workers were stopped'));
    this.open.clear();
    for (const s of this.slots) s.worker.terminate();
    this.slots = [];
  }
}

type Reply =
  | { type: 'tables'; memory?: number; job?: undefined; message?: undefined }
  | { type: 'start'; job: number; index: number; memory?: number }
  | { type: 'page'; job: number; index: number; codes?: Uint16Array; memory?: number }
  | { type: 'error'; job: number; index: number; message?: string; memory?: number };
