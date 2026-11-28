/**
 * The HQ engine's helper workers: their counts, starting them in the background and their tables.
 *
 * Nothing waits for them. {@link HqHelpers.launch} starts both kinds; a kind is used (its field set) once it
 * has started, and for the cx2 workers once they hold the dac44 tables too. A decode takes the kinds that are
 * set when it starts and runs the others on the engine's thread. A kind that cannot start, times out or loses
 * its last worker is off for good; cx2 workers that cannot load the tables wait for the next
 * {@link HqHelpers.useTables}. {@link HqHelpers.onChange} reports every change.
 */

import { PagePool } from './pages.js';
import { RenderPool } from './render.js';
import type { HelperFault } from './spawn.js';

/** Requested helper counts; an unset count takes {@link defaultHqWorkers}. */
export interface HqWorkerCounts {
  readonly cx2?: number;
  readonly render?: number;
}

/** Test faults for one kind of helper (see `Fault` in `wasm/ts/protocol.ts`). */
export interface HqHelperFault extends HelperFault {
  readonly helper: 'cx2' | 'render';
}

/** The default number of each kind of helper: `min(2, max(0, hardwareConcurrency - 2))`. */
export function defaultHqWorkers(): number {
  const cores = (globalThis as { navigator?: { hardwareConcurrency?: number } }).navigator?.hardwareConcurrency ?? 0;
  return Math.min(2, Math.max(0, cores - 2));
}

/** How long a helper may take to start, and to load the cx2 tables. */
const HELPER_TIMEOUT_MS = 5000;

type State = 'off' | 'waiting' | 'starting' | 'tables' | 'on';

export class HqHelpers {
  /** The cx2 page workers, once they run and hold the tables; else null. */
  pages: PagePool | null = null;
  /** The render workers, once they run; else null. */
  render: RenderPool | null = null;
  /** Called after every change of {@link HqHelpers.counts} or {@link HqHelpers.summary}. */
  onChange: (() => void) | null = null;

  /** Why a kind is off or runs fewer workers than asked. */
  private readonly notes: string[] = [];
  private readonly asked: { cx2: number; render: number };
  private readonly state: { cx2: State; render: State };
  /** The cx2 workers while they wait for or load the tables. */
  private startedPages: PagePool | null = null;
  private tables: { readonly modelsUrl: string; readonly cacheName: string | null } | null = null;
  /** Whether a table load is running. */
  private loading = false;
  private destroyed = false;
  private busy = 0;
  private idle: (() => void)[] = [];

  /**
   * `counts` are checked one by one: a count that is not a whole number of 0 or more turns that kind off,
   * with a note. The scripts are `cx2-worker.js` and `render-worker.js` in `baseUrl`, the module
   * `<baseUrl>pkg-st/`.
   */
  constructor(
    counts: HqWorkerCounts | undefined,
    private readonly baseUrl: string,
    private readonly faults: readonly HqHelperFault[] = [],
  ) {
    this.asked = { cx2: this.count('cx2', counts?.cx2), render: this.count('render', counts?.render) };
    this.state = { cx2: this.asked.cx2 > 0 ? 'waiting' : 'off', render: this.asked.render > 0 ? 'waiting' : 'off' };
  }

  private count(kind: 'cx2' | 'render', n: number | undefined): number {
    if (n === undefined) return defaultHqWorkers();
    if (typeof n === 'number' && Number.isInteger(n) && n >= 0) return n;
    this.notes.push(`hqWorkers.${kind}: ${String(n)} is not a worker count, so ${kind} runs in the GPU worker`);
    return 0;
  }

  private fault(kind: 'cx2' | 'render'): HelperFault {
    return this.faults.find((f) => f.helper === kind) ?? {};
  }

  private changed(): void {
    if (this.destroyed) return;
    try {
      this.onChange?.();
    } catch (e) {
      console.error('picotone: HqHelpers.onChange threw', e);
    }
  }

  private track<T>(p: Promise<T>): void {
    this.busy++;
    const done = (): void => {
      if (--this.busy > 0) return;
      for (const f of this.idle.splice(0)) f();
    };
    p.then(done, done);
  }

  /** Resolves once nothing is starting or loading (for tests and the parity page). */
  settled(): Promise<void> {
    return this.busy === 0 ? Promise.resolve() : new Promise((resolve) => this.idle.push(resolve));
  }

  /** Starts both kinds in the background (once). */
  launch(): void {
    const wasmUrl = new URL('pkg-st/', this.baseUrl).href;
    if (this.state.cx2 === 'waiting') {
      this.state.cx2 = 'starting';
      const url = new URL('cx2-worker.js', this.baseUrl).href;
      const started = PagePool.create(url, this.asked.cx2, wasmUrl, HELPER_TIMEOUT_MS, this.fault('cx2')).then(
        (pool) => {
          if (this.destroyed) return pool.destroy();
          this.watch(pool, 'cx2');
          this.startedPages = pool;
          this.state.cx2 = 'tables';
          this.loadTables();
          this.changed();
        },
        (e: unknown) => this.off('cx2', `the cx2 workers did not start (${text(e)})`),
      );
      // The whole chain: a table load its handler starts is counted before the start is done.
      this.track(started);
    }
    if (this.state.render === 'waiting') {
      this.state.render = 'starting';
      const url = new URL('render-worker.js', this.baseUrl).href;
      const started = RenderPool.create(url, this.asked.render, wasmUrl, HELPER_TIMEOUT_MS, this.fault('render')).then(
        (pool) => {
          if (this.destroyed) return pool.destroy();
          this.watch(pool, 'render');
          this.render = pool;
          this.state.render = 'on';
          this.changed();
        },
        (e: unknown) => this.off('render', `the render workers did not start (${text(e)})`),
      );
      this.track(started);
    }
  }

  /** A crash that leaves workers is noted; one that leaves none turns the kind off. */
  private watch(pool: PagePool | RenderPool, kind: 'cx2' | 'render'): void {
    pool.onShrink = (why) => {
      this.notes.push(`${why}; ${pool.size} left`);
      this.changed();
    };
    pool.onEmpty = (why) => this.off(kind, `${why}; none left`);
  }

  private off(kind: 'cx2' | 'render', why: string): void {
    if (this.destroyed || this.state[kind] === 'off') return;
    this.state[kind] = 'off';
    this.notes.push(`${why}, so ${kind} runs in the GPU worker`);
    // A pool a crash emptied is not destroyed: running decodes that hold it go on through it on their own thread.
    const stop = (pool: PagePool | RenderPool | null): void => {
      if (pool !== null && pool.size > 0) pool.destroy();
    };
    if (kind === 'cx2') {
      stop(this.pages);
      stop(this.startedPages);
      this.pages = null;
      this.startedPages = null;
    } else {
      stop(this.render);
      this.render = null;
    }
    this.changed();
  }

  /**
   * The dac44 cx2 tables for the cx2 workers (from `modelsUrl`, through `cacheName`), loaded in the background.
   * Called on every dac44 load: after a failed table load, the next call tries again.
   */
  useTables(modelsUrl: string, cacheName: string | null): void {
    this.tables = { modelsUrl, cacheName };
    this.loadTables();
  }

  private loadTables(): void {
    const pool = this.startedPages;
    const tables = this.tables;
    if (pool === null || tables === null || this.state.cx2 !== 'tables' || this.loading) return;
    this.loading = true;
    const loading = pool.loadTables(tables.modelsUrl, tables.cacheName, 'dac44', HELPER_TIMEOUT_MS).then(
      (failures) => {
        this.loading = false;
        if (this.destroyed || this.state.cx2 !== 'tables') {
          if (pool.size > 0) pool.destroy();
          return;
        }
        // The workers that did not load them are stopped; the pool goes on with the others.
        if (failures.length > 0) this.notes.push(`${failures.length} cx2 workers could not load the tables (${failures[0]})`);
        this.startedPages = null;
        this.pages = pool;
        this.state.cx2 = 'on';
        this.changed();
      },
      (e: unknown) => {
        this.loading = false;
        if (this.destroyed || this.state.cx2 !== 'tables') return;
        if (pool.size === 0) {
          this.off('cx2', `the cx2 workers could not load the tables (${text(e)})`);
          return;
        }
        // The workers stay, waiting for the next useTables (the next dac44 load), or try a source given meanwhile.
        this.notes.push(`the cx2 workers could not load the tables (${text(e)}); the next dac44 load tries again`);
        this.changed();
        if (this.tables === tables) this.tables = null;
        else this.loadTables();
      },
    );
    this.track(loading);
  }

  /** Helpers in use, by kind. */
  get counts(): { readonly cx2: number; readonly render: number } {
    return { cx2: this.pages?.size ?? 0, render: this.render?.size ?? 0 };
  }

  /** Each helper's WebAssembly memory size, as last reported: the cx2 workers', then the render workers'. */
  get memoryBytes(): number[] {
    return [...(this.pages?.memoryBytes ?? []), ...(this.render?.memoryBytes ?? [])];
  }

  /** A sentence for a build reason. */
  get summary(): string {
    const { cx2, render } = this.counts;
    const what = cx2 + render === 0 ? 'no HQ helper workers in use' : `HQ helper workers: ${cx2} cx2, ${render} render`;
    const pending: string[] = [];
    if (this.state.cx2 === 'waiting' || this.state.cx2 === 'starting') pending.push(`${this.asked.cx2} cx2 starting`);
    if (this.state.cx2 === 'tables') pending.push(`${this.asked.cx2} cx2 waiting for the dac44 tables`);
    if (this.state.render === 'waiting' || this.state.render === 'starting') pending.push(`${this.asked.render} render starting`);
    const all = [...pending, ...this.notes];
    return all.length === 0 ? what : `${what} (${all.join('; ')})`;
  }

  /** Terminates every helper. */
  destroy(): void {
    this.destroyed = true;
    this.pages?.destroy();
    this.startedPages?.destroy();
    this.render?.destroy();
    this.pages = null;
    this.startedPages = null;
    this.render = null;
  }
}

function text(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}
