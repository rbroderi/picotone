/**
 * An HQ cx2 page worker (`cx2-worker.js`, started by the GPU worker; see `hq/pages.ts`): range-decodes an HQ
 * file's pages with the single-threaded WebAssembly module and posts each page's codes back. Its pages come
 * in index order; one page is decoded per task, taking the open decodes in turn, so a cancel is seen between
 * pages and two decodes share the worker.
 *
 * In: `{ type: 'init', wasmUrl, stall, crashAfter, failTables }` (the last three are test faults), `{ type: 'tables',
 * modelsUrl, cacheName, model }` (the cx2 tables, through Cache Storage, each checked against its hash in
 * `cx2-tables.json`), `{ type: 'open', job, bytes, layer, pages }`, `{ type: 'cancel', job }`.
 * Out: `{ type: 'ready', memory }`, `{ type: 'tables', memory }`, `{ type: 'start', job, index }` (before each
 * page), `{ type: 'page', job, index, codes, memory }`, `{ type: 'error', job, index, message }` (`job` -1 for
 * init and tables; a page error ends the job here). `memory` is the module's memory size.
 */

import { cachedResponse, openCache } from '../../wasm/ts/cache.js';

interface HqPages {
  decode(index: number): Uint16Array;
  free(): void;
}
interface Pkg {
  default(init: { module_or_path: string }): Promise<{ memory?: WebAssembly.Memory }>;
  /** `add` returns the table's hash (FNV-1a 64, 16 hex digits). */
  Tables: new () => { add(bytes: Uint8Array): string };
  HqPages: new (bytes: Uint8Array, layer: Uint8Array | undefined, tables: unknown) => HqPages;
}
interface Job {
  readonly id: number;
  readonly pages: HqPages;
  readonly queue: number[];
}
type Message =
  | { type: 'init'; wasmUrl: string; stall: boolean; crashAfter: number | null; failTables: number }
  | { type: 'tables'; modelsUrl: string; cacheName: string | null; model: string }
  | { type: 'open'; job: number; bytes: Uint8Array; layer: Uint8Array | null; pages: number[] }
  | { type: 'cancel'; job: number };

const scope = self as unknown as {
  postMessage(m: unknown, transfer?: Transferable[]): void;
  addEventListener(t: 'message', l: (e: MessageEvent<Message>) => void): void;
};

let pkg: Pkg | null = null;
let memory: WebAssembly.Memory | null = null;
let tables: unknown = null;
/** Open decodes, the next to get a page first. */
const jobs: Job[] = [];
const tick = new MessageChannel();
let scheduled = false;
/** Test fault: crash (an uncaught error) when given page `crashAfter + 1` (-1: on the table load). */
let crashAfter: number | null = null;
let decoded = 0;
/** Test fault: table loads still to fail. */
let failTables = 0;

const text = (e: unknown): string => (e instanceof Error ? e.message : String(e));
const memoryBytes = (): number => memory?.buffer.byteLength ?? 0;

function schedule(): void {
  if (scheduled || jobs.length === 0) return;
  scheduled = true;
  tick.port2.postMessage(0);
}

tick.port1.onmessage = () => {
  scheduled = false;
  const job = jobs.shift();
  if (job === undefined) return;
  const index = job.queue.shift();
  if (index !== undefined) {
    scope.postMessage({ type: 'start', job: job.id, index });
    if (crashAfter !== null && decoded++ >= crashAfter) {
      // The test fault: an uncaught error a moment after `start`, with nothing more done.
      setTimeout(() => {
        throw new Error('the crash test fault');
      }, 20);
      return;
    }
    try {
      const codes = job.pages.decode(index);
      scope.postMessage({ type: 'page', job: job.id, index, codes, memory: memoryBytes() }, [codes.buffer]);
    } catch (e) {
      scope.postMessage({ type: 'error', job: job.id, index, message: text(e) });
      job.queue.length = 0;
    }
  }
  if (job.queue.length > 0) jobs.push(job);
  else job.pages.free();
  schedule();
};

async function init(wasmUrl: string): Promise<void> {
  const p = (await import(/* webpackIgnore: true */ `${wasmUrl}picotone.js`)) as Pkg;
  memory = (await p.default({ module_or_path: `${wasmUrl}picotone_bg.wasm` })).memory ?? null;
  pkg = p;
}

async function loadTables(modelsUrl: string, cacheName: string | null, model: string): Promise<void> {
  if (pkg === null) throw new Error('cx2 worker not ready');
  if (failTables > 0) {
    failTables--;
    throw new Error('the table test fault');
  }
  if (crashAfter === -1) {
    // The crash test fault on a table load: an uncaught error, and no answer.
    setTimeout(() => {
      throw new Error('the crash test fault');
    }, 20);
    return new Promise<void>(() => {});
  }
  const cache = await openCache(cacheName);
  const fetchUrl = async (file: string): Promise<Response> => (await cachedResponse(new URL(file, modelsUrl).href, cache)).response;
  const manifest = (await (await fetchUrl('cx2-tables.json')).json()) as { tables: { file: string; model: string; hash: string }[] };
  const t = new pkg.Tables();
  const entries = manifest.tables.filter((x) => x.model === model);
  if (entries.length === 0) throw new Error(`cx2-tables.json lists no table for ${model}`);
  for (const entry of entries) {
    const hash = t.add(new Uint8Array(await (await fetchUrl(entry.file)).arrayBuffer()));
    if (hash !== entry.hash) throw new Error(`${entry.file} has hash ${hash}, but cx2-tables.json says ${entry.hash}`);
  }
  tables = t;
}

scope.addEventListener('message', (event) => {
  const m = event.data;
  switch (m.type) {
    case 'init':
      // Test fault: never answer.
      if (m.stall) return;
      crashAfter = m.crashAfter;
      failTables = m.failTables;
      init(m.wasmUrl).then(
        () => scope.postMessage({ type: 'ready', memory: memoryBytes() }),
        (e: unknown) => scope.postMessage({ type: 'error', job: -1, index: -1, message: text(e) }),
      );
      return;
    case 'tables':
      loadTables(m.modelsUrl, m.cacheName, m.model).then(
        () => scope.postMessage({ type: 'tables', memory: memoryBytes() }),
        (e: unknown) => scope.postMessage({ type: 'error', job: -1, index: -1, message: text(e) }),
      );
      return;
    case 'open':
      try {
        if (pkg === null || tables === null) throw new Error('cx2 worker has no tables');
        if (m.pages.length === 0) return;
        jobs.push({ id: m.job, pages: new pkg.HqPages(m.bytes, m.layer ?? undefined, tables), queue: m.pages });
        schedule();
      } catch (e) {
        scope.postMessage({ type: 'error', job: m.job, index: m.pages[0] ?? -1, message: text(e) });
      }
      return;
    case 'cancel': {
      const at = jobs.findIndex((j) => j.id === m.job);
      if (at >= 0) (jobs.splice(at, 1)[0] as Job).pages.free();
      return;
    }
  }
});

export {};
