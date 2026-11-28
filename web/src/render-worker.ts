/**
 * An HQ synthesis worker (`render-worker.js`, started by the GPU worker; see `hq/render.ts`): renders one
 * coded channel of a window (spectrum, inverse FFT, window, overlap-add) with the single-threaded WebAssembly
 * module, as the GPU worker's own `push` would.
 *
 * In: `{ type: 'init', wasmUrl, stall, crashAfter }` (the last two are test faults), `{ type: 'render', head,
 * gains, from, to }` (the buffers transferred; the pool sends one at a time).
 * Out: `{ type: 'ready', memory }`, `{ type: 'done', samples, memory }` (`samples` transferred),
 * `{ type: 'error', message }`. `memory` is the module's memory size.
 */

interface Render {
  render(head: Float32Array, gains: Float32Array | undefined, from: number, to: number): Float32Array;
}
interface Pkg {
  default(init: { module_or_path: string }): Promise<{ memory?: WebAssembly.Memory }>;
  HqRender: new () => Render;
}
type Message =
  | { type: 'init'; wasmUrl: string; stall: boolean; crashAfter: number | null }
  | { type: 'render'; head: Float32Array; gains: Float32Array | null; from: number; to: number };

const scope = self as unknown as {
  postMessage(m: unknown, transfer?: Transferable[]): void;
  addEventListener(t: 'message', l: (e: MessageEvent<Message>) => void): void;
};
let renderer: Render | null = null;
let memory: WebAssembly.Memory | null = null;
/** Test fault: crash (an uncaught error) when given render `crashAfter + 1`. */
let crashAfter: number | null = null;
let rendered = 0;

const text = (e: unknown): string => (e instanceof Error ? e.message : String(e));

async function init(wasmUrl: string): Promise<void> {
  const p = (await import(/* webpackIgnore: true */ `${wasmUrl}picotone.js`)) as Pkg;
  memory = (await p.default({ module_or_path: `${wasmUrl}picotone_bg.wasm` })).memory ?? null;
  renderer = new p.HqRender();
  // A small render with and without gains before `ready`, so the first real window does not pay for the
  // module's first calls.
  const frames = 8;
  renderer.render(new Float32Array(frames * 2050), new Float32Array(frames * 1025), 0, 0);
  renderer.render(new Float32Array(frames * 2050), undefined, 0, 0);
}

scope.addEventListener('message', (event) => {
  const m = event.data;
  if (m.type === 'init') {
    // Test fault: never answer.
    if (m.stall) return;
    crashAfter = m.crashAfter;
    init(m.wasmUrl).then(
      () => scope.postMessage({ type: 'ready', memory: memory?.buffer.byteLength ?? 0 }),
      (e: unknown) => scope.postMessage({ type: 'error', message: text(e) }),
    );
    return;
  }
  // The test fault: an uncaught error instead of the render.
  if (crashAfter !== null && rendered++ >= crashAfter) throw new Error('the crash test fault');
  try {
    if (renderer === null) throw new Error('render worker not ready');
    const samples = renderer.render(m.head, m.gains ?? undefined, m.from, m.to);
    scope.postMessage({ type: 'done', samples, memory: memory?.buffer.byteLength ?? 0 }, [samples.buffer]);
  } catch (e) {
    scope.postMessage({ type: 'error', message: text(e) });
  }
});

export {};
