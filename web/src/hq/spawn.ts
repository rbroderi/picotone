/** Starting an HQ helper worker pool (`cx2-worker.js` or `render-worker.js`). */

/**
 * Starts `count` module workers from `url` and sends worker `k` the message `init(k)`; resolves once every
 * one answers `ready`. A worker that fails to load or to initialise, or a timeout, rejects, and then none of
 * them is left running.
 */
export async function startHelper(url: string, count: number, init: (k: number) => unknown, timeoutMs: number): Promise<Worker[]> {
  const workers: Worker[] = [];
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    for (let k = 0; k < count; k++) workers.push(new Worker(url, { type: 'module', name: `picotone-hq-${k}` }));
    const ready = workers.map(
      (w, k) =>
        new Promise<void>((resolve, reject) => {
          const done = (): void => {
            w.removeEventListener('message', onMessage);
            w.removeEventListener('error', onError);
          };
          const onMessage = (e: MessageEvent): void => {
            const m = e.data as { type: string; message?: string };
            if (m.type !== 'ready' && m.type !== 'error') return;
            done();
            if (m.type === 'ready') resolve();
            else reject(new Error(m.message ?? 'init failed'));
          };
          const onError = (e: ErrorEvent): void => {
            e.preventDefault();
            done();
            reject(new Error(e.message || `${url} failed to load`));
          };
          w.addEventListener('message', onMessage);
          w.addEventListener('error', onError);
          w.postMessage(init(k));
        }),
    );
    await Promise.race([
      Promise.all(ready),
      new Promise<never>((_, reject) => {
        timer = setTimeout(() => reject(new Error(`no answer within ${timeoutMs} ms`)), timeoutMs);
      }),
    ]);
    return workers;
  } catch (e) {
    for (const w of workers) w.terminate();
    throw e;
  } finally {
    clearTimeout(timer);
  }
}

/** Test faults of the helpers (see `Fault` in `wasm/ts/protocol.ts`): sent in the first worker's init. */
export interface HelperFault {
  /** The workers never answer init. */
  readonly stall?: boolean;
  /** Worker 0 crashes (an uncaught error) when given its `crashAfter + 1`-th page or render. */
  readonly crashAfter?: number;
  /** cx2 workers: each fails its first `failTables` table loads. */
  readonly failTables?: number;
}
