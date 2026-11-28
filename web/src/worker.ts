/// <reference types="@webgpu/types" />
/**
 * The WebGPU decoder worker (`gpu-worker.js`). It speaks the same protocol as the WebAssembly worker
 * (`wasm/ts/protocol.ts`), so {@link PicotoneDecoder} drives either with `backend: 'webgpu' | 'wasm'`.
 *
 * One GPU device per worker, shared by every engine it loads ({@link loadDecoder}: the HQ engine for
 * `dac44`, the EnCodec engine otherwise); the engines also share the single-threaded WebAssembly module and
 * the cx2 tables. Model files come through Cache Storage (`wasm/ts/cache.ts`) in the same bucket and under
 * the same URLs as the WebAssembly worker's.
 *
 * Once it has answered init it starts the HQ helper workers in the background (`hqWorkers` in the init
 * request; see `hq/helpers.ts`): cx2 page workers and render workers, each with its own single-threaded
 * module. Nothing waits for them: a decode uses the kinds ready when it starts. They are this worker's
 * children, so they end with it (dispose, failover). Each change is posted as a `build` message:
 * `build.hqWorkers` says how many are in use, `build.reason` what is starting and why fewer than asked.
 *
 * Started as a module worker: `new Worker(url, { type: 'module' })`.
 */

import { cachedResponse, openCache } from '../../wasm/ts/cache.js';
import { readPicoHeader } from '../../wasm/ts/pico-header.js';
import type {
  BuildInfo,
  DecodeRequest,
  ErrorCode,
  Fault,
  InitRequest,
  LoadRequest,
  ModelName,
  Request,
  Response as Reply,
} from '../../wasm/ts/protocol.js';
import { requestDevice } from './gpu.js';
import { type HqDecodeOptions, type HqDecodedAudio, HqWebGpu } from './hq/engine.js';
import { type HqHelperFault, HqHelpers } from './hq/helpers.js';
import { type GpuDecoder, loadDecoder } from './load.js';
import { Cx2Reader } from './pico.js';
import type { DecodedChunk } from './decoder.js';

// The DOM lib types `self` as a Window; describe the worker scope used here.
interface WorkerScope {
  readonly crossOriginIsolated?: boolean;
  readonly isSecureContext?: boolean;
  readonly navigator: { readonly gpu?: GPU };
  fetch: typeof fetch;
  postMessage(message: Reply, transfer?: Transferable[]): void;
  addEventListener(type: 'message', listener: (event: MessageEvent<Request>) => void): void;
}

const scope = self as unknown as WorkerScope;

/** An error the client gets with a code. */
class CodedError extends Error {
  constructor(
    message: string,
    readonly code: ErrorCode,
  ) {
    super(message);
  }
}

interface Runtime {
  readonly device: GPUDevice;
  /** Rejects with a `device-lost` error once the device is lost (never resolves). */
  readonly lost: Promise<never>;
  /** The build without its HQ helpers (see {@link buildOf}). */
  readonly build: BuildInfo;
  readonly baseUrl: string;
  /** The HQ helper workers (started after init; none in use when off, still starting or failed). */
  readonly helpers: HqHelpers;
}

interface Engine {
  readonly decoder: GpuDecoder;
  readonly cx2: Cx2Reader;
  readonly memory: WebAssembly.Memory | null;
  readonly network: string;
  readonly dtype: 'f32' | 'f16';
  readonly tables: string[];
}

let runtime: Promise<Runtime> | null = null;
/** Why the device was lost, once it was; every running and later decode fails with `device-lost`. */
let lost: string | null = null;
/** Engines by model name (a promise while loading, so two loads of one model share it). */
const engines = new Map<ModelName, Promise<Engine>>();
/** The running decodes' abort controllers, by request id. */
const running = new Map<number, AbortController>();

function post(message: Reply, transfer: Transferable[] = []): void {
  scope.postMessage(message, transfer);
}

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function deviceLostError(): CodedError {
  return new CodedError(`the GPU device was lost (${lost ?? 'unknown reason'})`, 'device-lost');
}

/** Records the loss (once) and stops the running decodes and loads. */
function markLost(reason: string): void {
  if (lost !== null) return;
  lost = reason;
  for (const controller of running.values()) controller.abort(deviceLostError());
}

/** The test hook of the init request, if any (see `Fault` in protocol.ts). */
let fault: Fault | null = null;
/** Chunk messages posted over all decodes, for the `lose-device` fault. */
let chunksPosted = 0;

// ---- model files through Cache Storage ----

/** Models folders (URL prefixes) and their Cache Storage bucket, from the load requests. */
const routes = new Map<string, string | null>();
const networkFetch = scope.fetch.bind(scope);
/** Bytes fetched from the network and responses served from Cache Storage, for the load reports. */
const fetchCount = { networkBytes: 0, cached: 0 };

// The engines fetch with the global `fetch`; under a models folder it goes through that folder's bucket.
scope.fetch = async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
  const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
  for (const [prefix, cacheName] of routes) {
    if (init === undefined && url.startsWith(prefix)) {
      const { response, fromCache } = await cachedResponse(url, await openCache(cacheName), networkFetch);
      if (fromCache) fetchCount.cached++;
      else fetchCount.networkBytes += Number(response.headers.get('content-length') ?? 0);
      return response;
    }
  }
  return networkFetch(input, init);
};

// ---- init ----

/** How long init waits for a device that is lost at once. */
const LOST_RACE_MS = 20;
/** How long a failed decode waits for `device.lost` before it reports its own error. */
const LOST_WAIT_MS = 100;

function unavailable(reason: string): CodedError {
  return new CodedError(`WebGPU is unavailable: ${reason}`, 'webgpu-unavailable');
}

async function start(request: InitRequest): Promise<Runtime> {
  if (request.backend !== 'webgpu') throw new Error(`gpu-worker.js is the webgpu backend, not ${request.backend}`);
  // Test hook: an init that never answers.
  if (request.fault?.kind === 'no-init-reply') return new Promise<never>(() => undefined);
  const secure = scope.isSecureContext === true;
  if (!secure) {
    throw unavailable(
      'this page is not a secure context (plain http on an address other than localhost); serve it over HTTPS ' +
        '(see INTEGRATION-gaim.md) or open it via localhost',
    );
  }
  const gpu = scope.navigator.gpu;
  if (gpu === undefined) throw unavailable('this browser exposes no WebGPU in workers (navigator.gpu is missing)');
  fault = request.fault ?? null;
  let adapter: GPUAdapter | null;
  try {
    adapter = fault?.kind === 'no-adapter' ? null : await gpu.requestAdapter({ powerPreference: 'high-performance' });
  } catch (e) {
    throw unavailable(`requesting an adapter failed (${errorText(e)})`);
  }
  if (adapter === null) throw unavailable('no adapter is available (GPU blocklisted or disabled)');
  const info = adapter.info as GPUAdapterInfo & { isFallbackAdapter?: boolean };
  const legacy = adapter as GPUAdapter & { isFallbackAdapter?: boolean };
  if ((info.isFallbackAdapter ?? legacy.isFallbackAdapter) === true) {
    throw unavailable('the only adapter is a software one (isFallbackAdapter)');
  }
  let device: GPUDevice;
  try {
    device = await requestDevice(adapter);
  } catch (e) {
    throw unavailable(`requesting a device failed (${errorText(e)})`);
  }
  // A device can arrive already lost (a GPU process crash, say): then WebGPU is unavailable, not lost later.
  const early = await Promise.race([device.lost, new Promise<null>((resolve) => setTimeout(() => resolve(null), LOST_RACE_MS))]);
  if (early !== null) {
    throw unavailable(`the device was lost as soon as it was created (${early.message || early.reason || 'unknown reason'})`);
  }
  const faults: HqHelperFault[] = [];
  if (fault?.kind === 'helper-no-start') faults.push({ helper: fault.helper, stall: true });
  if (fault?.kind === 'helper-crash') faults.push({ helper: fault.helper, crashAfter: fault.after });
  if (fault?.kind === 'helper-tables-fail') faults.push({ helper: 'cx2', failTables: fault.times });
  // Only counted here: they start once init is answered (see handle).
  const helpers = new HqHelpers(request.hqWorkers, request.baseUrl, faults);
  // Wired once, for the worker's one device: running decodes and loads stop, later ones fail.
  const lostPromise = device.lost.then((why): never => {
    markLost(why.message || why.reason || 'unknown reason');
    throw deviceLostError();
  });
  lostPromise.catch(() => undefined);
  const name = [info.vendor, info.architecture].filter(Boolean).join(' ') || info.description || 'unknown adapter';
  return {
    device,
    lost: lostPromise,
    baseUrl: request.baseUrl,
    helpers,
    build: {
      backend: 'webgpu',
      gpu: name,
      kind: 'single',
      relaxedSimd: false,
      threads: 1,
      hqWorkers: { cx2: 0, render: 0 },
      crossOriginIsolated: scope.crossOriginIsolated === true,
      isSecureContext: secure,
      reason: `WebGPU on ${name}: the networks on the GPU, everything else in single-threaded WebAssembly`,
    },
  };
}

/** The build as it stands: the runtime's with the HQ helpers in use now. */
function buildOf(rt: Runtime): BuildInfo {
  return { ...rt.build, hqWorkers: rt.helpers.counts, reason: `${rt.build.reason}; ${rt.helpers.summary}` };
}

async function ready(): Promise<Runtime> {
  if (runtime === null) throw new Error('the worker was not initialised');
  return runtime;
}

// ---- load ----

interface TableManifest {
  readonly tables: readonly { readonly file: string; readonly model: string; readonly hash: string }[];
}

async function build(request: LoadRequest, rt: Runtime, dtype: 'f32' | 'f16'): Promise<Engine> {
  const wasmUrl = new URL('pkg-st/', rt.baseUrl).href;
  const decoder = await loadDecoder({
    model: request.model,
    modelsUrl: request.modelsUrl,
    wasmUrl,
    dtype,
    device: rt.device,
    onProgress: (loaded, total) => post({ type: 'loadProgress', id: request.id, loaded, total }),
  });
  try {
    // The engines' reader (shared per URL pair): the module, its memory and the tables.
    const cx2 = await Cx2Reader.load(request.modelsUrl, wasmUrl);
    const exports = (await cx2.module.default({ module_or_path: `${wasmUrl}picotone_bg.wasm` })) as {
      memory?: WebAssembly.Memory;
    };
    const manifest = (await (await fetch(new URL('cx2-tables.json', request.modelsUrl).href)).json()) as TableManifest;
    const tables = manifest.tables.filter((t) => t.model === request.model).map((t) => t.hash);
    if (tables.length === 0) throw new Error(`cx2-tables.json lists no table for ${request.model}`);
    if (decoder instanceof HqWebGpu) decoder.helpers = rt.helpers;
    return {
      decoder,
      cx2,
      memory: exports.memory ?? null,
      network: request.model === 'dac44' ? 'dac44_vocos' : request.model,
      dtype,
      tables,
    };
  } catch (e) {
    decoder.destroy();
    throw e;
  }
}

async function load(request: LoadRequest): Promise<void> {
  const rt = await ready();
  if (lost !== null) throw deviceLostError();
  const t0 = performance.now();
  const modelsUrl = request.modelsUrl.endsWith('/') ? request.modelsUrl : `${request.modelsUrl}/`;
  routes.set(modelsUrl, request.cacheName);
  const dtype = request.dtype ?? 'f32';
  // The cx2 workers load the same tables (through the same bucket) in the background, beside the weights, so
  // that is done before the first decode; until they hold them, cx2 runs here. Every dac44 load asks, so a
  // failed table load is tried again.
  if (request.model === 'dac44') rt.helpers.useTables(modelsUrl, request.cacheName);
  const before = { ...fetchCount };
  let pending = engines.get(request.model);
  // A model this worker already holds (or is loading) is not fetched again, as in the WebAssembly worker.
  const reused = pending !== undefined;
  if (pending === undefined) {
    pending = build({ ...request, modelsUrl }, rt, dtype);
    engines.set(request.model, pending);
    // A failed load can be retried.
    pending.catch(() => engines.delete(request.model));
  }
  let engine: Engine;
  try {
    // A load running when the device is lost fails with device-lost, whatever the engine's own error is.
    engine = await Promise.race([pending, rt.lost]);
  } catch (e) {
    if (lost !== null) throw deviceLostError();
    throw e;
  }
  if (engine.dtype !== dtype) {
    throw new Error(`${request.model} is already loaded with ${engine.dtype} weights; this worker holds one per model`);
  }
  const fetchedBytes = fetchCount.networkBytes - before.networkBytes;
  post({
    type: 'loaded',
    id: request.id,
    model: {
      name: request.model,
      network: engine.network,
      sampleRate: engine.decoder.sampleRate,
      channels: engine.decoder.channels,
      fetchedBytes: reused ? 0 : fetchedBytes,
      fromCache: reused || (fetchedBytes === 0 && fetchCount.cached > before.cached),
      tables: engine.tables,
      loadMs: performance.now() - t0,
      memoryBytes: engine.memory?.buffer.byteLength ?? 0,
      loadMemory: {},
    },
  });
}

// ---- decode ----

/** The chunk's channels for posting: each is transferred, or copied when it does not own its whole buffer. */
function transferable(channels: readonly Float32Array[]): { channels: Float32Array<ArrayBuffer>[]; transfer: ArrayBuffer[] } {
  const transfer: ArrayBuffer[] = [];
  const out = channels.map((ch) => {
    const owns =
      ch.buffer instanceof ArrayBuffer &&
      ch.byteOffset === 0 &&
      ch.byteLength === ch.buffer.byteLength &&
      !transfer.includes(ch.buffer);
    const own = owns ? (ch as Float32Array<ArrayBuffer>) : ch.slice();
    transfer.push(own.buffer);
    return own;
  });
  return { channels: out, transfer };
}

async function decode(request: DecodeRequest): Promise<void> {
  // Registered before any await, so a cancel that follows the request always finds it.
  const controller = new AbortController();
  running.set(request.id, controller);
  const { signal } = controller;
  try {
    const rt = await ready();
    if (lost !== null) throw deviceLostError();
    const bytes = new Uint8Array(request.bytes);
    const header = readPicoHeader(bytes);
    const engine = await engines.get(header.model)?.catch(() => undefined);
    if (engine === undefined) {
      throw new Error(`model ${header.model} is not loaded; call loadModel("${header.model}") first`);
    }
    if (!engine.cx2.wasmTables.has(header.tableHash)) {
      throw new Error(
        `this file was coded with cx2 table ${header.tableHash}, which cx2-tables.json does not list; ` +
          'export that table next to the models (wasm/tools/export-models.mjs)',
      );
    }
    const start = request.startSample;
    const rate = header.sampleRate;
    const hq = header.model === 'dac44';
    // EnCodec files take no layer: as in the WebAssembly worker, the base plays and the stats say why.
    let layer = request.layer === null ? undefined : new Uint8Array(request.layer);
    let layerError: string | null = null;
    if (layer !== undefined && !hq) {
      layerError = 'EnCodec files have no layers';
      layer = undefined;
    }
    // Units of progress: pages of frames for HQ (from the engine), seconds for EnCodec.
    let unitsDone = 0;
    let unitCount = hq ? 0 : Math.max(1, Math.ceil((header.audioLength - start) / rate));
    const t0 = performance.now();
    let firstChunkMs = -1;
    let firstChunkMemoryBytes = 0;
    // Whether the layer is used: from the HQ engine once the file is open (EnCodec: never).
    let layered = false;
    const onChunk = (chunk: DecodedChunk): void => {
      // Nothing more is posted for a cancelled decode.
      if (signal.aborted) return;
      const length = chunk.channels[0]?.length ?? 0;
      if (length === 0) return;
      const elapsedMs = performance.now() - t0;
      if (firstChunkMs < 0) {
        firstChunkMs = elapsedMs;
        firstChunkMemoryBytes = engine.memory?.buffer.byteLength ?? 0;
      }
      if (!hq) {
        const end = chunk.offset + length;
        unitsDone = end >= header.audioLength ? unitCount : Math.floor((end - start) / rate);
      }
      const { channels, transfer } = transferable(chunk.channels);
      post(
        {
          type: 'chunk',
          id: request.id,
          sampleRate: chunk.sampleRate,
          offset: chunk.offset,
          length,
          audioLength: header.audioLength,
          channels,
          segmentsDone: unitsDone,
          segmentCount: unitCount,
          elapsedMs,
          layered,
          layerError,
        },
        transfer,
      );
      chunksPosted++;
      if (fault?.kind === 'lose-device' && chunksPosted === fault.afterChunks) {
        // Marked lost first, so this decode and the others stop before the next chunk (none is posted).
        markLost('destroyed by the lose-device test fault');
        rt.device.destroy();
      }
    };
    const options: HqDecodeOptions = {
      startSample: start,
      collect: false,
      signal,
      onChunk,
      ...(layer === undefined ? {} : { layer }),
      // HQ chunk sizes in pages of frames; the EnCodec engine keeps its own (set at load).
      firstChunkPages: Math.max(1, request.firstChunkSegments),
      chunkPages: Math.max(1, request.chunkSegments),
      onPages: (done, count) => {
        unitsDone = done;
        unitCount = count;
      },
      onLayer: (used, why) => {
        layered = used;
        layerError = why;
      },
    };
    const result = await engine.decoder.decode(bytes, options);
    if (fault?.kind === 'lose-before-done' && !signal.aborted) {
      // Every chunk is posted; the loss lands before `done`.
      markLost('destroyed by the lose-before-done test fault');
      rt.device.destroy();
      throw deviceLostError();
    }
    const decodeMs = performance.now() - t0;
    const hqStats = hq ? (result as HqDecodedAudio).stats : null;
    const audioSeconds = result.length / rate;
    const cx2Ms = hqStats?.cx2Ms ?? result.cx2Ms ?? 0;
    post({
      type: 'done',
      id: request.id,
      stats: {
        decodeMs,
        firstChunkMs,
        audioSeconds,
        speed: audioSeconds / (decodeMs / 1000),
        cx2Ms,
        networkMs: decodeMs - cx2Ms,
        firstChunkMemoryBytes,
        memoryBytes: engine.memory?.buffer.byteLength ?? 0,
        helperMemoryBytes: hqStats?.helperMemoryBytes ?? [],
        layered: hqStats?.layered ?? false,
        layerError: hqStats?.layerError ?? layerError,
        backend: 'webgpu',
      },
    });
  } catch (error) {
    // A failed map or submit can surface before `device.lost` settles: give the loss a moment to show, so a
    // decode stopped by it always fails with `device-lost` (the client's failover keys on that code).
    if (lost === null && !signal.aborted && runtime !== null) {
      const rt = await runtime.catch(() => null);
      if (rt !== null) await Promise.race([rt.lost.catch(() => undefined), new Promise((resolve) => setTimeout(resolve, LOST_WAIT_MS))]);
    }
    if (lost !== null) throw deviceLostError();
    if (signal.aborted) throw new CodedError('decode cancelled', 'cancelled');
    throw error;
  } finally {
    running.delete(request.id);
  }
}

async function handle(request: Request): Promise<void> {
  switch (request.type) {
    case 'init': {
      const first = runtime === null;
      runtime ??= start(request);
      const rt = await runtime;
      post({ type: 'ready', id: request.id, build: buildOf(rt) });
      if (first) {
        // After `ready`, so init never waits for them; each change reaches the client as a build update.
        rt.helpers.onChange = () => post({ type: 'build', id: 0, build: buildOf(rt) });
        rt.helpers.launch();
      }
      return;
    }
    case 'load':
      return load(request);
    case 'decode':
      return decode(request);
    case 'cancel':
      running.get(request.id)?.abort();
      // Test hook: from here on nothing more is posted for this id (onChunk checks the signal).
      if (request.debugAck === true) post({ type: 'cancelHandled', id: request.id });
      return;
  }
}

scope.addEventListener('message', (event) => {
  const request = event.data;
  handle(request).catch((error: unknown) => {
    post({
      type: 'error',
      id: request.id,
      message: errorText(error),
      ...(error instanceof CodedError ? { code: error.code } : {}),
    });
  });
});
