/**
 * Browser picotone decoder: `.pico` bytes in, planar `Float32Array`s out.
 *
 * Decoding runs in a dedicated module worker, never on the calling thread.
 * With `backend: "wasm"` (the default) that is `worker.js`: it picks the
 * threaded WebAssembly build when the page is cross-origin isolated and the
 * single-threaded SIMD build otherwise. With `backend: "webgpu"` it is
 * `gpu-worker.js`: the networks run on the GPU, the rest in WebAssembly. See
 * {@link PicotoneDecoder.build}.
 *
 * ```ts
 * const decoder = await PicotoneDecoder.create({ baseUrl: "/static/picotone/" });
 * await decoder.loadModel("encodec_48khz");
 * const playback = decoder.play(audioContext, picoBytes, { loop: true });
 * ```
 */

import type {
  BackendOption,
  BuildInfo,
  BuildPreference,
  ChunkResponse,
  ErrorCode,
  ErrorResponse,
  DecodeStats,
  Fault,
  HqWorkers,
  InitRequest,
  ModelInfo,
  ModelName,
  Request,
  Response,
} from "./protocol.js";

export type {
  Backend,
  BackendOption,
  Fault,
  BuildInfo,
  HqWorkers,
  BuildPreference,
  ErrorCode,
  DecodeStats,
  ModelInfo,
  ModelName,
} from "./protocol.js";
export { type PicoInfo, readPicoHeader } from "./pico-header.js";
import { readPicoHeader } from "./pico-header.js";

/** Options of {@link PicotoneDecoder.create}. */
export interface PicotoneOptions {
  /**
   * Directory holding `worker.js`, `pkg-st/`, `pkg-st-fma/` and `pkg-mt/`. Relative URLs
   * resolve against the document. Defaults to the directory of this module.
   */
  readonly baseUrl?: string | URL;
  /**
   * Directory holding `<model>.json`, `<model>.safetensors`, `cx2-tables.json` and the
   * `.ecxm` tables it lists. Defaults to `<baseUrl>models/`.
   */
  readonly modelsUrl?: string | URL;
  /** Worker script URL of the `wasm` backend. Defaults to `<baseUrl>worker.js`. */
  readonly workerUrl?: string | URL;
  /**
   * Where the networks run: `wasm` (default), `webgpu` or `auto`.
   *
   * - `webgpu` needs a secure context and a hardware adapter; without them `create` rejects with code
   *   `webgpu-unavailable`. A lost GPU device fails the running and later decodes with code `device-lost`.
   * - `auto` starts the `webgpu` worker and, if it cannot start, the `wasm` one; `build.reason` then says
   *   why WebGPU was not used. If the GPU device is lost, the decoder switches to `wasm` for good: it ends
   *   the GPU worker, starts the WebAssembly one, loads the models that were loaded, and continues each
   *   running decode from its first undelivered sample (`onChunk`, the result and `play()` go on; the
   *   result's `stats` are the continuation's). To do so it keeps a copy of each decode's file and layer
   *   while the decode runs on the GPU, also with `transfer: true`.
   */
  readonly backend?: BackendOption;
  /** Worker script URL of the `webgpu` backend (a module worker). Defaults to `<baseUrl>gpu-worker.js`. */
  readonly gpuWorkerUrl?: string | URL;
  /**
   * The `webgpu` backend's HQ helper workers: `cx2` page decoders and `render` synthesis workers, each
   * defaulting to `min(2, max(0, navigator.hardwareConcurrency - 2))`; 0 runs that stage in the GPU worker
   * itself. The output is the same either way. `build.hqWorkers` says how many started.
   */
  readonly hqWorkers?: HqWorkers;
  /** Called once when `auto` switches from `webgpu` to `wasm` after a device loss, with the new `build`. */
  readonly onBackendChange?: (build: BuildInfo) => void;
  /** Test hook: a fault for the `webgpu` worker to inject (see {@link Fault}). */
  readonly fault?: Fault;
  /** Which build to run; `auto` (default) uses threads when the page allows. */
  readonly build?: BuildPreference;
  /** Thread pool size of the threaded build; default `navigator.hardwareConcurrency`. */
  readonly threads?: number;
  /**
   * Whether the single-threaded build may be the relaxed SIMD one (default
   * true). It is used where the browser has relaxed SIMD and is about a third
   * faster; its output differs from the plain build's by float rounding only.
   */
  readonly relaxedSimd?: boolean;
  /**
   * Cache Storage bucket for model files (default `picotone-models-v1`), or
   * null to rely on the HTTP cache only. Cache Storage needs a secure context;
   * elsewhere the HTTP cache is used regardless.
   */
  readonly cacheName?: string | null;
}

/** Decoding progress. */
export interface DecodeProgress {
  readonly segmentsDone: number;
  readonly segmentCount: number;
  /** Final samples per channel emitted so far. */
  readonly samplesDone: number;
  readonly audioLength: number;
}

/** Final samples `[offset, offset + length)` of a decode, planar. */
export interface DecodedChunk {
  readonly sampleRate: number;
  readonly offset: number;
  readonly length: number;
  readonly audioLength: number;
  readonly channels: readonly Float32Array<ArrayBuffer>[];
  /** Milliseconds since the worker started decoding. */
  readonly elapsedMs: number;
}

/** Options of {@link PicotoneDecoder.decode}. */
export interface DecodeOptions {
  readonly onChunk?: (chunk: DecodedChunk) => void;
  readonly onProgress?: (progress: DecodeProgress) => void;
  readonly signal?: AbortSignal;
  /** Segments in the first chunk (default 1, so playback can start early). See `chunkSegments` for webgpu. */
  readonly firstChunkSegments?: number;
  /**
   * Most segments per later chunk (default 16 threaded, 8 single and webgpu). Chunk
   * sizes double up to this. A segment is ~1 s of audio (for the causal
   * 24 kHz model, 1 s of latent frames). Larger chunks cost a little less
   * per call and hold more memory while decoding; smaller ones arrive sooner.
   * With `backend: "webgpu"` both options count pages of HQ frames (the GPU
   * windows) and have no effect on EnCodec files, whose chunk sizes the GPU
   * engine sets when it loads the model.
   */
  readonly chunkSegments?: number;
  /** Transfer (detach) the caller's buffer instead of copying it. */
  readonly transfer?: boolean;
  /**
   * First playable sample to decode (default 0): a seek. Chunk offsets stay
   * counted from the start of the file; the result holds the samples from here
   * on. The output equals the same samples of a whole-file decode.
   */
  readonly startSample?: number;
  /**
   * The file's enhancement layer (`.picol`; HQ only): the decode is then the
   * combined stream's, as if the file held all the codebooks. A layer that
   * is not this file's, or is damaged, is left out and the file plays alone
   * (`stats.layered` false, `stats.layerError` says why). To upgrade a
   * playing file once its layer arrives, stop it and play again with the
   * layer from the current position (`startSample`).
   */
  readonly layer?: ArrayBuffer | ArrayBufferView;
}

/** A whole decoded file (from `startSample` on, after a seek). */
export interface DecodedAudio {
  readonly sampleRate: number;
  /** Samples per channel. */
  readonly length: number;
  /** First playable sample held (the decode's `startSample`). */
  readonly startSample: number;
  readonly channels: readonly Float32Array<ArrayBuffer>[];
  readonly stats: DecodeStats;
}

/** Options of {@link PicotoneDecoder.play}. */
export interface PlayOptions extends DecodeOptions {
  /** Where to connect the sources (default `context.destination`). */
  readonly destination?: AudioNode;
  /**
   * When to start: `auto` (default) as soon as the buffered audio should
   * outlast the rest of the decode at the measured speed (immediately after
   * the first chunk when decoding is faster than realtime); a number starts
   * once that many seconds are decoded.
   */
  readonly prebuffer?: "auto" | number;
  /** Seconds between "ready" and the first sample, to absorb scheduling jitter (default 0.05). */
  readonly startDelay?: number;
  /**
   * Loop gaplessly once the file is decoded (AudioBufferSourceNode `loop`).
   * A file made with `picotone encode --loop` joins its end to its start
   * without a click, so no loop region is needed; other files click slightly
   * at the seam because EnCodec's first and last few ms are not faithful.
   */
  readonly loop?: boolean;
  /** Loop region in seconds (default: the whole file). */
  readonly loopStart?: number;
  readonly loopEnd?: number;
  /** Called when the first sample is scheduled, with ms since `play()` was called. */
  readonly onStart?: (timeToFirstAudioMs: number) => void;
  /** Called when a chunk arrived too late and playback paused for `gapSeconds`. */
  readonly onUnderrun?: (gapSeconds: number) => void;
}

/** A running {@link PicotoneDecoder.play}. */
export interface Playback {
  /** Resolves with the whole decoded file once decoding finishes. */
  readonly decoded: Promise<DecodedAudio>;
  /** Resolves with the time to first audio in ms once playback is scheduled. */
  readonly started: Promise<number>;
  /** Stops playback and cancels the decode. */
  stop(): void;
  /** Number of underruns so far. */
  readonly underruns: number;
}

type Listener = (message: Response) => void;

/** An error from the decoder worker; `code` says which kind, when it is one of {@link ErrorCode}. */
export class PicotoneError extends Error {
  override readonly name = "PicotoneError";
  readonly code: ErrorCode | null;

  constructor(message: string, code: ErrorCode | null = null) {
    super(message);
    this.code = code;
  }
}

function workerError(message: ErrorResponse): PicotoneError {
  return new PicotoneError(message.message, message.code ?? null);
}

function disposedError(): PicotoneError {
  return new PicotoneError("the decoder was disposed", "disposed");
}

/** A worker script to start and its init request. */
interface WorkerStart {
  readonly url: URL;
  readonly name: string;
  readonly init: InitRequest;
}

/** How long the GPU worker may take to answer init before it counts as unavailable. */
const GPU_INIT_TIMEOUT_MS = 10_000;

/**
 * Starts a decoder worker and waits for its `ready`; a worker that fails to start is terminated. With
 * `timeoutMs`, a worker that has not answered by then fails with `webgpu-unavailable` (the GPU worker only).
 */
async function startWorker(start: WorkerStart, timeoutMs: number | null = null): Promise<{ worker: Worker; build: BuildInfo }> {
  const worker = new Worker(start.url, { type: "module", name: start.name });
  let timer: ReturnType<typeof setTimeout> | undefined;
  const build = await new Promise<BuildInfo>((resolve, reject) => {
    if (timeoutMs !== null) {
      timer = setTimeout(() => {
        reject(
          new PicotoneError(
            `WebGPU is unavailable: the GPU worker did not answer init within ${String(timeoutMs / 1000)} s`,
            "webgpu-unavailable",
          ),
        );
      }, timeoutMs);
    }
    const onMessage = (event: MessageEvent<Response>): void => {
      const message = event.data;
      if (message.id !== 0 || (message.type !== "ready" && message.type !== "error")) {
        return;
      }
      worker.removeEventListener("message", onMessage);
      if (message.type === "ready") {
        resolve(message.build);
      } else if (message.type === "error") {
        reject(workerError(message));
      }
    };
    worker.addEventListener("message", onMessage);
    worker.addEventListener("error", (event) => {
      reject(new Error(`decoder worker failed to start: ${event.message}`));
    });
    worker.postMessage(start.init satisfies Request);
  })
    .catch((error: unknown) => {
      // A worker that could not start (no WebGPU, say) is not left running.
      worker.terminate();
      throw error;
    })
    .finally(() => clearTimeout(timer));
  return { worker, build };
}

/** A request waiting for replies, and the worker it was sent to. */
interface Pending {
  readonly listener: Listener;
  readonly worker: Worker;
}

/** The decoder worker and its loaded models. */
export class PicotoneDecoder {
  #build: BuildInfo;
  #worker: Worker;
  readonly #mode: BackendOption;
  /** How to start the WebAssembly worker (for `auto`'s switch after a device loss). */
  readonly #wasmStart: WorkerStart;
  readonly #onBackendChange: ((build: BuildInfo) => void) | null;
  readonly #modelsUrl: string;
  readonly #cacheName: string | null;
  readonly #listeners = new Map<number, Pending>();
  /** The models loaded so far and their weight precision, to load again after a switch. */
  readonly #models = new Map<ModelName, "f32" | "f16" | undefined>();
  /** While `auto` switches to `wasm`: settles when the WebAssembly worker holds the models. */
  #switching: Promise<void> | null = null;
  /** Rejects the running switch (for `dispose`). */
  #abandonSwitch: ((error: unknown) => void) | null = null;
  #disposed = false;
  #nextId = 1;

  private constructor(
    started: { worker: Worker; build: BuildInfo },
    mode: BackendOption,
    wasmStart: WorkerStart,
    onBackendChange: ((build: BuildInfo) => void) | null,
    modelsUrl: string,
    cacheName: string | null,
  ) {
    this.#worker = started.worker;
    this.#build = started.build;
    this.#mode = mode;
    this.#wasmStart = wasmStart;
    this.#onBackendChange = onBackendChange;
    this.#modelsUrl = modelsUrl;
    this.#cacheName = cacheName;
    this.#attach(started.worker);
  }

  /**
   * The backend and build in use and why it was chosen (after an `auto` switch, the WebAssembly one). On the GPU
   * backend it follows the HQ helper workers as they start or drop out (`hqWorkers`, `reason`).
   */
  get build(): BuildInfo {
    return this.#build;
  }

  /** Starts the worker of the chosen backend and its WebAssembly build. */
  static async create(options: PicotoneOptions = {}): Promise<PicotoneDecoder> {
    const documentUrl = typeof location === "undefined" ? import.meta.url : location.href;
    const baseUrl = new URL(options.baseUrl ?? new URL(".", import.meta.url), documentUrl).href;
    // Explicit URLs resolve against the document; defaults live under baseUrl.
    const modelsUrl =
      options.modelsUrl === undefined
        ? new URL("models/", baseUrl).href
        : new URL(options.modelsUrl, documentUrl).href;
    const mode = options.backend ?? "wasm";
    const common = {
      type: "init",
      id: 0,
      baseUrl,
      prefer: options.build ?? "auto",
      threads: options.threads ?? 0,
      relaxedSimd: options.relaxedSimd ?? true,
    } as const;
    const url = (given: string | URL | undefined, file: string): URL =>
      given === undefined ? new URL(file, baseUrl) : new URL(given, documentUrl);
    const wasmStart: WorkerStart = {
      url: url(options.workerUrl, "worker.js"),
      name: "picotone",
      init: { ...common, backend: "wasm" },
    };
    const gpuStart: WorkerStart = {
      url: url(options.gpuWorkerUrl, "gpu-worker.js"),
      name: "picotone-gpu",
      init: {
        ...common,
        backend: "webgpu",
        ...(options.fault === undefined ? {} : { fault: options.fault }),
        ...(options.hqWorkers === undefined ? {} : { hqWorkers: options.hqWorkers }),
      },
    };
    let started: { worker: Worker; build: BuildInfo };
    if (mode === "auto") {
      try {
        started = await startWorker(gpuStart, GPU_INIT_TIMEOUT_MS);
      } catch (error) {
        // Any GPU worker that cannot start (no WebGPU, or a missing script) falls back to WebAssembly.
        const why = error instanceof Error ? error.message : String(error);
        const wasm = await startWorker(wasmStart);
        started = { worker: wasm.worker, build: { ...wasm.build, reason: `${why}; ${wasm.build.reason}` } };
      }
    } else {
      started = await (mode === "webgpu" ? startWorker(gpuStart, GPU_INIT_TIMEOUT_MS) : startWorker(wasmStart));
    }
    const cacheName = options.cacheName === undefined ? "picotone-models-v1" : options.cacheName;
    return new PicotoneDecoder(started, mode, wasmStart, options.onBackendChange ?? null, modelsUrl, cacheName);
  }

  #attach(worker: Worker): void {
    worker.addEventListener("message", (event: MessageEvent<Response>) => {
      // The GPU worker's build updates (its HQ helpers came up or dropped out).
      if (event.data.type === "build") {
        if (worker === this.#worker) {
          this.#build = event.data.build;
        }
        return;
      }
      const pending = this.#listeners.get(event.data.id);
      // Replies of a worker this decoder has left (the GPU worker after a switch) are dropped.
      if (pending?.worker === worker) {
        pending.listener(event.data);
      }
    });
  }

  #send(request: Request, listener: Listener, transfer: Transferable[] = []): void {
    if (this.#disposed) {
      listener({ type: "error", id: request.id, message: disposedError().message, code: "disposed" });
      return;
    }
    this.#listeners.set(request.id, { listener, worker: this.#worker });
    this.#worker.postMessage(request, transfer);
  }

  /** Whether `error` is a device loss that `auto` recovers from by switching to `wasm`. */
  #recovers(error: unknown): error is PicotoneError {
    return (
      this.#mode === "auto" &&
      error instanceof PicotoneError &&
      error.code === "device-lost" &&
      (this.#build.backend === "webgpu" || this.#switching !== null)
    );
  }

  /**
   * `auto` after a device loss: ends the GPU worker, starts the WebAssembly one and loads the models that
   * were loaded. Every request still waiting on the GPU worker gets a `device-lost` error at once (and
   * recovers through this same switch). Later calls wait for it; `onBackendChange` runs once, before the
   * running decodes continue.
   */
  #failover(why: string): Promise<void> {
    if (this.#switching !== null) {
      return this.#switching;
    }
    if (this.#build.backend !== "webgpu") {
      return Promise.resolve();
    }
    const old = this.#worker;
    let settle: { resolve: () => void; reject: (error: unknown) => void } = { resolve: () => {}, reject: () => {} };
    const switching = new Promise<void>((resolve, reject) => {
      settle = { resolve, reject };
    });
    switching.catch(() => undefined);
    this.#switching = switching;
    // dispose() during the switch rejects it at once, so nothing waits for the WebAssembly worker.
    this.#abandonSwitch = settle.reject;
    old.terminate();
    for (const [id, pending] of [...this.#listeners]) {
      if (pending.worker === old) {
        pending.listener({ type: "error", id, message: why, code: "device-lost" });
      }
    }
    const run = async (): Promise<void> => {
      const { worker, build } = await startWorker(this.#wasmStart);
      if (this.#disposed) {
        worker.terminate();
        throw disposedError();
      }
      this.#attach(worker);
      this.#worker = worker;
      this.#build = { ...build, reason: `switched to WebAssembly after ${why}; ${build.reason}` };
      await Promise.all(
        [...this.#models].map(([name, dtype]) => this.#load(name, dtype === undefined ? {} : { dtype })),
      );
    };
    run().then(
      () => {
        this.#abandonSwitch = null;
        if (this.#disposed) {
          return;
        }
        this.#switching = null;
        try {
          this.#onBackendChange?.(this.#build);
        } catch (error) {
          // The caller's callback failing must not stop the switch (nor surface as an unhandled rejection).
          console.error("picotone: onBackendChange threw", error);
        }
        settle.resolve();
      },
      // A switch that failed leaves the decoder unusable: later calls reject with its error.
      (error: unknown) => {
        this.#abandonSwitch = null;
        settle.reject(error);
      },
    );
    return switching;
  }

  /**
   * Fetches (once; later calls hit the cache) and builds a decoder-only model,
   * with the cx2 tables `cx2-tables.json` lists for it. Both models can be
   * loaded at the same time; `decode` picks the one the file names and the
   * table by the hash the file stores. `dac44` (HQ) loads the `dac44_vocos`
   * network. `dtype` picks the weight precision of the GPU EnCodec models
   * (default `f32`); the `wasm` backend and HQ take f32 only.
   */
  async loadModel(
    name: ModelName,
    options: {
      readonly onProgress?: (loaded: number, total: number) => void;
      readonly dtype?: "f32" | "f16";
    } = {},
  ): Promise<ModelInfo> {
    for (;;) {
      if (this.#switching !== null) {
        await this.#switching;
      }
      try {
        const model = await this.#load(name, options);
        this.#models.set(name, options.dtype);
        return model;
      } catch (error) {
        if (!this.#recovers(error)) {
          throw error;
        }
        // A load cut by a device loss runs again on the WebAssembly worker.
        await this.#failover(error.message);
      }
    }
  }

  #load(
    name: ModelName,
    options: {
      readonly onProgress?: (loaded: number, total: number) => void;
      readonly dtype?: "f32" | "f16";
    },
  ): Promise<ModelInfo> {
    const id = this.#nextId++;
    return new Promise<ModelInfo>((resolve, reject) => {
      this.#send(
        {
          type: "load",
          id,
          model: name,
          modelsUrl: this.#modelsUrl,
          cacheName: this.#cacheName,
          ...(options.dtype === undefined ? {} : { dtype: options.dtype }),
        },
        (message) => {
          if (message.type === "loadProgress") {
            options.onProgress?.(message.loaded, message.total);
          } else if (message.type === "loaded") {
            this.#listeners.delete(id);
            resolve(message.model);
          } else if (message.type === "error") {
            this.#listeners.delete(id);
            reject(workerError(message));
          }
        },
      );
    });
  }

  /** Decodes a whole `.pico` file, streaming final chunks to `onChunk` as they finish. */
  decode(bytes: ArrayBuffer | ArrayBufferView, options: DecodeOptions = {}): Promise<DecodedAudio> {
    const info = readPicoHeader(bytes);
    const startSample = options.startSample ?? 0;
    if (!Number.isInteger(startSample) || startSample < 0 || startSample >= info.audioLength) {
      return Promise.reject(new Error(`startSample ${String(startSample)} is outside the file`));
    }
    const buffer = toTransferable(bytes, options.transfer === true);
    const layer = options.layer === undefined ? null : toTransferable(options.layer, options.transfer === true);
    const channels = Array.from(
      { length: info.channels },
      () => new Float32Array(info.audioLength - startSample),
    );
    const t0 = performance.now();
    return new Promise<DecodedAudio>((resolve, reject) => {
      if (options.signal?.aborted === true) {
        reject(new PicotoneError("decode aborted", "cancelled"));
        return;
      }
      // The request now running (a continuation after an `auto` switch gets a new one) and its worker.
      let id = 0;
      let worker: Worker | null = null;
      let ended = false;
      // The first sample not delivered yet: where a continuation starts.
      let next = startSample;
      let firstChunkMs = -1;
      // Requests sent for this decode (a continuation is the second).
      let issues = 0;
      // From the GPU worker's chunks: whether the layer is used (for stats the client must make itself).
      let layerInfo: { layered: boolean; layerError: string | null } | null = null;
      // While the decode runs on the GPU under `auto`: copies of the file and layer, to continue on wasm.
      let kept: { readonly bytes: ArrayBuffer; readonly layer: ArrayBuffer | null } | null = null;
      const end = (): void => {
        ended = true;
        kept = null;
        this.#listeners.delete(id);
        options.signal?.removeEventListener("abort", abort);
      };
      const fail = (error: unknown): void => {
        if (!ended) {
          end();
          reject(error);
        }
      };
      const audio = (stats: DecodeStats): DecodedAudio => ({
        sampleRate: info.sampleRate,
        length: info.audioLength - startSample,
        startSample,
        channels,
        stats,
      });
      // The listener goes at once: chunks of this decode still in flight are dropped. A cancel during a
      // switch stops the continuation from being sent.
      const abort = (): void => {
        if (ended) {
          return;
        }
        const running = worker;
        const runningId = id;
        end();
        running?.postMessage({ type: "cancel", id: runningId } satisfies Request);
        reject(new PicotoneError("decode aborted", "cancelled"));
      };
      options.signal?.addEventListener("abort", abort, { once: true });
      const issue = (from: number, data: ArrayBuffer, lay: ArrayBuffer | null): void => {
        if (ended) {
          return;
        }
        if (this.#switching !== null) {
          this.#switching.then(() => issue(from, data, lay), fail);
          return;
        }
        // A continuation's chunk times count from the first request (GPU time and the switch included).
        const offsetMs = issues === 0 ? 0 : performance.now() - t0;
        issues += 1;
        if (this.#disposed) {
          fail(disposedError());
          return;
        }
        kept =
          this.#mode === "auto" && this.#build.backend === "webgpu"
            ? { bytes: data.slice(0), layer: lay?.slice(0) ?? null }
            : null;
        id = this.#nextId++;
        worker = this.#worker;
        const requestId = id;
        this.#send(
          {
            type: "decode",
            id,
            bytes: data,
            layer: lay,
            startSample: from,
            firstChunkSegments: options.firstChunkSegments ?? 1,
            chunkSegments:
              options.chunkSegments ?? (this.#build.backend === "wasm" && this.#build.kind === "threaded" ? 16 : 8),
          },
          (message) => {
            if (ended || requestId !== id) {
              return;
            }
            if (message.type === "chunk") {
              const chunk = toChunk(message, offsetMs);
              if (message.layered !== undefined) {
                layerInfo = { layered: message.layered, layerError: message.layerError ?? null };
              }
              chunk.channels.forEach((d, c) => channels[c]?.set(d, chunk.offset - startSample));
              next = Math.max(next, chunk.offset + chunk.length);
              if (firstChunkMs < 0) {
                firstChunkMs = chunk.elapsedMs;
              }
              options.onChunk?.(chunk);
              options.onProgress?.({
                segmentsDone: message.segmentsDone,
                segmentCount: message.segmentCount,
                samplesDone: message.offset + message.length,
                audioLength: message.audioLength,
              });
            } else if (message.type === "done") {
              end();
              resolve(audio(message.stats));
            } else if (message.type === "error") {
              const error = workerError(message);
              const copy = kept;
              this.#listeners.delete(requestId);
              if (copy === null || !this.#recovers(error)) {
                fail(error);
                return;
              }
              const switching = this.#failover(error.message);
              if (next >= info.audioLength) {
                // Every sample arrived before the loss; only `done` is missing. The decode ends now, whatever
                // becomes of the switch.
                end();
                resolve(audio(lostStats(t0, firstChunkMs, (info.audioLength - startSample) / info.sampleRate, layerInfo)));
                return;
              }
              switching.then(() => issue(next, copy.bytes, copy.layer), fail);
            }
          },
          lay === null ? [data] : [data, lay],
        );
      };
      issue(startSample, buffer, layer);
    });
  }

  /** Decodes a whole file into an `AudioBuffer`, e.g. to cache a sound effect or loop. */
  async decodeToAudioBuffer(
    context: BaseAudioContext,
    bytes: ArrayBuffer | ArrayBufferView,
    options: DecodeOptions = {},
  ): Promise<AudioBuffer> {
    return toAudioBuffer(context, await this.decode(bytes, options));
  }

  /**
   * Streams a file into `context`: playback starts once the first chunk (or
   * enough of the file, see {@link PlayOptions.prebuffer}) is decoded. With
   * `startSample`, playback starts there (a seek); a loop still wraps to its
   * `loopStart`.
   */
  play(context: AudioContext, bytes: ArrayBuffer | ArrayBufferView, options: PlayOptions = {}): Playback {
    const t0 = performance.now();
    const info = readPicoHeader(bytes);
    const startSample = options.startSample ?? 0;
    const startSeconds = startSample / info.sampleRate;
    const destination = options.destination ?? context.destination;
    const startDelay = options.startDelay ?? 0.05;
    const prebuffer = options.prebuffer ?? "auto";
    const controller = new AbortController();
    options.signal?.addEventListener("abort", () => controller.abort(), { once: true });
    const sources: AudioBufferSourceNode[] = [];
    const pending: DecodedChunk[] = [];
    let startTime = -1;
    let underruns = 0;
    const duration = info.audioLength / info.sampleRate;
    const loopStart = Math.min(Math.max(0, options.loopStart ?? 0), duration);
    const loopEnd = Math.min(Math.max(loopStart, options.loopEnd ?? duration), duration);
    // Seconds into the file where the streamed copy hands over to the loop.
    const handover = options.loop === true ? loopEnd : null;
    let lastChunkAt = t0;
    let lastChunkWall = 0;
    let resolveStarted: (ms: number) => void = () => {};
    const started = new Promise<number>((resolve) => {
      resolveStarted = resolve;
    });

    const schedule = (chunk: DecodedChunk): void => {
      const margin = 0.01;
      let when = startTime + (chunk.offset - startSample) / chunk.sampleRate;
      if (when < context.currentTime + margin) {
        const gap = context.currentTime + margin - when;
        startTime += gap;
        when += gap;
        underruns += 1;
        options.onUnderrun?.(gap);
      }
      const source = context.createBufferSource();
      source.buffer = toAudioBuffer(context, chunk);
      source.connect(destination);
      source.start(when);
      if (handover !== null) {
        source.stop(Math.max(when, startTime + handover - startSeconds));
      }
      sources.push(source);
    };

    const readyToStart = (chunk: DecodedChunk): boolean => {
      const decodedSeconds = (chunk.offset + chunk.length - startSample) / chunk.sampleRate;
      const totalSeconds = (chunk.audioLength - startSample) / chunk.sampleRate;
      if (decodedSeconds >= totalSeconds) {
        return true;
      }
      if (typeof prebuffer === "number") {
        return decodedSeconds >= prebuffer;
      }
      // Decode speed so far (× realtime) and the buffer needed to outlast the rest.
      const speed = decodedSeconds / Math.max(1e-3, chunk.elapsedMs / 1000);
      const remaining = totalSeconds - decodedSeconds;
      const needed = speed >= 1 ? 0 : (remaining * (1 - speed)) / speed;
      // Chunks grow, so the next one may take about twice as long as the last.
      return decodedSeconds >= Math.max(needed * 1.1, 2 * lastChunkWall);
    };

    const decoded = this.decode(bytes, {
      ...options,
      signal: controller.signal,
      onChunk: (chunk) => {
        const now = performance.now();
        lastChunkWall = (now - lastChunkAt) / 1000;
        lastChunkAt = now;
        // Nothing reaches the caller after stop().
        if (controller.signal.aborted) {
          return;
        }
        options.onChunk?.(chunk);
        if (startTime >= 0) {
          schedule(chunk);
          return;
        }
        pending.push(chunk);
        if (readyToStart(chunk)) {
          startTime = context.currentTime + startDelay;
          for (const queued of pending.splice(0)) {
            schedule(queued);
          }
          const ms = performance.now() - t0 + startDelay * 1000;
          options.onStart?.(ms);
          resolveStarted(ms);
        }
      },
    });

    if (options.loop === true) {
      void decoded.then(async (audio) => {
        if (controller.signal.aborted) {
          return;
        }
        // After a seek the decode lacks the file's start; the loop needs all of it.
        if (audio.startSample > 0) {
          audio = await this.decode(bytes, {
            signal: controller.signal,
            ...(options.layer === undefined ? {} : { layer: options.layer }),
          });
        }
        // Hand over to one looping source exactly where the streamed copy stops
        // (loopEnd), continuing from loopStart.
        const source = context.createBufferSource();
        source.buffer = toAudioBuffer(context, audio);
        source.loop = true;
        source.loopStart = loopStart;
        source.loopEnd = loopEnd;
        source.connect(destination);
        const at = startTime + loopEnd - startSeconds;
        if (at >= context.currentTime) {
          source.start(at, loopStart);
        } else {
          // Decoding finished after the streamed copy ran out (underrun): join the loop in phase.
          const late = context.currentTime - at;
          const span = Math.max(1e-3, loopEnd - loopStart);
          source.start(context.currentTime, loopStart + (late % span));
        }
        sources.push(source);
      });
    }

    return {
      decoded,
      started,
      stop: () => {
        controller.abort();
        for (const source of sources) {
          try {
            source.stop();
          } catch {
            // Not started yet or already stopped.
          }
          source.disconnect();
        }
      },
      get underruns() {
        return underruns;
      },
    };
  }

  /** Terminates the worker. */
  dispose(): void {
    if (this.#disposed) {
      return;
    }
    this.#disposed = true;
    this.#worker.terminate();
    // Pending loads and decodes reject with `disposed` (also those waiting for a switch).
    const error = disposedError();
    for (const [id, pending] of [...this.#listeners]) {
      pending.listener({ type: "error", id, message: error.message, code: "disposed" });
    }
    this.#listeners.clear();
    this.#abandonSwitch?.(error);
    this.#abandonSwitch = null;
  }
}

/** A chunk; `offsetMs` is when a continuation was sent, so `elapsedMs` counts from the decode's start. */
function toChunk(message: ChunkResponse, offsetMs: number): DecodedChunk {
  return {
    sampleRate: message.sampleRate,
    offset: message.offset,
    length: message.length,
    audioLength: message.audioLength,
    channels: message.channels,
    elapsedMs: message.elapsedMs + offsetMs,
  };
}

/**
 * The stats of a decode whose samples all arrived before the device was lost (its `done` never came): the
 * client's times, the layer as the chunks reported it, and `NaN` for what only the worker measures.
 */
function lostStats(
  t0: number,
  firstChunkMs: number,
  audioSeconds: number,
  layer: { layered: boolean; layerError: string | null } | null,
): DecodeStats {
  const decodeMs = performance.now() - t0;
  return {
    decodeMs,
    firstChunkMs,
    audioSeconds,
    speed: audioSeconds / Math.max(1e-3, decodeMs / 1000),
    cx2Ms: Number.NaN,
    networkMs: Number.NaN,
    firstChunkMemoryBytes: Number.NaN,
    memoryBytes: Number.NaN,
    helperMemoryBytes: [],
    layered: layer?.layered ?? false,
    layerError: layer?.layerError ?? null,
    backend: "webgpu",
  };
}

function toTransferable(bytes: ArrayBuffer | ArrayBufferView, transfer: boolean): ArrayBuffer {
  if (bytes instanceof ArrayBuffer) {
    return transfer ? bytes : bytes.slice(0);
  }
  const whole =
    bytes.buffer instanceof ArrayBuffer &&
    bytes.byteOffset === 0 &&
    bytes.byteLength === bytes.buffer.byteLength;
  if (transfer && whole) {
    return bytes.buffer as ArrayBuffer;
  }
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength));
  return copy.buffer;
}

/** Copies planar audio into an `AudioBuffer` of its own sample rate. */
export function toAudioBuffer(
  context: BaseAudioContext,
  audio: { readonly sampleRate: number; readonly channels: readonly Float32Array<ArrayBuffer>[] },
): AudioBuffer {
  const length = audio.channels[0]?.length ?? 0;
  const buffer = context.createBuffer(audio.channels.length, Math.max(1, length), audio.sampleRate);
  audio.channels.forEach((data, c) => buffer.copyToChannel(data, c));
  return buffer;
}

/** Encodes planar audio as a WAV file (32-bit float by default, or 16-bit PCM). */
export function encodeWav(
  audio: { readonly sampleRate: number; readonly channels: readonly Float32Array[] },
  format: "float32" | "int16" = "float32",
): ArrayBuffer {
  const channels = audio.channels.length;
  const length = audio.channels[0]?.length ?? 0;
  const bytesPerSample = format === "float32" ? 4 : 2;
  const dataBytes = length * channels * bytesPerSample;
  const out = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(out);
  const text = (at: number, value: string): void => {
    for (let i = 0; i < value.length; i += 1) {
      view.setUint8(at + i, value.charCodeAt(i));
    }
  };
  text(0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  text(8, "WAVE");
  text(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, format === "float32" ? 3 : 1, true);
  view.setUint16(22, channels, true);
  view.setUint32(24, audio.sampleRate, true);
  view.setUint32(28, audio.sampleRate * channels * bytesPerSample, true);
  view.setUint16(32, channels * bytesPerSample, true);
  view.setUint16(34, bytesPerSample * 8, true);
  text(36, "data");
  view.setUint32(40, dataBytes, true);
  let at = 44;
  for (let t = 0; t < length; t += 1) {
    for (const data of audio.channels) {
      const v = data[t] ?? 0;
      if (format === "float32") {
        view.setFloat32(at, v, true);
      } else {
        const clamped = Math.max(-1, Math.min(1, v));
        view.setInt16(at, Math.round(clamped * 32767), true);
      }
      at += bytesPerSample;
    }
  }
  return out;
}
