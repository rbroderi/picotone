/**
 * Messages between {@link PicotoneDecoder} (any thread) and its dedicated
 * decoder worker: `worker.js` (WebAssembly) or `gpu-worker.js` (WebGPU, built
 * from `web/src/worker.ts`). Shared by all sides; no runtime code.
 */

/** Where the networks run: WebAssembly on the CPU, or WebGPU. */
export type Backend = "wasm" | "webgpu";

/** The backend a client asks for: one of {@link Backend}, or `auto` (WebGPU when available, else WebAssembly). */
export type BackendOption = Backend | "auto";

/**
 * The code spaces a `.pico` file can use, as its header names them: the two
 * published EnCodec models, and `dac44`, the HQ codec's DAC 44.1 kHz codes
 * (decoded by the `dac44_vocos` network).
 */
export type ModelName = "encodec_24khz" | "encodec_48khz" | "dac44";

/** Which WebAssembly build to run. `auto` picks `threaded` when possible. */
export type BuildPreference = "auto" | "threaded" | "single";

/** The build the worker chose, and why. */
export interface BuildInfo {
  /** Where the networks run. */
  readonly backend: Backend;
  /** For `webgpu`: the adapter's vendor and architecture (`amd rdna-3`, say); null for `wasm`. */
  readonly gpu: string | null;
  /**
   * `threaded`: rayon over a Web Worker pool. `single`: one thread, SIMD only. The WebGPU worker runs the
   * single-threaded module for everything but the networks, so it is `single`.
   */
  readonly kind: "threaded" | "single";
  /**
   * Whether the build uses relaxed SIMD (fused multiply-add). Only the
   * single-threaded build has such a variant; it is about a third faster.
   */
  readonly relaxedSimd: boolean;
  /** Rayon threads (1 for `single`). */
  readonly threads: number;
  /** `self.crossOriginIsolated` as seen by the worker. */
  readonly crossOriginIsolated: boolean;
  /** `self.isSecureContext` as seen by the worker. */
  readonly isSecureContext: boolean;
  /**
   * `webgpu`: the HQ helper workers in use (see {@link HqWorkers}). They start in the background after
   * `ready`, so this begins at 0 and 0 and the worker sends a {@link BuildResponse} as they come up (the cx2
   * workers once the dac44 tables are loaded) or drop out; `reason` says what is starting and why fewer than
   * asked run. Always 0 and 0 for `wasm`.
   */
  readonly hqWorkers: { readonly cx2: number; readonly render: number };
  /** Human-readable reason for the choice (why threads are unavailable, if so). */
  readonly reason: string;
}

/**
 * Helper workers of the `webgpu` backend's HQ (dac44) decodes, each running the single-threaded WebAssembly
 * module: `cx2` workers range-decode the file's pages ahead of the GPU worker, `render` workers run the
 * synthesis (inverse FFT and overlap-add) of each window's coded channels. The output is the same with any
 * counts. 0 runs that stage in the GPU worker's own thread. The default of each is
 * `min(2, max(0, navigator.hardwareConcurrency - 2))`; a count that is not a whole number of 0 or more turns
 * only that kind off (`build.reason` says so). Init does not wait for them: a decode that starts before a kind
 * is ready runs that stage in the GPU worker.
 */
export interface HqWorkers {
  readonly cx2?: number;
  readonly render?: number;
}

/** A loaded decoder model. */
export interface ModelInfo {
  readonly name: ModelName;
  /** The network that decodes it: the model name, or `dac44_vocos` for `dac44`. */
  readonly network: string;
  readonly sampleRate: number;
  readonly channels: number;
  /** Bytes of weights fetched (0 when served from Cache Storage). */
  readonly fetchedBytes: number;
  /** Whether the weights came from Cache Storage. */
  readonly fromCache: boolean;
  /** Hashes (16 hex digits) of the cx2 tables loaded for the model. */
  readonly tables: readonly string[];
  /** Time to fetch and build the model, in milliseconds. */
  readonly loadMs: number;
  /**
   * WebAssembly memory size after the load, tables included. It never
   * shrinks, so this is the peak so far; it stays the worker's footprint.
   */
  readonly memoryBytes: number;
  /**
   * WebAssembly memory size at each phase of building the network, in
   * order: `start` (before), the network's own phases, `built` (after).
   * Empty when the network was already built.
   */
  readonly loadMemory: Readonly<Record<string, number>>;
}

/**
 * Timing and memory of one decode. A decode whose samples all arrived before the GPU device was lost (under
 * `auto`, its `done` never came) has stats made by the client: `cx2Ms`, `networkMs`, `firstChunkMemoryBytes`
 * and `memoryBytes` are then `NaN` (not measured), and the times are the client's.
 */
export interface DecodeStats {
  /** Wall time of the whole decode in the worker, in milliseconds. */
  readonly decodeMs: number;
  /** Wall time until the first chunk was ready, in milliseconds. */
  readonly firstChunkMs: number;
  /** Decoded audio duration in seconds. */
  readonly audioSeconds: number;
  /** Audio seconds per wall-clock second (× realtime). */
  readonly speed: number;
  /** Of `decodeMs`, the cx2 (entropy) decode of the codes, in milliseconds. */
  readonly cx2Ms: number;
  /** Of `decodeMs`, the network, stereo and trim, in milliseconds. */
  readonly networkMs: number;
  /** WebAssembly memory size after the first chunk. */
  readonly firstChunkMemoryBytes: number;
  /** WebAssembly memory size after the decode (its peak: it never shrinks). */
  readonly memoryBytes: number;
  /**
   * `webgpu`: the WebAssembly memory size of each HQ helper worker after the decode (the cx2 workers', then
   * the render workers'); empty without helpers, for EnCodec files, on `wasm` and in stats made by the client.
   */
  readonly helperMemoryBytes: readonly number[];
  /** Whether the decode used the enhancement layer it was given. */
  readonly layered: boolean;
  /** Why a layer that was given was not used (the base played alone), or null. */
  readonly layerError: string | null;
  /** Where the decode ran. */
  readonly backend: Backend;
}

export interface InitRequest {
  readonly type: "init";
  readonly id: number;
  /** The backend the worker is expected to be (`worker.js` is `wasm`, `gpu-worker.js` is `webgpu`). */
  readonly backend: Backend;
  /** URL of the directory holding `pkg-st/`, `pkg-st-fma/` and `pkg-mt/`. */
  readonly baseUrl: string;
  readonly prefer: BuildPreference;
  /** Whether the single-threaded build may be the relaxed SIMD one. */
  readonly relaxedSimd: boolean;
  /** Thread pool size for the threaded build; 0 means `navigator.hardwareConcurrency`. */
  readonly threads: number;
  /** The `webgpu` worker's HQ helper workers (the WebAssembly worker ignores it); unset counts default. */
  readonly hqWorkers?: HqWorkers;
  /** Test hook of the `webgpu` worker (the WebAssembly worker ignores it); see {@link Fault}. */
  readonly fault?: Fault;
}

/**
 * Faults the `webgpu` worker injects, for tests: `no-adapter` makes init find no adapter (so it answers
 * `webgpu-unavailable`); `lose-device` destroys the device (`device.destroy()`) once the worker has posted
 * `afterChunks` chunk messages over all its decodes, so the running and later decodes fail with `device-lost`.
 */
export type Fault =
  | { readonly kind: "no-adapter" }
  | { readonly kind: "lose-device"; readonly afterChunks: number }
  /** Any decode that finishes loses the device after its last chunk, instead of posting `done`. */
  | { readonly kind: "lose-before-done" }
  /** Init never answers (the client's init timeout ends the worker). */
  | { readonly kind: "no-init-reply" }
  /** The HQ helpers of one kind never answer their init: they time out and that stage stays in the GPU worker. */
  | { readonly kind: "helper-no-start"; readonly helper: "cx2" | "render" }
  /**
   * The first HQ helper of one kind crashes (an uncaught error) when given its `after + 1`-th page or render:
   * the decode it was working for fails, the others go on. `after: -1` (cx2): it crashes on its table load
   * instead, and the others go on without it.
   */
  | { readonly kind: "helper-crash"; readonly helper: "cx2" | "render"; readonly after: number }
  /** Each HQ cx2 helper fails its first `times` table loads (the next `loadModel("dac44")` tries again). */
  | { readonly kind: "helper-tables-fail"; readonly times: number };

export interface LoadRequest {
  readonly type: "load";
  readonly id: number;
  readonly model: ModelName;
  /**
   * URL of the directory holding `<model>.json`, `<model>.safetensors`,
   * `cx2-tables.json` and the `.ecxm` tables it lists.
   */
  readonly modelsUrl: string;
  /** Cache Storage bucket for model files, or null to rely on the HTTP cache. */
  readonly cacheName: string | null;
  /**
   * Weight precision of the GPU EnCodec models (`<model>/weights-<dtype>.bin`; default `f32`). The
   * WebAssembly worker and HQ take f32 only and ignore it.
   */
  readonly dtype?: "f32" | "f16";
}

export interface DecodeRequest {
  readonly type: "decode";
  readonly id: number;
  readonly bytes: ArrayBuffer;
  /** The file's enhancement layer (`.picol`), or null. */
  readonly layer: ArrayBuffer | null;
  /** First playable sample to decode (a seek; 0 for the whole file). */
  readonly startSample: number;
  /** Segments in the first chunk (smaller starts playback sooner). */
  readonly firstChunkSegments: number;
  /** Largest number of segments per later chunk. */
  readonly chunkSegments: number;
}

export interface CancelRequest {
  readonly type: "cancel";
  readonly id: number;
  /**
   * Test hook: the worker answers with a {@link CancelHandledResponse} once it has handled this cancel, so a
   * test can check that nothing more is posted for the id after it. Clients leave it unset (no reply then).
   */
  readonly debugAck?: boolean;
}

export type Request = InitRequest | LoadRequest | DecodeRequest | CancelRequest;

export interface ReadyResponse {
  readonly type: "ready";
  readonly id: number;
  readonly build: BuildInfo;
}

export interface LoadProgressResponse {
  readonly type: "loadProgress";
  readonly id: number;
  readonly loaded: number;
  /** Total bytes, or 0 when the server sent no length. */
  readonly total: number;
}

export interface LoadedResponse {
  readonly type: "loaded";
  readonly id: number;
  readonly model: ModelInfo;
}

export interface ChunkResponse {
  readonly type: "chunk";
  readonly id: number;
  readonly sampleRate: number;
  /** First sample of the chunk, per channel, from the start of the file. */
  readonly offset: number;
  readonly length: number;
  /** Total samples per channel in the file. */
  readonly audioLength: number;
  /** One planar buffer per channel (transferred). */
  readonly channels: Float32Array<ArrayBuffer>[];
  readonly segmentsDone: number;
  readonly segmentCount: number;
  /** Milliseconds since the decode started. */
  readonly elapsedMs: number;
  /** `webgpu` worker: whether the decode uses its layer, and why not (as in the stats, known before `done`). */
  readonly layered?: boolean;
  readonly layerError?: string | null;
}

export interface DoneResponse {
  readonly type: "done";
  readonly id: number;
  readonly stats: DecodeStats;
}

/**
 * Why a request failed, when it is one of these: `webgpu-unavailable` (init: no secure context, no
 * `navigator.gpu`, no adapter, a software adapter or no device), `device-lost` (the GPU device was lost; this
 * and every later decode fail), `cancelled` (the decode was cancelled), `disposed` (the client's decoder was
 * disposed while the request was pending; set by the client, never by a worker).
 */
export type ErrorCode = "webgpu-unavailable" | "device-lost" | "cancelled" | "disposed";

export interface ErrorResponse {
  readonly type: "error";
  readonly id: number;
  readonly message: string;
  readonly code?: ErrorCode;
}

/** `webgpu` worker, id 0: the build changed (HQ helper workers came up or dropped out). */
export interface BuildResponse {
  readonly type: "build";
  readonly id: 0;
  readonly build: BuildInfo;
}

/** Test hook: posted when the worker has handled a cancel that carried `debugAck` (see {@link CancelRequest}). */
export interface CancelHandledResponse {
  readonly type: "cancelHandled";
  readonly id: number;
}

export type Response =
  | ReadyResponse
  | LoadProgressResponse
  | LoadedResponse
  | ChunkResponse
  | DoneResponse
  | ErrorResponse
  | BuildResponse
  | CancelHandledResponse;
