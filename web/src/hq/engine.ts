/**
 * The HQ (dac44) engine: the Vocos network and its post-filter on the GPU (`HqNetwork`), everything else in
 * the picotone WebAssembly module (`HqSplitStream`): cx2, the folded input, synthesis, stereo, trimmer,
 * declicker, limiter, layers and the seek arithmetic. The output equals the native decoder's to float
 * rounding.
 *
 * A decode plans windows of frames in the module, runs each on the GPU, reads the head's raw output (and the
 * post-filter's raw gains) back and pushes it into the module, which returns the samples that became final.
 * Two windows are in flight at a time: the GPU runs one while the CPU turns the previous one into audio.
 *
 * A decode carries no GPU state from window to window (each window's input holds its context; the module's
 * stream holds the rest), and a window's input, uniforms and commands are written and submitted with no await
 * in between, so decodes running at once interleave window by window.
 */

import { type DecodeOptions, type DecodedAudio, type DecodedChunk, type LoadOptions } from '../decoder.js';
import { ErrorScope, requestDevice, throwScopeErrors } from '../gpu.js';
import type { GpuDecoder } from '../load.js';
import { Cx2Reader, PicoError, type WasmChunk, type WasmHqNet, type WasmHqSplitStream, parseHeader } from '../pico.js';
import { type FetchProgress } from '../weights.js';
import { HqNetwork, MAX_CHANNELS } from './network.js';
import { HEAD_WIDTH, PF_BINS, loadHqWeights } from './weights.js';

/** Frames per window beyond its context (the network holds this plus the context on each side). */
const MAX_WINDOW = 640;
const SAMPLE_RATE = 44100;
const WEIGHTS = 'dac44_vocos.safetensors';
const CONFIG = 'dac44_vocos.json';

export interface HqDecodeOptions extends DecodeOptions {
  /** Measurements only: neither declicker nor limiter (as `picotone decode --no-limit --no-declick`). */
  readonly raw?: boolean;
  /**
   * Pages of frames (the file's `unitFrames`) in the first window; overrides the load's `firstChunkFrames`.
   * The module's own minimum still applies.
   */
  readonly firstChunkPages?: number;
  /** Most pages of frames per window (at most 640 frames); overrides the load's `chunkFrames`. */
  readonly chunkPages?: number;
  /** Called with the pages decoded so far and the pages to decode (with `onProgress`, before the chunk). */
  readonly onPages?: (done: number, count: number) => void;
  /** Called once the file is open, before any chunk: whether the layer is used, and why not (as in the stats). */
  readonly onLayer?: (layered: boolean, layerError: string | null) => void;
}

export interface HqStats {
  /** Whether the enhancement layer was used. */
  readonly layered: boolean;
  /** Why the given layer was not used (the base was decoded alone), else null. */
  readonly layerError: string | null;
  /** Milliseconds of cx2 decoding in the module. */
  readonly cx2Ms: number;
  /** Milliseconds of everything else in the module (folded input, synthesis, stereo, declicker, limiter). */
  readonly postMs: number;
  /** Milliseconds spent waiting for the GPU's output. */
  readonly gpuWaitMs: number;
  /** Windows run on the GPU. */
  readonly windows: number;
}

export interface HqDecodedAudio extends DecodedAudio {
  readonly stats: HqStats;
}

interface Staging {
  readonly buf: GPUBuffer;
}

interface InFlight {
  readonly staging: Staging;
  readonly headFloats: number;
  readonly gainFloats: number;
  readonly promise: Promise<void>;
  /** The window's GPU calls' error scope: checked before its output is used. */
  readonly error: Promise<Error | null>;
}

function message(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

async function fetchWithProgress(url: string, onProgress?: FetchProgress): Promise<Uint8Array> {
  const res = await fetch(url);
  if (!res.ok) throw new PicoError(`${url}: HTTP ${res.status}`);
  const total = Number(res.headers.get('content-length') ?? 0);
  if (!onProgress || !res.body || !(total > 0)) {
    const bytes = new Uint8Array(await res.arrayBuffer());
    onProgress?.(bytes.byteLength, bytes.byteLength);
    return bytes;
  }
  const out = new Uint8Array(total);
  const reader = res.body.getReader();
  let at = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (at + value.byteLength > total) throw new PicoError(`${url}: more bytes than its Content-Length`);
    out.set(value, at);
    at += value.byteLength;
    onProgress(at, total);
  }
  if (at !== total) throw new PicoError(`${url}: ${at} of ${total} bytes`);
  return out;
}

export class HqWebGpu implements GpuDecoder {
  readonly name = 'dac44';
  readonly sampleRate = SAMPLE_RATE;
  /** Output channels at most (a file is mono or stereo). */
  readonly channels = MAX_CHANNELS;

  private readonly staging: Staging[] = [];
  private stagingCount = 0;
  private readonly stagingSize: number;
  private readonly firstFrames: number;
  private readonly maxFrames: number;
  /** Null once destroyed. */
  private networkRef: HqNetwork | null;
  private netRef: WasmHqNet | null;

  private get network(): HqNetwork {
    if (!this.networkRef) throw new PicoError('this HQ engine was destroyed');
    return this.networkRef;
  }

  private get net(): WasmHqNet {
    if (!this.netRef) throw new PicoError('this HQ engine was destroyed');
    return this.netRef;
  }

  private constructor(
    readonly device: GPUDevice,
    network: HqNetwork,
    net: WasmHqNet,
    private readonly cx2: Cx2Reader,
    opts: LoadOptions,
  ) {
    this.networkRef = network;
    this.netRef = net;
    const all = Array.from({ length: MAX_CHANNELS }, () => network.hasPostFilter);
    this.stagingSize = network.stagingBytes(network.rowsCap, all);
    this.maxFrames = Math.max(1, Math.min(MAX_WINDOW, Math.floor(opts.chunkFrames ?? MAX_WINDOW)));
    this.firstFrames = Math.max(1, Math.floor(opts.firstChunkFrames ?? 1));
  }

  /**
   * Fetches `dac44_vocos.safetensors` (and its `.json`) from `modelsUrl`, folds the weights, builds the GPU
   * network and loads the WebAssembly module and cx2 tables. `chunkFrames` caps a window (at most 640 frames,
   * the default); `firstChunkFrames` is the smallest first window (the module's own minimum applies too).
   */
  static async load(opts: LoadOptions): Promise<HqWebGpu> {
    if (opts.model !== 'dac44') throw new PicoError(`the HQ engine decodes dac44 files, not ${opts.model}`);
    if ((opts.dtype ?? 'f32') !== 'f32') throw new PicoError('the HQ decoder has f32 weights only');
    const base = opts.modelsUrl.endsWith('/') ? opts.modelsUrl : `${opts.modelsUrl}/`;
    const requested = opts.device ? undefined : requestDevice();
    let loaded: [GPUDevice, Uint8Array, { receptive_frames?: number }, Cx2Reader];
    try {
      loaded = await Promise.all([
        requested ?? (opts.device as GPUDevice),
        fetchWithProgress(`${base}${WEIGHTS}`, opts.onProgress),
        fetchWithProgress(`${base}${CONFIG}`).then((b) => JSON.parse(new TextDecoder().decode(b)) as { receptive_frames?: number }),
        Cx2Reader.load(opts.modelsUrl, opts.wasmUrl),
      ]);
    } catch (e) {
      // A device this call requested is released once it arrives; a caller's device is left alone.
      void requested?.then((d) => d.destroy(), () => undefined);
      throw e;
    }
    const [device, bytes, config, cx2] = loaded;
    let net: WasmHqNet | undefined;
    let network: HqNetwork | undefined;
    try {
      const weights = loadHqWeights(bytes, config);
      // HqNet copies the codebooks into the module; the fetched buffer is not moved.
      net = new cx2.module.HqNet(weights.codebooks.data, weights.context, weights.postFilter !== undefined);
      network = HqNetwork.create(device, weights, { rowsCap: MAX_WINDOW + 2 * weights.context });
      return new HqWebGpu(device, network, net, cx2, opts);
    } catch (e) {
      network?.destroy();
      net?.free();
      // A device this call requested is released; a caller's device is left alone.
      if (!opts.device) device.destroy();
      throw e;
    }
  }

  /** GPU memory held, in bytes (the staging buffers count as activations). */
  get gpuBytes(): { readonly weights: number; readonly activations: number } {
    if (!this.networkRef) return { weights: 0, activations: 0 };
    const g = this.networkRef.gpuBytes;
    return { weights: g.weights, activations: g.activations + this.stagingCount * this.stagingSize };
  }

  /** Releases the GPU buffers and the module's network handle. A second call does nothing. */
  destroy(): void {
    for (const s of this.staging) s.buf.destroy();
    this.staging.length = 0;
    this.stagingCount = 0;
    this.networkRef?.destroy();
    this.networkRef = null;
    this.netRef?.free();
    this.netRef = null;
  }

  /**
   * Decodes an HQ `.pico` file from playable sample `startSample` (chunk offsets count from the file's start).
   * A `layer` that does not fit is dropped (the base plays, `stats.layerError` says why).
   */
  decode(file: Uint8Array, opts: HqDecodeOptions = {}): Promise<HqDecodedAudio> {
    return this.decodeFile(file, opts);
  }

  private takeStaging(): Staging {
    const s = this.staging.pop();
    if (s) return s;
    this.stagingCount++;
    return {
      buf: this.device.createBuffer({ label: 'hq-staging', size: this.stagingSize, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
    };
  }

  private open(file: Uint8Array, opts: HqDecodeOptions, start: number): { stream: WasmHqSplitStream; layerError: string | null } {
    const { HqSplitStream } = this.cx2.module;
    const raw = opts.raw ?? false;
    try {
      return { stream: new HqSplitStream(this.net, file, opts.layer, this.cx2.wasmTables, start, raw), layerError: null };
    } catch (e) {
      if (opts.layer === undefined) throw new PicoError(message(e));
      const layerError = message(e);
      try {
        return { stream: new HqSplitStream(this.net, file, undefined, this.cx2.wasmTables, start, raw), layerError };
      } catch (e2) {
        throw new PicoError(message(e2));
      }
    }
  }

  private async decodeFile(file: Uint8Array, opts: HqDecodeOptions): Promise<HqDecodedAudio> {
    opts.signal?.throwIfAborted();
    const start = opts.startSample ?? 0;
    if (!Number.isSafeInteger(start) || start < 0) throw new PicoError(`startSample ${start} is not a sample index`);
    const header = parseHeader(file);
    if (header.model !== this.name) throw new PicoError(`file was encoded with ${header.model}, but this decoder holds ${this.name}`);
    const { stream, layerError } = this.open(file, opts, start);
    opts.onLayer?.(stream.layered, layerError);
    const pending: InFlight[] = [];
    /** Every window's error scope (each closed before any await; see ErrorScope). */
    const scopes: Promise<Error | null>[] = [];
    try {
      const C = stream.channels;
      const coded = stream.codedChannels;
      const length = stream.audioLength - start;
      const collect = opts.collect ?? true;
      const out = Array.from({ length: C }, () => new Float32Array(collect ? length : 0));
      let emitted = 0;
      let gpuWaitMs = 0;
      let windows = 0;
      const signal = opts.signal;

      const emit = (chunk: WasmChunk | undefined): void => {
        if (!chunk) return;
        try {
          const n = chunk.length;
          if (n === 0) return;
          if (chunk.offset !== start + emitted) throw new PicoError(`chunk at ${chunk.offset}, expected ${start + emitted}`);
          if (emitted + n > length) throw new PicoError(`decoded more than ${length} samples`);
          const planar = Array.from({ length: C }, (_, c) => chunk.channel(c));
          if (collect) planar.forEach((ch, c) => (out[c] as Float32Array).set(ch, emitted));
          emitted += n;
          const piece: DecodedChunk = { offset: chunk.offset, sampleRate: SAMPLE_RATE, channels: planar };
          opts.onChunk?.(piece);
        } finally {
          chunk.free();
        }
      };

      /** Reads the oldest window's output back and pushes it into the module. */
      const deliver = async (item: InFlight): Promise<void> => {
        let chunk: WasmChunk | undefined;
        try {
          const t0 = performance.now();
          const failed = await item.error;
          // The map settles first in every case, so the buffer goes back to the pool with no map pending.
          await item.promise;
          // A window whose GPU calls failed is not read: its output would be stale.
          if (failed) throw failed;
          // An abort while the window ran: nothing more reaches the caller.
          signal?.throwIfAborted();
          gpuWaitMs += performance.now() - t0;
          // The module copies the views in; they are not used after the unmap.
          const view = new Float32Array(item.staging.buf.getMappedRange(0, (item.headFloats + item.gainFloats) * 4));
          chunk = stream.push(view.subarray(0, item.headFloats), view.subarray(item.headFloats));
        } finally {
          if (item.staging.buf.mapState === 'mapped') item.staging.buf.unmap();
          this.staging.push(item.staging);
        }
        // Progress first, so a listener sees the chunk with the progress it completes.
        const total = stream.frameCount;
        const done = stream.framesDone;
        opts.onProgress?.(total > 0 ? Math.min(1, done / total) : 1);
        if (opts.onPages) {
          const unit = Math.max(1, stream.unitFrames);
          const count = Math.ceil(total / unit);
          opts.onPages(done >= total ? count : Math.floor(done / unit), count);
        }
        emit(chunk);
      };

      const unit = Math.max(1, stream.unitFrames);
      const pages = (n: number | undefined, fallback: number): number =>
        n === undefined ? fallback : Math.max(1, Math.min(MAX_WINDOW, Math.floor(n) * unit));
      const maxFrames = pages(opts.chunkPages, this.maxFrames);
      let want = Math.min(MAX_WINDOW, Math.max(stream.firstFrames, pages(opts.firstChunkPages, this.firstFrames)));
      for (;;) {
        signal?.throwIfAborted();
        if (pending.length >= 2) {
          await deliver(pending.shift() as InFlight);
          signal?.throwIfAborted();
        }
        const win = stream.next(want);
        if (win === undefined) break;
        // From here to the map request every GPU call is synchronous, inside this window's own error scope.
        const scope = ErrorScope.open(this.device);
        try {
          let frames: number;
          let tiers: number[];
          let postFilter: boolean[];
          try {
            frames = win.frames;
            if (win.channels !== coded) throw new PicoError(`a window of ${win.channels} channels in a file of ${coded}`);
            tiers = Array.from(win.codebooks());
            postFilter = Array.from(win.postFilter(), (f) => f !== 0);
            this.network.writeInput(win.input(), coded, frames);
          } finally {
            win.free();
          }
          const rec = this.network.recorder();
          this.network.record(rec, frames, tiers, postFilter);
          const headFloats = coded * frames * HEAD_WIDTH;
          const gainFloats = postFilter.filter(Boolean).length * frames * PF_BINS;
          const staging = this.takeStaging();
          let promise: Promise<void>;
          try {
            const encoder = this.device.createCommandEncoder();
            rec.encode(encoder);
            this.network.copyOut(encoder, staging.buf, frames, postFilter);
            // Submitted before the next window is encoded: the uniform arena and the input are shared.
            this.device.queue.submit([encoder.finish()]);
            promise = staging.buf.mapAsync(GPUMapMode.READ, 0, (headFloats + gainFloats) * 4);
          } catch (e) {
            // Not yet mapped or pending: the buffer goes straight back to the pool.
            this.staging.push(staging);
            throw e;
          }
          pending.push({ staging, headFloats, gainFloats, promise, error: scope.close() });
        } finally {
          scopes.push(scope.close());
        }
        windows++;
        // The first window may be larger (the module's minimum); later ones double up to the chunk size.
        want = Math.min(maxFrames, want * 2);
      }
      while (pending.length > 0) {
        signal?.throwIfAborted();
        await deliver(pending.shift() as InFlight);
      }
      // An abort from the last delivered chunk's callback stops the decode here too.
      signal?.throwIfAborted();
      for (;;) {
        signal?.throwIfAborted();
        const chunk = stream.finish();
        if (chunk === undefined) break;
        emit(chunk);
      }
      if (emitted !== length) throw new PicoError(`decoded ${emitted} samples, expected ${length}`);
      return {
        sampleRate: SAMPLE_RATE,
        startSample: start,
        length,
        channels: out,
        loop: stream.isLoop,
        stats: { layered: stream.layered, layerError, cx2Ms: stream.cx2Ms, postMs: stream.postMs, gpuWaitMs, windows },
      };
    } finally {
      // Nothing mapped or pending is left behind, also after an error or an abort.
      for (const p of pending) {
        await p.promise.catch(() => undefined);
        if (p.staging.buf.mapState !== 'unmapped') p.staging.buf.unmap();
        this.staging.push(p.staging);
      }
      pending.length = 0;
      stream.free();
      await throwScopeErrors(scopes);
    }
  }
}
