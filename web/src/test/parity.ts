/** Parity harness run in headless Chrome by tools/test-parity.mjs: one `window.runCase` call per case. */

import {
  type DecodeOptions,
  type GpuDecoder,
  HqHelpers,
  HqWebGpu,
  type HqWorkerCounts,
  type WeightDtype,
  checkWebGpu,
  decodeWav,
  loadDecoder,
  parseHeader,
} from '../index.js';

// The server (tools/serve.mjs) mounts wasm/www/models/ at /models/ and wasm/www/picotone/ at /picotone/.
const MODELS_URL = '/models/';
const WASM_URL = '/picotone/pkg-st/';

/** A case descriptor from tools/make-refs.mjs (its header documents the fields). */
export interface ParityCase {
  readonly name: string;
  readonly pico: string;
  /** The native final reference: a float WAV, or planar float32 (`.ref.f32` with a `.json` sidecar) for a window. */
  readonly ref: string;
  /** The `.picol` layer next to the `.pico`, if the case has one. */
  readonly layer?: string;
  /** The native reference without limiter and declicker (`--no-limit --no-declick`). */
  readonly raw?: string;
  /** Seek positions in samples. */
  readonly starts?: readonly number[];
  /** Decode `seconds` from `start` (samples), then abort; the reference holds only that excerpt. */
  readonly window?: { readonly start: number; readonly seconds: number; readonly sensitive?: boolean };
  /** Every reference by kind (`final`, `raw`, `final-nolayer`, ...). */
  readonly refs?: Readonly<Record<string, string>>;
}

/** What a page decode accepts: the engine's options, with an optional `layer` and the HQ `raw` switch. */
interface PageDecodeOptions extends Omit<DecodeOptions, 'layer'> {
  readonly layer?: Uint8Array | undefined;
  readonly raw?: boolean;
}

/** Until the engines can seek and decode HQ files, such cases are skipped (and say so). */
const SEEK_SUPPORTED = true;
const HQ_SUPPORTED = true;

export interface ParityResult {
  readonly name: string;
  readonly model: string;
  readonly dtype: WeightDtype;
  readonly codebooks: number;
  readonly seconds: number;
  readonly snrDb: number;
  readonly maxAbsErr: number;
  readonly coldMs: number;
  readonly warmMs: number;
  readonly realtime: number;
  readonly firstAudioColdMs: number;
  readonly firstAudioWarmMs: number;
  /** Whether every chunk arrived before playback (started at first audio) would need it. */
  readonly streamAhead: boolean;
  readonly minLeadMs: number;
  /** Gated checks beyond the whole decode: raw reference, seeks and windows. */
  readonly extra: readonly ExtraResult[];
}

export interface ExtraResult {
  readonly kind: 'raw' | 'seek' | 'window' | 'layer' | 'abort';
  readonly label: string;
  readonly snrDb: number;
  /** For a seek: SNR against this page's own whole decode, and the largest difference to it. */
  readonly vsWholeDb?: number;
  readonly vsWholeMaxAbs?: number;
  readonly firstChunkMs?: number;
  /** For a seek: the largest difference to the native reference, and the samples returned. */
  readonly maxAbs?: number;
  readonly samples?: number;
  /** For an HQ raw seek: the raw whole decode's largest difference to its reference (the short-seek gate). */
  readonly wholeMaxAbs?: number;
  /** A check that did not run, and why (the runner counts these; it is not gated). */
  readonly skipped?: string;
  /** For a window: a sensitive spot (see the case file), gated on identity with a decode from sample 0. */
  readonly sensitive?: boolean;
}

export interface CaseReport {
  readonly skipped?: string;
  readonly loads: { readonly model: string; readonly dtype: WeightDtype; readonly ms: number; readonly gpuMB: number }[];
  readonly results: ParityResult[];
}

export interface AdapterReport {
  readonly description: string;
  readonly vendor: string;
  readonly architecture: string;
  readonly isFallbackAdapter: boolean | null;
  readonly features: readonly string[];
}

async function fetchBytes(url: string): Promise<Uint8Array> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  return new Uint8Array(await res.arrayBuffer());
}

interface Timed {
  readonly ms: number;
  readonly firstMs: number;
  readonly channels: readonly Float32Array[];
  readonly ahead: boolean;
  readonly minLeadMs: number;
}

/** The one decode call of the harness: every case, whole or seeked, goes through it. */
async function decode(model: GpuDecoder, bytes: Uint8Array, opts: PageDecodeOptions = {}): ReturnType<GpuDecoder['decode']> {
  const { layer, ...rest } = opts;
  return model.decode(bytes, layer === undefined ? rest : { ...rest, layer });
}

async function timedDecode(model: GpuDecoder, bytes: Uint8Array, opts: PageDecodeOptions = {}): Promise<Timed> {
  const t0 = performance.now();
  let firstMs = -1;
  let minLead = Infinity;
  const result = await decode(model, bytes, {
    ...opts,
    onChunk: (c) => {
      const now = performance.now() - t0;
      if (firstMs < 0) {
        firstMs = now;
        return;
      }
      // Playback starts at first audio; this chunk is needed at firstMs + offset / rate.
      const due = firstMs + ((c.offset - (opts.startSample ?? 0)) / c.sampleRate) * 1000;
      minLead = Math.min(minLead, due - now);
    },
  });
  return { ms: performance.now() - t0, firstMs, channels: result.channels, ahead: minLead >= 0, minLeadMs: minLead };
}

interface Snr {
  readonly snrDb: number;
  readonly maxAbs: number;
}

/**
 * SNR of `got` against `ref` (planar), `ref` starting at sample `at` of the reference, over `length` samples.
 * `clamp`: the CLI's WAV writer hard-limits the final reference to +-0.99 (as Meta's does); the decoder returns
 * raw samples. The raw reference (`--no-limit`) is compared as it is.
 */
function snr(ref: readonly Float32Array[], got: readonly Float32Array[], at: number, length: number, clamp: boolean, what: string): Snr {
  let sig = 0;
  let err = 0;
  let maxAbs = 0;
  ref.forEach((r, ch) => {
    const o = got[ch];
    if (!o || o.length !== length || r.length < at + length) throw new Error(`${what}: output length ${o?.length} vs reference ${r.length} (from ${at}, want ${length})`);
    for (let i = 0; i < length; i++) {
      const rv = r[at + i] ?? 0;
      const ov = o[i] ?? 0;
      const d = (clamp ? Math.max(-0.99, Math.min(0.99, ov)) : ov) - rv;
      sig += rv * rv;
      err += d * d;
      maxAbs = Math.max(maxAbs, Math.abs(d));
    }
  });
  return { snrDb: 10 * Math.log10(sig / Math.max(err, 1e-30)), maxAbs };
}

/** The same, between two decodes of this page (no clamp: both are raw decoder output). */
function diff(a: readonly Float32Array[], b: readonly Float32Array[], aAt: number): Snr {
  let sig = 0;
  let err = 0;
  let maxAbs = 0;
  b.forEach((y, ch) => {
    const x = a[ch];
    for (let i = 0; i < y.length; i++) {
      const xv = x?.[aAt + i] ?? 0;
      const d = (y[i] ?? 0) - xv;
      sig += xv * xv;
      err += d * d;
      maxAbs = Math.max(maxAbs, Math.abs(d));
    }
  });
  return { snrDb: 10 * Math.log10(sig / Math.max(err, 1e-30)), maxAbs };
}

/** A window excerpt: planar float32, `length` samples per channel (the sidecar says how many channels). */
async function loadF32(url: string): Promise<Float32Array[]> {
  const meta = JSON.parse(new TextDecoder().decode(await fetchBytes(`${url}.json`))) as { length: number; channels: number };
  const bytes = await fetchBytes(url);
  const all = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
  return Array.from({ length: meta.channels }, (_, c) => all.slice(c * meta.length, (c + 1) * meta.length));
}

/**
 * Decodes from `decodeFrom` (default `startSample`), keeps the samples from `startSample` on until `seconds`
 * are in, then aborts.
 */
async function decodeWindow(
  model: GpuDecoder, bytes: Uint8Array, startSample: number, seconds: number, layer?: Uint8Array, decodeFrom = startSample,
): Promise<{ channels: Float32Array[]; firstChunkMs: number }> {
  const abort = new AbortController();
  const want = Math.round(seconds * model.sampleRate);
  const parts: (readonly Float32Array[])[] = [];
  let have = 0;
  let firstChunkMs = -1;
  const t0 = performance.now();
  try {
    await decode(model, bytes, {
      startSample: decodeFrom,
      layer,
      collect: false,
      signal: abort.signal,
      onChunk: (c) => {
        if (firstChunkMs < 0) firstChunkMs = performance.now() - t0;
        if (have >= want) return;
        const skip = Math.max(0, startSample - c.offset);
        const part = skip > 0 ? c.channels.map((ch) => ch.subarray(Math.min(skip, ch.length))) : c.channels;
        if ((part[0]?.length ?? 0) === 0) return;
        parts.push(part);
        have += part[0]?.length ?? 0;
        if (have >= want) abort.abort();
      },
    });
  } catch (e) {
    if (!abort.signal.aborted) throw e;
  }
  const n = Math.min(have, want);
  const channels = (parts[0] ?? []).map((_, c) => {
    const out = new Float32Array(n);
    let at = 0;
    for (const p of parts) {
      const ch = p[c] as Float32Array;
      const take = Math.min(ch.length, n - at);
      out.set(ch.subarray(0, take), at);
      at += take;
    }
    return out;
  });
  return { channels, firstChunkMs };
}

const models = new Map<string, GpuDecoder>();
const loads: CaseReport['loads'] = [];

async function adapterInfo(): Promise<AdapterReport> {
  const gpu = await checkWebGpu();
  if (!gpu.available) throw new Error(`WebGPU unavailable: ${gpu.reason}`);
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('WebGPU: no adapter');
  const info = adapter.info as GPUAdapterInfo & { isFallbackAdapter?: boolean };
  return {
    description: `${info.vendor} ${info.architecture} ${info.description}`.trim(),
    vendor: info.vendor,
    architecture: info.architecture,
    isFallbackAdapter: typeof info.isFallbackAdapter === 'boolean' ? info.isFallbackAdapter : null,
    features: [...adapter.features],
  };
}

/** The previous multi-chunk HQ case's file, for the abort test's alternating decodes. */
let abortPartner: { readonly url: string; readonly bytes: Uint8Array } | undefined;
/** Partners to fetch when no earlier HQ case ran (`--only` with one case). */
const PARTNER_FALLBACK = ['/test-data/hq_stereo_q9_30s.pico', '/test-data/hq_lr_q5_4s.pico'];

/**
 * HQ checks beyond the whole decode and its seeks: raw seeks, the layer (without it, and a wrong one), and
 * ten decodes aborted after their first chunk, alternating files, each followed at once by the next, then a
 * decode aborted while it waits for the engine, then a whole decode that must equal `warm`.
 */
async function hqChecks(
  model: GpuDecoder, c: ParityCase, bytes: Uint8Array, layer: Uint8Array | undefined, ref: readonly Float32Array[], warm: readonly Float32Array[],
): Promise<ExtraResult[]> {
  type Stats = { readonly layered: boolean; readonly layerError: string | null };
  const stats = (a: unknown): Stats => (a as { stats: Stats }).stats;
  const extra: ExtraResult[] = [];
  const n = ref[0]?.length ?? 0;
  if (c.raw) {
    const rawRef = decodeWav(await fetchBytes(c.raw)).channels;
    const rawWhole = (await decode(model, bytes, { layer, raw: true })).channels;
    const wholeMaxAbs = snr(rawRef, rawWhole, 0, n, false, `${c.name} raw`).maxAbs;
    for (const start of c.starts ?? []) {
      const got = (await decode(model, bytes, { layer, raw: true, startSample: start })).channels;
      const r = snr(rawRef, got, start, n - start, false, `${c.name} raw seek ${start}`);
      const w = diff(rawWhole, got, start);
      extra.push({
        kind: 'raw', label: `raw@${start}`, snrDb: r.snrDb, vsWholeDb: w.snrDb, vsWholeMaxAbs: w.maxAbs, maxAbs: r.maxAbs, samples: n - start, wholeMaxAbs,
      });
    }
  }
  if (layer) {
    const withLayer = await decode(model, bytes, { layer });
    if (!stats(withLayer).layered) throw new Error(`${c.name}: the layer was not used (${stats(withLayer).layerError})`);
    const baseUrl = c.refs?.['final-nolayer'];
    if (!baseUrl) throw new Error(`${c.name}: no final-nolayer reference`);
    const base = decodeWav(await fetchBytes(baseUrl)).channels;
    const none = await decode(model, bytes, {});
    if (stats(none).layered) throw new Error(`${c.name}: layered without a layer`);
    extra.push({ kind: 'layer', label: 'no layer', snrDb: snr(base, none.channels, 0, n, true, `${c.name} no layer`).snrDb });
    // A wrong layer: the base file itself (an Ogg stream, but no layer). The base plays and says why.
    const wrong = await decode(model, bytes, { layer: bytes });
    if (stats(wrong).layered || !stats(wrong).layerError) throw new Error(`${c.name}: a wrong layer was not refused`);
    extra.push({ kind: 'layer', label: `wrong layer (${stats(wrong).layerError})`, snrDb: snr(base, wrong.channels, 0, n, true, `${c.name} wrong layer`).snrDb });
  }
  // Aborts: each decode is cancelled at its first chunk and the next starts at once, without waiting. Both
  // files must decode in more than one chunk (so every aborted decode must reject) and must differ.
  /** Chunks of a file that takes more than one GPU window, else 0 (such a file is no abort test). */
  const chunksOf = async (file: Uint8Array, l: Uint8Array | undefined): Promise<number> => {
    let k = 0;
    const out = await decode(model, file, { layer: l, collect: false, onChunk: () => void k++ });
    const windows = (out as unknown as { stats?: { windows?: number } }).stats?.windows ?? 0;
    return windows >= 2 ? k : 0;
  };
  const skip = (why: string): ExtraResult[] => {
    console.log(`${c.name}: abort check skipped: ${why}`);
    extra.push({ kind: 'abort', label: 'abort check', snrDb: 0, skipped: why });
    return extra;
  };
  const previous = abortPartner;
  if ((await chunksOf(bytes, layer)) < 2) return skip('the file decodes in one GPU window or one chunk');
  abortPartner = { url: c.pico, bytes };
  let partner = previous && previous.url !== c.pico ? previous : undefined;
  for (const url of PARTNER_FALLBACK) {
    if (partner) break;
    if (url === c.pico) continue;
    try {
      const b = await fetchBytes(url);
      if ((await chunksOf(b, undefined)) >= 2) partner = { url, bytes: b };
    } catch {
      /* not made in this test folder */
    }
  }
  if (!partner) return skip('no second multi-chunk HQ file to alternate with');
  const other = partner.bytes;
  const aborted: Promise<unknown>[] = [];
  for (let i = 0; i < 10; i++) {
    const ac = new AbortController();
    const mine = i % 2 === 0;
    let first!: () => void;
    const firstChunk = new Promise<void>((ok) => (first = ok));
    const p = decode(model, mine ? bytes : other, {
      layer: mine ? layer : undefined, collect: false, signal: ac.signal, onChunk: () => { ac.abort(); first(); },
    });
    aborted.push(p);
    // Wait until the decode has started (its first chunk), or has failed.
    await Promise.race([firstChunk, p.catch(() => undefined)]);
  }
  const queued = new AbortController();
  let ran = false;
  const waiting = decode(model, bytes, { signal: queued.signal, onChunk: () => { ran = true; } });
  queued.abort();
  const final = decode(model, bytes, { layer });
  const settled = await Promise.allSettled([...aborted, waiting]);
  // Decodes run alongside each other: one aborted at once must still emit nothing.
  if (ran) throw new Error(`${c.name}: a decode aborted right after the call emitted a chunk`);
  const notAborted = settled.filter((s) => !(s.status === 'rejected' && s.reason instanceof DOMException && s.reason.name === 'AbortError'));
  if (notAborted.length > 0) {
    const s = notAborted[0];
    throw new Error(`${c.name}: ${notAborted.length} of 11 aborted decodes did not reject with AbortError (${s?.status === 'rejected' ? String(s.reason) : 'it finished'})`);
  }
  const got = (await final).channels;
  const r = snr(ref, got, 0, n, true, `${c.name} after aborts`);
  const w = diff(warm, got, 0);
  extra.push({ kind: 'abort', label: `10 aborts, alternating with ${partner.url}`, snrDb: r.snrDb, vsWholeDb: w.snrDb, vsWholeMaxAbs: w.maxAbs });
  return extra;
}

/** The HQ helper workers the HQ engine of this page uses (set by {@link useHqWorkers}). */
let helpers: HqHelpers | null = null;

/** Starts the HQ helper workers (unset counts default, as in the GPU worker) for the HQ decodes from now on. */
async function useHqWorkers(counts: HqWorkerCounts | null): Promise<{ cx2: number; render: number; summary: string }> {
  helpers?.destroy();
  helpers = new HqHelpers(counts ?? undefined, new URL('/picotone/', location.href).href);
  helpers.launch();
  helpers.useTables(new URL(MODELS_URL, location.href).href, null);
  // The parity runs measure with the helpers up, so this waits (the GPU worker does not).
  await helpers.settled();
  for (const model of models.values()) if (model instanceof HqWebGpu) model.helpers = helpers;
  return { ...helpers.counts, summary: helpers.summary };
}

/** Runs one case for each of `dtypes`; the runner calls it once per case and dtype. */
async function runCase(c: ParityCase, dtypes: readonly WeightDtype[]): Promise<CaseReport> {
  const report: CaseReport = { loads: [], results: [] };
  const bytes = await fetchBytes(c.pico);
  const header = parseHeader(bytes);
  if (header.model === 'dac44' && !HQ_SUPPORTED) return { ...report, skipped: 'HQ engine not built yet (T7)' };
  // The HQ decoder has f32 weights only.
  if (header.model === 'dac44' && !dtypes.includes('f32')) return { ...report, skipped: 'HQ is f32 only' };
  if (header.model === 'dac44') dtypes = ['f32'];
  if ((c.starts?.length || c.window) && !SEEK_SUPPORTED) return { ...report, skipped: 'seeks not built yet (T7/T8)' };
  const layer = c.layer ? await fetchBytes(c.layer) : undefined;
  for (const dtype of dtypes) {
    const key = `${header.model}/${dtype}`;
    let model = models.get(key);
    if (!model) {
      const t0 = performance.now();
      model = await loadDecoder({ model: header.model, modelsUrl: MODELS_URL, wasmUrl: WASM_URL, dtype });
      if (model instanceof HqWebGpu) model.helpers = helpers;
      const g = model.gpuBytes;
      const load = { model: header.model, dtype, ms: performance.now() - t0, gpuMB: (g.weights + g.activations) / 1e6 };
      report.loads.push(load);
      loads.push(load);
      models.set(key, model);
    }
    const seconds = header.audioLength / model.sampleRate;
    const extra: ExtraResult[] = [];
    if (c.window) {
      const ref = await loadF32(c.ref);
      const got = await decodeWindow(model, bytes, c.window.start, c.window.seconds, layer);
      const n = ref[0]?.length ?? 0;
      const r = snr(ref, got.channels, 0, n, true, `${c.name} window`);
      // A sensitive window (a spot where native, wasm and GPU disagree) is also decoded from sample 0: the
      // runner gates it on identity with that decode and on its own SNR floor. Only f32 is gated, so f16 skips it.
      const w = c.window.sensitive && dtype === 'f32'
        ? diff((await decodeWindow(model, bytes, c.window.start, c.window.seconds, layer, 0)).channels, got.channels, 0)
        : undefined;
      report.results.push({
        name: c.name, model: header.model, dtype, codebooks: header.numCodebooks, seconds: n / model.sampleRate, snrDb: r.snrDb, maxAbsErr: r.maxAbs,
        coldMs: 0, warmMs: 0, realtime: 0, firstAudioColdMs: got.firstChunkMs, firstAudioWarmMs: got.firstChunkMs, streamAhead: true, minLeadMs: 0,
        extra: [{
          kind: 'window', label: `${c.window.start}+${c.window.seconds}s`, snrDb: r.snrDb, firstChunkMs: got.firstChunkMs,
          ...(w ? { sensitive: true, vsWholeDb: w.snrDb, vsWholeMaxAbs: w.maxAbs } : {}),
        }],
      });
      continue;
    }
    const ref = decodeWav(await fetchBytes(c.ref));
    const cold = await timedDecode(model, bytes, { layer });
    const warm = await timedDecode(model, bytes, { layer });
    const whole = snr(ref.channels, warm.channels, 0, ref.channels[0]?.length ?? 0, true, c.name);
    if (c.raw) {
      const raw = decodeWav(await fetchBytes(c.raw));
      const r = snr(raw.channels, (await decode(model, bytes, { layer, raw: true })).channels, 0, raw.channels[0]?.length ?? 0, false, `${c.name} raw`);
      extra.push({ kind: 'raw', label: 'raw', snrDb: r.snrDb });
    }
    for (const start of c.starts ?? []) {
      const t = await timedDecode(model, bytes, { startSample: start, layer });
      const n = ref.channels[0]?.length ?? 0;
      const r = snr(ref.channels, t.channels, start, n - start, true, `${c.name} seek ${start}`);
      const w = diff(warm.channels, t.channels, start);
      extra.push({
        kind: 'seek', label: String(start), snrDb: r.snrDb, vsWholeDb: w.snrDb, vsWholeMaxAbs: w.maxAbs, firstChunkMs: t.firstMs,
        maxAbs: r.maxAbs, samples: n - start,
      });
    }
    if (header.model === 'dac44') extra.push(...(await hqChecks(model, c, bytes, layer, ref.channels, warm.channels)));
    report.results.push({
      name: c.name,
      model: header.model,
      dtype,
      codebooks: header.numCodebooks,
      seconds,
      snrDb: whole.snrDb,
      maxAbsErr: whole.maxAbs,
      coldMs: cold.ms,
      warmMs: warm.ms,
      realtime: (seconds * 1000) / warm.ms,
      firstAudioColdMs: cold.firstMs,
      firstAudioWarmMs: warm.firstMs,
      streamAhead: warm.ahead,
      minLeadMs: warm.minLeadMs,
      extra,
    });
  }
  return report;
}

/** Per-kernel GPU time (ms) for one file, largest first. */
async function profile(pico: string): Promise<[string, number][]> {
  const bytes = await fetchBytes(pico);
  const model = await loadDecoder({ model: parseHeader(bytes).model, modelsUrl: MODELS_URL, wasmUrl: WASM_URL });
  await model.decode(bytes);
  const out = await model.decode(bytes, { profile: true });
  model.destroy();
  return Object.entries(out.profileMs ?? {}).sort((a, b) => b[1] - a[1]);
}

declare global {
  interface Window {
    adapterInfo?: () => Promise<AdapterReport>;
    runCase?: (c: ParityCase, dtypes: readonly WeightDtype[]) => Promise<CaseReport>;
    runProfile?: (pico: string) => Promise<[string, number][]>;
    useHqWorkers?: (counts: HqWorkerCounts | null) => Promise<{ cx2: number; render: number; summary: string }>;
  }
}
window.useHqWorkers = useHqWorkers;
window.adapterInfo = adapterInfo;
window.runCase = runCase;
window.runProfile = profile;
