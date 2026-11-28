/**
 * HQ kernel harness run in headless Chrome by tools/test-hq-kernels.mjs: `HqNetwork` windows against
 * `picotone dev hq-head` dumps (tools/make-hq-kernel-refs.mjs), and an accuracy probe of the WGSL builtins.
 */

import { requestDevice } from '../gpu.js';
import { HqNetwork } from '../hq/network.js';
import { EXP_WGSL, PF_FEAT_PORTED } from '../hq/shaders.js';
import { FOLDED_INPUT, HEAD_WIDTH, type HqWeights, PF_BINS, PF_INPUT_PADDED, PF_MAX_Q, loadHqWeights } from '../hq/weights.js';

/** One coded channel of a window: its codes `[frames][codebooks]` (u16) and the dump of `dev hq-head`. */
export interface KernelItem {
  readonly codes: string;
  readonly codebooks: number;
  readonly ref: string;
  /** Whether the dump holds gains (its JSON line's `gains`). */
  readonly gains: boolean;
}

export interface KernelCase {
  readonly name: string;
  readonly weights: string;
  readonly frames: number;
  /** One per coded channel, run as one batch. */
  readonly items: readonly KernelItem[];
  /** Compare with this page's previous output of the same case (buffer reuse). */
  readonly again?: boolean;
  /** Time this many warm runs (the median is reported). */
  readonly timeRuns?: number;
}

export interface ChannelResult {
  readonly headDb: number;
  readonly headMaxAbs: number;
  readonly gainsDb: number | null;
  readonly gainsMaxAbs: number | null;
  /** Whether the GPU ran the post-filter, and whether the dump has gains. */
  readonly gainsOut: boolean;
  readonly gainsRef: boolean;
}

export interface KernelResult {
  readonly name: string;
  readonly frames: number;
  readonly channels: readonly ChannelResult[];
  /** For `again`: the largest difference to the previous output (0 when bit-identical). */
  readonly vsPreviousMaxAbs?: number;
  readonly medianMs?: number;
  readonly timesMs?: readonly number[];
  readonly gpuMB: number;
  readonly error?: string;
}

let device: GPUDevice | undefined;
async function gpu(): Promise<GPUDevice> {
  device ??= await requestDevice();
  return device;
}

async function fetchBytes(url: string): Promise<Uint8Array> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  return new Uint8Array(await res.arrayBuffer());
}

const loaded = new Map<string, { weights: HqWeights; net: HqNetwork }>();
async function network(url: string): Promise<{ weights: HqWeights; net: HqNetwork }> {
  let n = loaded.get(url);
  if (!n) {
    const weights = loadHqWeights(await fetchBytes(url));
    const pf = weights.postFilter;
    if (pf) {
      // The 14 pad rows of the post-filter embed are zero.
      for (let i = HEAD_WIDTH * pf.dim; i < PF_INPUT_PADDED * pf.dim; i++) {
        if (pf.embed[i] !== 0) throw new Error('the post-filter embed has a non-zero pad row');
      }
    }
    n = { weights, net: HqNetwork.create(await gpu(), weights) };
    loaded.set(url, n);
  }
  return n;
}

/** The folded input of `codes` (`[frames][n]`) into `out` (`[frames][144]`, zeroed): per codebook its entry and a 1. */
function foldInput(codebooks: Float32Array, codes: Uint16Array, n: number, out: Float32Array): void {
  const frames = codes.length / n;
  for (let f = 0; f < frames; f++) {
    for (let i = 0; i < n; i++) {
      const entry = (i * 1024 + (codes[f * n + i] as number)) * 8;
      const dst = f * FOLDED_INPUT + i * 9;
      out.set(codebooks.subarray(entry, entry + 8), dst);
      out[dst + 8] = 1;
    }
  }
}

function snr(ref: Float32Array, got: Float32Array): { db: number; maxAbs: number } {
  if (ref.length !== got.length) throw new Error(`length ${got.length} vs reference ${ref.length}`);
  let sig = 0;
  let err = 0;
  let maxAbs = 0;
  for (let i = 0; i < ref.length; i++) {
    const r = ref[i] as number;
    const d = (got[i] as number) - r;
    sig += r * r;
    err += d * d;
    maxAbs = Math.max(maxAbs, Math.abs(d));
  }
  return { db: 10 * Math.log10(sig / Math.max(err, 1e-30)), maxAbs };
}

/** Runs one window through the network and reads its outputs back; returns them and the wall time. */
async function runWindow(
  dev: GPUDevice, net: HqNetwork, input: Float32Array, frames: number, tiers: readonly number[], pf: readonly boolean[], staging: GPUBuffer,
): Promise<{ out: Float32Array; ms: number }> {
  const t0 = performance.now();
  net.writeInput(input, tiers.length, frames);
  const rec = net.recorder();
  net.record(rec, frames, tiers, pf);
  const encoder = dev.createCommandEncoder();
  rec.encode(encoder);
  net.copyOut(encoder, staging, frames, pf);
  dev.queue.submit([encoder.finish()]);
  const bytes = net.stagingBytes(frames, pf);
  await staging.mapAsync(GPUMapMode.READ, 0, bytes);
  const out = new Float32Array(staging.getMappedRange(0, bytes).slice(0));
  staging.unmap();
  return { out, ms: performance.now() - t0 };
}

const previous = new Map<string, Float32Array>();

async function runCase(c: KernelCase): Promise<KernelResult> {
  const dev = await gpu();
  const { weights, net } = await network(c.weights);
  const C = c.items.length;
  const frames = c.frames;
  const tiers = c.items.map((it) => it.codebooks);
  const pf = tiers.map((q) => net.hasPostFilter && q <= PF_MAX_Q);
  const input = new Float32Array(C * frames * FOLDED_INPUT);
  const refs: Float32Array[] = [];
  for (let ch = 0; ch < C; ch++) {
    const it = c.items[ch] as KernelItem;
    const raw = await fetchBytes(it.codes);
    const codes = new Uint16Array(raw.buffer, raw.byteOffset, raw.byteLength / 2);
    if (codes.length !== frames * it.codebooks) throw new Error(`${it.codes}: ${codes.length} codes, expected ${frames} x ${it.codebooks}`);
    foldInput(weights.codebooks.data, codes, it.codebooks, input.subarray(ch * frames * FOLDED_INPUT, (ch + 1) * frames * FOLDED_INPUT));
    const r = await fetchBytes(it.ref);
    refs.push(new Float32Array(r.buffer, r.byteOffset, r.byteLength / 4));
  }
  const bytes = net.stagingBytes(frames, pf);
  const staging = dev.createBuffer({ size: Math.max(16, bytes), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  dev.pushErrorScope('validation');
  dev.pushErrorScope('out-of-memory');
  let out: Float32Array = new Float32Array(0);
  const times: number[] = [];
  let failure: string | undefined;
  try {
    out = (await runWindow(dev, net, input, frames, tiers, pf, staging)).out;
    for (let i = 0; i < (c.timeRuns ?? 0); i++) times.push((await runWindow(dev, net, input, frames, tiers, pf, staging)).ms);
  } catch (e) {
    failure = String(e);
  } finally {
    const oom = await dev.popErrorScope();
    const invalid = await dev.popErrorScope();
    if (oom) failure = `GPU out of memory: ${oom.message}`;
    if (invalid) failure = `WebGPU validation error: ${invalid.message}`;
    staging.destroy();
  }
  const g = net.gpuBytes;
  const gpuMB = (g.weights + g.activations) / 1e6;
  if (failure !== undefined) return { name: c.name, frames, channels: [], gpuMB, error: failure };

  const headLen = frames * HEAD_WIDTH;
  const gainLen = frames * PF_BINS;
  let gainAt = C * headLen;
  const channels = c.items.map((it, ch): ChannelResult => {
    const ref = refs[ch] as Float32Array;
    const expected = headLen + (it.gains ? gainLen : 0);
    if (ref.length !== expected) throw new Error(`${it.ref}: ${ref.length} values, expected ${expected}`);
    const head = snr(ref.subarray(0, headLen), out.subarray(ch * headLen, (ch + 1) * headLen));
    let gains: { db: number; maxAbs: number } | null = null;
    if (pf[ch]) {
      const got = out.subarray(gainAt, gainAt + gainLen);
      gainAt += gainLen;
      if (it.gains) gains = snr(ref.subarray(headLen), got);
    }
    return {
      headDb: head.db,
      headMaxAbs: head.maxAbs,
      gainsDb: gains?.db ?? null,
      gainsMaxAbs: gains?.maxAbs ?? null,
      gainsOut: pf[ch] as boolean,
      gainsRef: it.gains,
    };
  });
  let vsPreviousMaxAbs: number | undefined;
  if (c.again) {
    const prev = previous.get(c.name);
    if (!prev || prev.length !== out.length) throw new Error(`${c.name}: no previous output of the same size`);
    vsPreviousMaxAbs = 0;
    for (let i = 0; i < out.length; i++) vsPreviousMaxAbs = Math.max(vsPreviousMaxAbs, Math.abs((out[i] as number) - (prev[i] as number)));
  }
  previous.set(c.name, out);
  const sorted = [...times].sort((a, b) => a - b);
  return {
    name: c.name,
    frames,
    channels,
    gpuMB,
    ...(vsPreviousMaxAbs === undefined ? {} : { vsPreviousMaxAbs }),
    ...(times.length ? { medianMs: sorted[Math.floor(sorted.length / 2)] as number, timesMs: times } : {}),
  };
}

// ---------------------------------------------------------------- builtin probe ----

const PF_POWER = Math.fround(Math.fround(0.3) - 1);
const PROBE_WGSL =
  EXP_WGSL +
  /* wgsl */ `
struct P { n: u32, mode: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
const PF_POWER: f32 = ${PF_POWER};

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= p.n) { return; }
  let x = a[i];
  var v = 0.0;
  switch (p.mode) {
    case 0u: { v = exp(x); }
    case 1u: { v = exp_parts(x); }
    case 2u: { v = pow(x, PF_POWER); }
    case 3u: { v = exp_parts(PF_POWER * log(x)); }
    default: { v = sqrt(x); }
  }
  y[i] = v;
}
`;

export interface ProbeResult {
  /** Largest relative error against JS doubles, per function and variant. */
  readonly expBuiltin: number;
  readonly expPorted: number;
  readonly powBuiltin: number;
  readonly powPorted: number;
  readonly sqrtBuiltin: number;
  readonly n: number;
  /** `PF_FEAT_PORTED`: whether the post-filter features use the ported functions. */
  readonly portedInUse: boolean;
}

/** `exp` on [-87, 4.7], `pow(x, -0.7)` on [1e-5, 100], `sqrt` on [1e-12, 1e4] (log-uniform), 100000 values each. */
async function probe(): Promise<ProbeResult> {
  const dev = await gpu();
  const n = 100000;
  let s = 12345;
  const next = (): number => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
  const ranges: ((u: number) => number)[] = [
    (u) => -87 + u * 91.7,
    (u) => -87 + u * 91.7,
    (u) => 10 ** (-5 + 7 * u),
    (u) => 10 ** (-5 + 7 * u),
    (u) => 10 ** (-12 + 16 * u),
  ];
  const refs: ((x: number) => number)[] = [Math.exp, Math.exp, (x) => x ** PF_POWER, (x) => x ** PF_POWER, Math.sqrt];
  const module = dev.createShaderModule({ code: PROBE_WGSL });
  const pipeline = dev.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } });
  const worst: number[] = [];
  for (let mode = 0; mode < 5; mode++) {
    const xs = new Float32Array(n);
    for (let i = 0; i < n; i++) xs[i] = (ranges[mode] as (u: number) => number)(next());
    const a = dev.createBuffer({ size: n * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const y = dev.createBuffer({ size: n * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const read = dev.createBuffer({ size: n * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const u = dev.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    dev.queue.writeBuffer(a, 0, xs);
    dev.queue.writeBuffer(u, 0, new Uint32Array([n, mode, 0, 0]));
    const group = dev.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: a } }, { binding: 2, resource: { buffer: y } }],
    });
    const enc = dev.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(n / 256));
    pass.end();
    enc.copyBufferToBuffer(y, 0, read, 0, n * 4);
    dev.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const got = new Float32Array(read.getMappedRange().slice(0));
    read.unmap();
    let w = 0;
    const ref = refs[mode] as (x: number) => number;
    for (let i = 0; i < n; i++) {
      const r = ref(xs[i] as number);
      w = Math.max(w, Math.abs((got[i] as number) - r) / Math.abs(r));
    }
    worst.push(w);
    for (const b of [a, y, read, u]) b.destroy();
  }
  return {
    expBuiltin: worst[0] as number,
    expPorted: worst[1] as number,
    powBuiltin: worst[2] as number,
    powPorted: worst[3] as number,
    sqrtBuiltin: worst[4] as number,
    n,
    portedInUse: PF_FEAT_PORTED,
  };
}

declare global {
  interface Window {
    runHqKernelCase?: (c: KernelCase) => Promise<KernelResult>;
    runHqProbe?: () => Promise<ProbeResult>;
  }
}
window.runHqKernelCase = runCase;
window.runHqProbe = probe;
