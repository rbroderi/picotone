/**
 * The HQ (Vocos) network on the GPU, up to the head's raw output and the post-filter's raw gains: everything
 * after that (`polar`, `exp(tanh(o))`, the inverse FFT, overlap-add, stereo, declicker, limiter) runs in Rust
 * (`HqSplitStream`). One window per `record`, decoded as a whole file (zero padding at both window edges);
 * the graph keeps no state between windows.
 *
 * Buffers hold up to two coded channels (items) of `rowsCap` frames each. `input` is written contiguously,
 * `[channel][frame][144]` (item stride = the window's frames); every other activation has item stride
 * `rowsCap`.
 */

import { type Kernel, makeKernel } from '../gpu.js';
import { MAX_SLOTS, Recorder, gridGroups } from '../recorder.js';
import { CONV_WGSL, UNIFORM_SLOT } from '../shaders.js';
import { DWLN_WGSL, GELU_WGSL, LN_WGSL, PF_FEAT_WGSL } from './shaders.js';
import {
  FOLDED_INPUT,
  type FoldedLinear,
  HEAD_WIDTH,
  type HqBlock,
  type HqWeights,
  KERNEL,
  PF_BINS,
  PF_INPUT_PADDED,
  PF_MAX_Q,
} from './weights.js';

/** Coded channels per window. */
export const MAX_CHANNELS = 2;
/** The highest tier (codebooks per frame). */
const MAX_TIER = 16;

interface GpuLinear {
  readonly inputs: number;
  readonly outputs: number;
  readonly w: GPUBuffer;
  readonly b: GPUBuffer;
}

interface GpuBlock {
  readonly taps: GPUBuffer;
  readonly dwBias: GPUBuffer;
  readonly pw1: GpuLinear;
  readonly pw2: GpuLinear;
}

interface GpuPostFilter {
  readonly dim: number;
  readonly mlp: number;
  readonly embed: GpuLinear;
  /** With the zero bias: `hEmbed`'s bias is already in `tierBias`. */
  readonly hEmbed: GpuLinear;
  readonly tierBias: readonly GPUBuffer[];
  readonly normWeight: GPUBuffer;
  readonly normBias: GPUBuffer;
  readonly blocks: readonly GpuBlock[];
  readonly head: GpuLinear;
}

/** A row range of an activation buffer: item `b` starts at row `b * item + start`. */
interface Rows {
  readonly buf: GPUBuffer;
  readonly start: number;
  readonly item: number;
}

export interface HqNetworkOptions {
  /** Frames per channel the buffers hold (a window with its context): 640 + 2 * 41. */
  readonly rowsCap?: number;
}

export class HqNetwork {
  readonly rowsCap: number;
  readonly dim: number;
  readonly mlp: number;
  readonly hasPostFilter: boolean;
  /** The uniform arena for `recorder()`. */
  readonly arena: GPUBuffer;
  /** The folded input, `[channel][frame][144]` contiguous; see `writeInput`. */
  readonly input: GPUBuffer;

  private readonly owned: GPUBuffer[] = [];
  private weightBytes = 0;
  private activationBytes = 0;
  private readonly k: { readonly conv: Kernel; readonly dwln: Kernel; readonly ln: Kernel; readonly gelu: Kernel; readonly feat: Kernel };
  private readonly embed: GpuLinear;
  private readonly normWeight: GPUBuffer;
  private readonly normBias: GPUBuffer;
  private readonly blocks: readonly GpuBlock[];
  private readonly head: GpuLinear;
  private readonly pf: GpuPostFilter | undefined;
  private readonly x: GPUBuffer;
  private readonly h: GPUBuffer;
  private readonly u: GPUBuffer;
  private readonly headOut: GPUBuffer;
  private readonly feat: GPUBuffer | undefined;
  private readonly px: GPUBuffer | undefined;
  private readonly ph: GPUBuffer | undefined;
  private readonly pu: GPUBuffer | undefined;
  private readonly po: GPUBuffer | undefined;

  private constructor(
    readonly device: GPUDevice,
    weights: HqWeights,
    rowsCap: number,
  ) {
    this.rowsCap = rowsCap;
    this.dim = weights.dim;
    this.mlp = weights.mlp;
    this.hasPostFilter = weights.postFilter !== undefined;
    for (const [name, n] of [
      ['dim', weights.dim],
      ['mlp', weights.mlp],
      ['post-filter dim', weights.postFilter?.dim ?? 16],
      ['post-filter mlp', weights.postFilter?.mlp ?? 16],
    ] as const) {
      if (n % 16 !== 0) throw new Error(`${name} is ${n}, not a multiple of 16`);
    }
    if (weights.head.outputs !== HEAD_WIDTH) throw new Error(`the head is ${weights.head.outputs} wide, expected ${HEAD_WIDTH}`);
    this.k = {
      conv: makeKernel(device, 'hq-conv', CONV_WGSL, ['uniform', 'read', 'read', 'read', 'rw']),
      dwln: makeKernel(device, 'hq-dwln', DWLN_WGSL, ['uniform', 'read', 'read', 'read', 'rw']),
      ln: makeKernel(device, 'hq-ln', LN_WGSL, ['uniform', 'rw', 'read', 'read']),
      gelu: makeKernel(device, 'hq-gelu', GELU_WGSL, ['uniform', 'rw']),
      feat: makeKernel(device, 'hq-pf-feat', PF_FEAT_WGSL, ['uniform', 'read', 'rw']),
    };

    // ---- weights ----
    const upload = (data: Float32Array, label: string): GPUBuffer => {
      const buf = this.buffer(data.length * 4, GPUBufferUsage.STORAGE, true, label);
      new Float32Array(buf.getMappedRange()).set(data);
      buf.unmap();
      this.weightBytes += buf.size;
      return buf;
    };
    const linear = (l: FoldedLinear, label: string, bias?: Float32Array): GpuLinear => ({
      inputs: l.inputs,
      outputs: l.outputs,
      w: upload(l.weight, `${label}.w`),
      b: upload(bias ?? l.bias, `${label}.b`),
    });
    const block = (b: HqBlock, label: string): GpuBlock => ({
      taps: upload(b.taps, `${label}.taps`),
      dwBias: upload(b.dwBias, `${label}.dw-bias`),
      pw1: linear(b.pw1, `${label}.pw1`),
      pw2: linear(b.pw2, `${label}.pw2`),
    });
    this.embed = {
      inputs: KERNEL * FOLDED_INPUT,
      outputs: weights.dim,
      w: upload(weights.embed, 'embed.w'),
      b: upload(weights.embedBias, 'embed.b'),
    };
    this.normWeight = upload(weights.normWeight, 'norm.w');
    this.normBias = upload(weights.normBias, 'norm.b');
    this.blocks = weights.blocks.map((b, i) => block(b, `block${i}`));
    this.head = linear(weights.head, 'head');
    const pf = weights.postFilter;
    if (pf) {
      if (pf.embed.length !== PF_INPUT_PADDED * pf.dim) throw new Error('the post-filter embed is not [2064, dim]');
      if (pf.tierBias.length !== PF_MAX_Q) throw new Error(`the post-filter has ${pf.tierBias.length} tier biases`);
      this.pf = {
        dim: pf.dim,
        mlp: pf.mlp,
        embed: { inputs: PF_INPUT_PADDED, outputs: pf.dim, w: upload(pf.embed, 'pf.embed.w'), b: upload(pf.zeroBias, 'pf.zero-bias') },
        hEmbed: linear(pf.hEmbed, 'pf.h-embed', pf.zeroBias),
        tierBias: pf.tierBias.map((b, i) => upload(b, `pf.tier-bias${i + 1}`)),
        normWeight: upload(pf.normWeight, 'pf.norm.w'),
        normBias: upload(pf.normBias, 'pf.norm.b'),
        blocks: pf.blocks.map((b, i) => block(b, `pf.block${i}`)),
        head: linear(pf.head, 'pf.head'),
      };
    }

    // ---- activations ----
    const items = MAX_CHANNELS * rowsCap;
    const act = (floats: number, label: string): GPUBuffer => {
      const buf = this.buffer(floats * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, false, label);
      this.activationBytes += buf.size;
      return buf;
    };
    this.arena = this.buffer(MAX_SLOTS * UNIFORM_SLOT, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, false, 'hq-uniforms');
    this.input = act(items * FOLDED_INPUT, 'hq-input');
    this.x = act(items * weights.dim, 'hq-x');
    this.h = act(items * weights.dim, 'hq-h');
    this.u = act(items * weights.mlp, 'hq-u');
    this.headOut = act(items * HEAD_WIDTH, 'hq-head');
    if (this.pf) {
      // Zeroed at creation; columns 2050-2063 are never written.
      this.feat = act(items * PF_INPUT_PADDED, 'hq-pf-feat');
      this.px = act(items * this.pf.dim, 'hq-pf-x');
      this.ph = act(items * this.pf.dim, 'hq-pf-h');
      this.pu = act(items * this.pf.mlp, 'hq-pf-u');
      this.po = act(items * PF_BINS, 'hq-pf-o');
    }
  }

  static create(device: GPUDevice, weights: HqWeights, { rowsCap = 722 }: HqNetworkOptions = {}): HqNetwork {
    if (!Number.isInteger(rowsCap) || rowsCap < 1) throw new Error(`rowsCap ${rowsCap} is not a positive integer`);
    return new HqNetwork(device, weights, rowsCap);
  }

  /** GPU memory held, in bytes. */
  get gpuBytes(): { readonly weights: number; readonly activations: number } {
    return { weights: this.weightBytes, activations: this.activationBytes };
  }

  /** A recorder on this network's uniform arena (one per command buffer). */
  recorder(): Recorder {
    return new Recorder(this.device, this.arena);
  }

  /** Writes the folded input of a window: `[channel][frame][144]`, `channels * frames * 144` values. */
  writeInput(input: Float32Array, channels: number, frames: number): void {
    this.check(channels, frames);
    if (input.length !== channels * frames * FOLDED_INPUT) {
      throw new Error(`the input has ${input.length} values, expected ${channels} x ${frames} x ${FOLDED_INPUT}`);
    }
    this.device.queue.writeBuffer(this.input, 0, input.buffer, input.byteOffset, input.byteLength);
  }

  /**
   * Records the network for one window of `frames` frames per channel; `tiers[c]` is channel `c`'s codebook
   * count, `postFilter[c]` whether its post-filter runs (only at tiers 1-5, and only with post-filter weights).
   */
  record(rec: Recorder, frames: number, tiers: readonly number[], postFilter: readonly boolean[]): void {
    const C = tiers.length;
    this.check(C, frames);
    if (postFilter.length !== C) throw new Error(`${postFilter.length} post-filter flags for ${C} channels`);
    tiers.forEach((q, c) => {
      if (!Number.isInteger(q) || q < 1 || q > MAX_TIER) throw new Error(`channel ${c}: tier ${q} is outside 1..${MAX_TIER}`);
      if (postFilter[c] && (!this.pf || q > PF_MAX_Q)) {
        throw new Error(`channel ${c}: no post-filter at tier ${q}${this.pf ? '' : ' (the weights have none)'}`);
      }
    });
    const cap = this.rowsCap;
    const all = (buf: GPUBuffer): Rows => ({ buf, start: 0, item: cap });

    rec.tag = 'embed';
    this.conv(rec, this.embed, KERNEL, frames, C, { buf: this.input, start: 0, item: frames }, all(this.x), false);
    this.ln(rec, all(this.x), frames, this.dim, C, [this.normWeight, this.normBias]);
    this.blocks.forEach((b, i) => {
      rec.tag = `block${i}`;
      this.block(rec, b, this.dim, frames, C, 0, this.x, this.h, this.u);
    });
    rec.tag = 'head';
    this.ln(rec, all(this.x), frames, this.dim, C, undefined);
    this.conv(rec, this.head, 1, frames, C, all(this.x), all(this.headOut), false);

    const pf = this.pf;
    if (!pf || !this.feat || !this.px || !this.ph || !this.pu || !this.po) return;
    for (let c = 0; c < C; c++) {
      if (!postFilter[c]) continue;
      // Batch-1 dispatches on channel c's rows.
      const off = c * cap;
      const at = (buf: GPUBuffer): Rows => ({ buf, start: off, item: cap });
      const q = tiers[c] as number;
      rec.tag = `pf${c}.embed`;
      rec.dispatch(this.k.feat, [frames, off, off], [this.headOut, this.feat], [gridGroups(frames * PF_BINS), 1, 1]);
      this.conv(rec, pf.embed, 1, frames, 1, at(this.feat), at(this.px), false, pf.tierBias[q - 1]);
      this.conv(rec, pf.hEmbed, 1, frames, 1, at(this.x), at(this.px), true);
      this.ln(rec, at(this.px), frames, pf.dim, 1, [pf.normWeight, pf.normBias]);
      pf.blocks.forEach((b, i) => {
        rec.tag = `pf${c}.block${i}`;
        this.block(rec, b, pf.dim, frames, 1, off, this.px as GPUBuffer, this.ph as GPUBuffer, this.pu as GPUBuffer);
      });
      rec.tag = `pf${c}.head`;
      this.ln(rec, at(this.px), frames, pf.dim, 1, undefined);
      this.conv(rec, pf.head, 1, frames, 1, at(this.px), at(this.po), false);
    }
  }

  /** Bytes `copyOut` writes: the head of every channel, then the gains of each post-filter channel. */
  stagingBytes(frames: number, postFilter: readonly boolean[]): number {
    const filtered = postFilter.filter(Boolean).length;
    return (postFilter.length * frames * HEAD_WIDTH + filtered * frames * PF_BINS) * 4;
  }

  /**
   * Copies a recorded window's outputs to `staging` (from byte 0) in the layout `HqSplitStream.push` takes:
   * the head `[channel][frame][2050]`, then the gains `[frame][1025]` of each channel whose post-filter ran,
   * in channel order.
   */
  copyOut(encoder: GPUCommandEncoder, staging: GPUBuffer, frames: number, postFilter: readonly boolean[]): void {
    this.check(postFilter.length, frames);
    if (staging.size < this.stagingBytes(frames, postFilter)) throw new Error('the staging buffer is too small');
    const cap = this.rowsCap;
    let at = 0;
    for (let c = 0; c < postFilter.length; c++) {
      const bytes = frames * HEAD_WIDTH * 4;
      encoder.copyBufferToBuffer(this.headOut, c * cap * HEAD_WIDTH * 4, staging, at, bytes);
      at += bytes;
    }
    postFilter.forEach((on, c) => {
      if (!on) return;
      if (!this.po) throw new Error('the weights have no post-filter');
      const bytes = frames * PF_BINS * 4;
      encoder.copyBufferToBuffer(this.po, c * cap * PF_BINS * 4, staging, at, bytes);
      at += bytes;
    });
  }

  destroy(): void {
    for (const b of this.owned) b.destroy();
    this.owned.length = 0;
  }

  // ---------------------------------------------------------------- ops ----

  private check(channels: number, frames: number): void {
    if (!Number.isInteger(channels) || channels < 1 || channels > MAX_CHANNELS) {
      throw new Error(`${channels} channels; the network takes 1 to ${MAX_CHANNELS}`);
    }
    if (!Number.isInteger(frames) || frames < 1 || frames > this.rowsCap) {
      throw new Error(`a window of ${frames} frames; the network holds 1 to ${this.rowsCap}`);
    }
  }

  private buffer(bytes: number, usage: number, mapped: boolean, label: string): GPUBuffer {
    const size = Math.max(16, Math.ceil(bytes / 4) * 4);
    const buf = this.device.createBuffer({ label, size, usage, mappedAtCreation: mapped });
    this.owned.push(buf);
    return buf;
  }

  /**
   * A stride-1 conv with zero padding (`taps` 7: 3 frames each side; `taps` 1: a Linear) over `frames` rows of
   * each of `batch` items, rows past the window reading zeros. `accumulate` adds to `dst` (each element is
   * read and written by one invocation).
   */
  private conv(
    rec: Recorder, l: GpuLinear, taps: number, frames: number, batch: number, src: Rows, dst: Rows, accumulate: boolean, bias?: GPUBuffer,
  ): void {
    const cin = l.inputs / taps;
    if (!Number.isInteger(cin) || cin % 16 !== 0) throw new Error(`conv input of ${cin} channels is not a multiple of 16`);
    const cout = l.outputs;
    rec.dispatch(
      this.k.conv,
      [
        frames, cout, cin, taps, 1, 1, (taps - 1) / 2, frames,
        src.start, src.item, 0, 0, 0, 1, cout, 0,
        frames, dst.start, dst.item, accumulate ? 1 : 0,
      ],
      [src.buf, l.w, bias ?? l.b, dst.buf],
      [Math.ceil(cout / 64), Math.ceil(frames / 64), batch],
    );
  }

  /** Layer norm in place over `ch` channels, with the affine part when `affine` is given. */
  private ln(rec: Recorder, x: Rows, frames: number, ch: number, batch: number, affine: readonly [GPUBuffer, GPUBuffer] | undefined): void {
    const [w, b] = affine ?? [this.normWeight, this.normBias];
    rec.dispatch(this.k.ln, [frames, ch / 4, x.start, x.item, batch, affine ? 1 : 0], [x.buf, w, b], [Math.ceil((frames * batch) / 64), 1, 1]);
  }

  /** A `ConvNeXt` block on `x` (rows from `start`, item stride `rowsCap`), with `h` and `u` as working memory. */
  private block(
    rec: Recorder, b: GpuBlock, dim: number, frames: number, batch: number, start: number, x: GPUBuffer, h: GPUBuffer, u: GPUBuffer,
  ): void {
    const cap = this.rowsCap;
    const rows = (buf: GPUBuffer): Rows => ({ buf, start, item: cap });
    rec.dispatch(
      this.k.dwln,
      [frames, dim / 4, start, cap, start, cap, batch],
      [x, b.taps, b.dwBias, h],
      [Math.ceil((frames * batch) / 64), 1, 1],
    );
    this.conv(rec, b.pw1, 1, frames, batch, rows(h), rows(u), false);
    rec.dispatch(this.k.gelu, [frames, b.pw1.outputs / 4, start, cap, batch], [u], [gridGroups((frames * batch * b.pw1.outputs) / 4), 1, 1]);
    this.conv(rec, b.pw2, 1, frames, batch, rows(u), rows(x), true);
  }
}
