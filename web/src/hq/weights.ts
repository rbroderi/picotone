/**
 * The HQ (Vocos) weights for the GPU: `dac44_vocos.safetensors` parsed, with layer norms and layer scales
 * folded into the Linear layers at load, as `vocos::fold_linear` does in Rust.
 *
 * Matrices come out as `[inputs, outputs]` row-major (row `i`, column `o`), which is what `CONV_WGSL` reads.
 */

export interface Tensor {
  readonly shape: readonly number[];
  readonly data: Float32Array;
}

/** A Linear layer ready for the GPU: `weight` is `[inputs, outputs]` row-major. */
export interface FoldedLinear {
  readonly inputs: number;
  readonly outputs: number;
  readonly weight: Float32Array;
  readonly bias: Float32Array;
}

export interface HqBlock {
  /** Depthwise taps, `[7][dim]` (row `tap`, column channel). */
  readonly taps: Float32Array;
  readonly dwBias: Float32Array;
  /** `[dim, mlp]`, folded with the block's norm. */
  readonly pw1: FoldedLinear;
  /** `[mlp, dim]`, folded with `gamma`. */
  readonly pw2: FoldedLinear;
}

export interface HqPostFilter {
  readonly dim: number;
  readonly mlp: number;
  /** `[2064, dim]`: 2050 real rows then 14 zero rows. No bias; see `tierBias`. */
  readonly embed: Float32Array;
  /** `[decoderDim, dim]`, folded with the decoder's `final_norm`; its bias is in `tierBias`. */
  readonly hEmbed: FoldedLinear;
  /** `embed_bias + h_bias + tier_emb[q]` for q = 1..5, index `q - 1`, each `dim` long. */
  readonly tierBias: readonly Float32Array[];
  readonly normWeight: Float32Array;
  readonly normBias: Float32Array;
  readonly blocks: readonly HqBlock[];
  /** `[dim, 1025]`, folded with `pf.final_norm`. */
  readonly head: FoldedLinear;
  /** A zero bias of `dim` values (for kernels that always add one). */
  readonly zeroBias: Float32Array;
}

export interface HqWeights {
  readonly dim: number;
  readonly mlp: number;
  readonly blocks: readonly HqBlock[];
  /** The raw `codebooks` tensor, `[16, 1024, 8]`. */
  readonly codebooks: Tensor;
  /** Latent frames of context per side: `3 * (1 + blocks) + 3 * pfBlocks + 2`. */
  readonly context: number;
  /** `[7 * 144, dim]`, row `tap * 144 + input`. */
  readonly embed: Float32Array;
  readonly embedBias: Float32Array;
  readonly normWeight: Float32Array;
  readonly normBias: Float32Array;
  /** `[dim, 2050]`, folded with `final_norm`. */
  readonly head: FoldedLinear;
  readonly postFilter: HqPostFilter | undefined;
}

export const KERNEL = 7;
export const FOLDED_INPUT = 144;
export const HEAD_WIDTH = 2050;
export const PF_BINS = HEAD_WIDTH / 2;
/** The post-filter's input features, padded up to a multiple of 16. */
export const PF_INPUT_PADDED = 2064;
export const PF_MAX_Q = 5;

interface HeaderEntry {
  readonly dtype: string;
  readonly shape: readonly number[];
  readonly data_offsets: readonly [number, number];
}

/** Parses a safetensors file: 8-byte little-endian length, a JSON header, the data. F32 only. */
export function parseSafetensors(bytes: Uint8Array): Map<string, Tensor> {
  if (bytes.byteLength < 8) throw new Error('safetensors: file too short');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const headerLength = Number(view.getBigUint64(0, true));
  if (!Number.isSafeInteger(headerLength) || 8 + headerLength > bytes.byteLength) {
    throw new Error('safetensors: bad header length');
  }
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + headerLength))) as Record<
    string,
    HeaderEntry | Record<string, string>
  >;
  const base = bytes.byteOffset + 8 + headerLength;
  const dataLength = bytes.byteLength - 8 - headerLength;
  const tensors = new Map<string, Tensor>();
  for (const [name, entry] of Object.entries(header)) {
    if (name === '__metadata__') continue;
    const { dtype, shape, data_offsets: offsets } = entry as HeaderEntry;
    if (dtype !== 'F32') throw new Error(`safetensors: tensor ${name} is ${dtype}, only F32 is supported`);
    const [begin, end] = offsets;
    const count = shape.reduce((a, b) => a * b, 1);
    if (end - begin !== count * 4 || end > dataLength || begin < 0) {
      throw new Error(`safetensors: tensor ${name} has an inconsistent size`);
    }
    const start = base + begin;
    // A view when the bytes are 4-aligned, else a copy.
    const data =
      start % 4 === 0
        ? new Float32Array(bytes.buffer, start, count)
        : new Float32Array(bytes.buffer.slice(start, start + count * 4));
    tensors.set(name, { shape, data });
  }
  return tensors;
}

/**
 * A PyTorch Linear (`weight` `[outputs, inputs]`) as an `[inputs, outputs]` matrix and a bias, with an optional
 * LayerNorm affine part before it (`w * scale[i]`, `b + sum_i w * shift[i]`, `i` ascending) and an optional
 * per-output scale after it. Computed in doubles and rounded once.
 */
export function foldLinear(
  weight: Float32Array,
  bias: Float32Array,
  [outputs, inputs]: readonly [number, number],
  before?: readonly [Float32Array, Float32Array],
  after?: Float32Array,
): FoldedLinear {
  if (
    weight.length !== outputs * inputs ||
    bias.length !== outputs ||
    (before !== undefined && (before[0].length !== inputs || before[1].length !== inputs)) ||
    (after !== undefined && after.length !== outputs)
  ) {
    throw new Error('linear layer size mismatch');
  }
  const outBias = new Float32Array(outputs);
  const out = new Float32Array(inputs * outputs);
  for (let o = 0; o < outputs; o++) {
    const post = after === undefined ? 1 : (after[o] as number);
    let b = bias[o] as number;
    for (let i = 0; i < inputs; i++) {
      const w = weight[o * inputs + i] as number;
      if (before !== undefined) b += w * (before[1][i] as number);
      out[i * outputs + o] = Math.fround(w * (before === undefined ? 1 : (before[0][i] as number)) * post);
    }
    outBias[o] = Math.fround(b * post);
  }
  return { inputs, outputs, weight: out, bias: outBias };
}

function get(tensors: Map<string, Tensor>, name: string, shape: readonly number[]): Float32Array {
  const t = tensors.get(name);
  if (t === undefined) throw new Error(`missing tensor ${name}`);
  if (t.shape.length !== shape.length || t.shape.some((n, k) => n !== shape[k])) {
    throw new Error(`tensor ${name} has shape [${t.shape.join(', ')}], expected [${shape.join(', ')}]`);
  }
  return t.data;
}

function firstDim(tensors: Map<string, Tensor>, name: string): number {
  const n = tensors.get(name)?.shape[0];
  if (n === undefined) throw new Error(`missing tensor ${name}`);
  return n;
}

function loadBlock(tensors: Map<string, Tensor>, p: string, dim: number, mlp: number): HqBlock {
  const tapsIn = get(tensors, `${p}.dwconv.weight`, [dim, KERNEL]);
  const taps = new Float32Array(KERNEL * dim);
  for (let c = 0; c < dim; c++) {
    for (let j = 0; j < KERNEL; j++) taps[j * dim + c] = tapsIn[c * KERNEL + j] as number;
  }
  const normWeight = get(tensors, `${p}.norm.weight`, [dim]);
  const normBias = get(tensors, `${p}.norm.bias`, [dim]);
  const pw1 = foldLinear(
    get(tensors, `${p}.pw1.weight`, [mlp, dim]),
    get(tensors, `${p}.pw1.bias`, [mlp]),
    [mlp, dim],
    [normWeight, normBias],
  );
  const pw2 = foldLinear(
    get(tensors, `${p}.pw2.weight`, [dim, mlp]),
    get(tensors, `${p}.pw2.bias`, [dim]),
    [dim, mlp],
    undefined,
    get(tensors, `${p}.gamma`, [dim]),
  );
  return { taps, dwBias: get(tensors, `${p}.dwconv.bias`, [dim]), pw1, pw2 };
}

function loadBlocks(tensors: Map<string, Tensor>, prefix: string, dim: number, mlp: number): HqBlock[] {
  const blocks: HqBlock[] = [];
  while (tensors.has(`${prefix}block${blocks.length}.gamma`)) {
    blocks.push(loadBlock(tensors, `${prefix}block${blocks.length}`, dim, mlp));
  }
  return blocks;
}

function check16(name: string, n: number): void {
  if (n % 16 !== 0) throw new Error(`${name} is ${n}, not a multiple of 16`);
}

function loadPostFilter(
  tensors: Map<string, Tensor>,
  decoderDim: number,
  finalNorm: readonly [Float32Array, Float32Array],
): HqPostFilter {
  const dim = firstDim(tensors, 'pf.embed.bias');
  const mlp = firstDim(tensors, 'pf.block0.pw1.bias');
  check16('post-filter dim', dim);
  check16('post-filter mlp', mlp);
  const embedFolded = foldLinear(
    get(tensors, 'pf.embed.weight', [dim, HEAD_WIDTH]),
    get(tensors, 'pf.embed.bias', [dim]),
    [dim, HEAD_WIDTH],
  );
  const embed = new Float32Array(PF_INPUT_PADDED * dim);
  embed.set(embedFolded.weight);
  const hEmbed = foldLinear(
    get(tensors, 'pf.h_embed.weight', [dim, decoderDim]),
    get(tensors, 'pf.h_embed.bias', [dim]),
    [dim, decoderDim],
    finalNorm,
  );
  const tiers = get(tensors, 'pf.tier_emb.weight', [PF_MAX_Q + 1, dim]);
  const tierBias: Float32Array[] = [];
  for (let q = 1; q <= PF_MAX_Q; q++) {
    const row = new Float32Array(dim);
    for (let c = 0; c < dim; c++) {
      row[c] = Math.fround(
        (embedFolded.bias[c] as number) + (hEmbed.bias[c] as number) + (tiers[q * dim + c] as number),
      );
    }
    tierBias.push(row);
  }
  const blocks = loadBlocks(tensors, 'pf.', dim, mlp);
  if (blocks.length === 0) throw new Error('the post-filter has no blocks');
  const head = foldLinear(
    get(tensors, 'pf.head.weight', [PF_BINS, dim]),
    get(tensors, 'pf.head.bias', [PF_BINS]),
    [PF_BINS, dim],
    [get(tensors, 'pf.final_norm.weight', [dim]), get(tensors, 'pf.final_norm.bias', [dim])],
  );
  return {
    dim,
    mlp,
    embed,
    hEmbed,
    tierBias,
    normWeight: get(tensors, 'pf.norm.weight', [dim]),
    normBias: get(tensors, 'pf.norm.bias', [dim]),
    blocks,
    head,
    zeroBias: new Float32Array(dim),
  };
}

/**
 * Loads the bytes of `dac44_vocos.safetensors`. `config` is the parsed `dac44_vocos.json`, when available; its
 * `receptive_frames` must equal the context computed from the tensors.
 */
export function loadHqWeights(bytes: Uint8Array, config?: { readonly receptive_frames?: number }): HqWeights {
  const tensors = parseSafetensors(bytes);
  const dim = firstDim(tensors, 'embed.bias');
  const mlp = firstDim(tensors, 'block0.pw1.bias');
  const width = firstDim(tensors, 'head.bias');
  check16('dim', dim);
  check16('mlp', mlp);
  if (width !== HEAD_WIDTH) throw new Error(`the head is ${width} wide, expected ${HEAD_WIDTH}`);
  const codebooks = tensors.get('codebooks');
  if (codebooks === undefined) throw new Error('missing tensor codebooks');
  const embedIn = get(tensors, 'embed.weight', [dim, FOLDED_INPUT, KERNEL]);
  const embed = new Float32Array(KERNEL * FOLDED_INPUT * dim);
  for (let tap = 0; tap < KERNEL; tap++) {
    for (let i = 0; i < FOLDED_INPUT; i++) {
      const row = (tap * FOLDED_INPUT + i) * dim;
      for (let o = 0; o < dim; o++) embed[row + o] = embedIn[(o * FOLDED_INPUT + i) * KERNEL + tap] as number;
    }
  }
  const blocks = loadBlocks(tensors, '', dim, mlp);
  if (blocks.length === 0) throw new Error('the checkpoint has no ConvNeXt blocks');
  const finalNorm: readonly [Float32Array, Float32Array] = [
    get(tensors, 'final_norm.weight', [dim]),
    get(tensors, 'final_norm.bias', [dim]),
  ];
  const head = foldLinear(
    get(tensors, 'head.weight', [width, dim]),
    get(tensors, 'head.bias', [width]),
    [width, dim],
    finalNorm,
  );
  const postFilter = tensors.has('pf.embed.bias') ? loadPostFilter(tensors, dim, finalNorm) : undefined;
  const context = 3 * (1 + blocks.length) + 3 * (postFilter?.blocks.length ?? 0) + 2;
  if (config?.receptive_frames !== undefined && config.receptive_frames !== context) {
    throw new Error(`receptive_frames is ${config.receptive_frames} in the config, ${context} from the tensors`);
  }
  return {
    dim,
    mlp,
    blocks,
    codebooks,
    context,
    embed,
    embedBias: get(tensors, 'embed.bias', [dim]),
    normWeight: get(tensors, 'norm.weight', [dim]),
    normBias: get(tensors, 'norm.bias', [dim]),
    head,
    postFilter,
  };
}
