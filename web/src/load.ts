/** One entry point for every model the WebGPU decoder can hold. */

import { type DecodeOptions, type DecodedAudio, type LoadOptions, PicotoneWebGpu } from './decoder.js';
import { HqWebGpu } from './hq/engine.js';

/** What every GPU engine offers. */
export interface GpuDecoder {
  /** Model name (`encodec_24khz`, `encodec_48khz`, `dac44`). */
  readonly name: string;
  readonly sampleRate: number;
  /** Output channels (for `dac44`: at most; a file is mono or stereo). */
  readonly channels: number;
  /** Decodes a `.pico` file. Decodes running at once on one engine interleave window by window or batch by batch. */
  decode(file: Uint8Array, opts?: DecodeOptions): Promise<DecodedAudio>;
  /** Releases the engine's GPU buffers. */
  destroy(): void;
  /** GPU memory held, in bytes. */
  readonly gpuBytes: { readonly weights: number; readonly activations: number };
}

/** Loads the engine for `opts.model`: {@link HqWebGpu} for `dac44`, else {@link PicotoneWebGpu}. */
export async function loadDecoder(opts: LoadOptions): Promise<GpuDecoder> {
  if (opts.model === 'dac44') return HqWebGpu.load(opts);
  return PicotoneWebGpu.load(opts);
}
