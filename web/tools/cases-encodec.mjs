// The EnCodec parity cases, for tools/make-refs.mjs (which documents the fields).
import { existsSync } from 'node:fs';
import { join } from 'node:path';

const enc = (name, model, rate, channels, seconds, seed, encode, extra = {}) => ({ name, model, rate, channels, seconds, seed, encode, ...extra });
const bw = (kbps) => ['-b', String(kbps)];

// Seeks: inside the limiter's look-back (1, 2425), just past it, one second, and far in (48 kHz files start at
// a later segment there; 24 kHz files and loops decode from the start and drop the samples before it).
const starts = [1, 2425, 2426, 48000, { frac: 0.37 }, { frac: 0.81 }, { fromEnd: 1 }];
const seeks = { starts };

export const cases = [
  enc('mono24_10s_1.5k', 'encodec-24k', 24000, 1, 10, 1, bw(1.5)),
  enc('mono24_10s_24k', 'encodec-24k', 24000, 1, 10, 1, bw(24), seeks),
  enc('mono24_60s_6k', 'encodec-24k', 24000, 1, 60, 2, bw(6)),
  enc('mono24_fx_0.5s_6k', 'encodec-24k', 24000, 1, 0.5, 3, bw(6)),
  enc('stereo48_3.5s_3k', 'encodec-48k', 48000, 2, 3.5, 4, bw(3)),
  enc('stereo48_3.5s_24k', 'encodec-48k', 48000, 2, 3.5, 4, bw(24)),
  enc('stereo48_75s_6k', 'encodec-48k', 48000, 2, 75, 5, bw(6), seeks),
  enc('stereo48_fx_0.4s_12k', 'encodec-48k', 48000, 2, 0.4, 6, bw(12)),
  // Configurable stride and cross-fade; the presets at beam 1 keep the refs quick to make.
  enc('stereo48_8s_music24', 'encodec-48k', 48000, 2, 8, 7, ['--preset', 'music24', '--beam', '1'], seeks),
  enc('stereo48_8s_music12', 'encodec-48k', 48000, 2, 8, 8, ['--preset', 'music12', '--beam', '1']),
  enc('stereo48_8s_music6', 'encodec-48k', 48000, 2, 8, 9, ['--preset', 'music6', '--beam', '1'], seeks),
  enc('stereo48_3s_edge_ss24000', 'encodec-48k', 48000, 2, 3, 10, ['--codebooks', '8', '--stride', '24000', '--crossfade', 'edge'], seeks),
  // Gapless loops (pre-skip, end trim, loop flag): the decode is trimmed and its end folded onto its start.
  enc('stereo48_5s_loop_music6', 'encodec-48k', 48000, 2, 5, 11, ['--preset', 'music6', '--beam', '1', '--loop'], seeks),
  enc('mono24_3s_loop_6k', 'encodec-24k', 24000, 1, 3, 12, ['-b', '6', '--loop'], seeks),
  // A stream without its length in the header, on short pages.
  enc('mono24_6s_streamed_6k', 'encodec-24k', 24000, 1, 6, 13, ['-b', '6', '--no-length', '--page-length', '30'], seeks),
  // The samples (with --samples): 10 s windows far into the file.
  ...['q3', 'q9', 'q16'].map((q) => ({
    name: `ravel_bolero_fast_${q}`,
    source: `samples/ravel_bolero_fast_${q}.pico`,
    windows: [
      { start: { frac: 0.37 }, seconds: 10 },
      // q3 at 0.81 N holds a numerically sensitive spot: 95% of the error energy is in the 0.1 s block at
      // 783.3 s (largest at sample 37602541), where native, wasm (73 dB) and the GPU (81 dB) all disagree; the
      // rest of the window is about 120 dB. So it is gated as sensitive (see tools/test-parity.mjs).
      { start: { frac: 0.81 }, seconds: 10, ...(q === 'q3' ? { sensitive: true } : {}) },
    ],
  })),
  // The listening clips at music12, when PICOTONE_LISTEN_DIR points at them.
  ...(process.env.PICOTONE_LISTEN_DIR
    ? ['orchestral', 'ambient-electronic']
        .map((clip) => [clip, join(process.env.PICOTONE_LISTEN_DIR, `${clip}-0-original.wav`)])
        .filter(([, src]) => existsSync(src))
        .map(([clip, src]) => enc(`stereo48_${clip}_music12`, 'encodec-48k', 48000, 2, 120, 0, ['--preset', 'music12'], { sourceWav: src }))
    : []),
];
