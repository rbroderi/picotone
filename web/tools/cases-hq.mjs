// The HQ (dac44) parity cases, for tools/make-refs.mjs (which documents the fields).
// Every synthetic case has a final reference, a raw one (no limiter, no declicker) and seeks; the samples
// (behind --samples) are checked on windows cut from one native decode each.

const RAW = { kind: 'raw', args: ['--no-limit', '--no-declick'] };
const REFS = [{ kind: 'final', args: [] }, RAW];
const STARTS = [2426, 44100, { frac: 0.37 }, { frac: 0.81 }, { fromEnd: 1 }];

const hq = (name, channels, seconds, seed, encode, extra = {}) => ({
  name,
  model: 'hq',
  rate: 44100,
  channels,
  seconds,
  seed,
  encode: channels === 1 ? [...encode, '--channel-format', 'mono'] : encode,
  refs: REFS,
  starts: STARTS,
  ...extra,
});
const q = (n) => ['--codebooks', String(n)];

const sample = (name, extra = {}) => ({
  name,
  model: 'hq',
  source: `samples/${name}.pico`,
  windows: [
    { start: 0, seconds: 20 },
    { start: { frac: 0.37 }, seconds: 10 },
    { start: { frac: 0.81 }, seconds: 10 },
  ],
  ...extra,
});

export const cases = [
  // The layouts of wasm/test/run.mjs.
  hq('hq_mono_q9_3s', 1, 3, 21, q(9)),
  hq('hq_lr_q5_4s', 2, 4, 31, [...q(5), '--stereo', 'lr']),
  // Mid/side 9+4 (post-filter on the side only, no declicker) on 30-frame pages, no length in the header.
  hq('hq_ms_q9_streamed', 2, 4, 32, [...q(9), '--side-codebooks', '4', '--stereo', 'ms', '--no-length', '--page-length', '30']),
  hq('hq_ps_q3_4s', 2, 4, 33, [...q(3), '--stereo', 'parametric']),
  hq('hq_ps10_q1_3s', 2, 3, 34, [...q(1), '--stereo', 'parametric', '--ps-bands', '10', '--ps-frames', '4']),
  hq('hq_loop_q6_3s', 2, 3, 36, [...q(6), '--stereo', 'lr', '--loop']),
  hq('hq_stereo_q5_30s', 2, 30, 35, [...q(5), '--stereo', 'lr'], { starts: [...STARTS, 22050, 83790, 97465, 97466] }),
  hq('hq_stereo_q9_30s', 2, 30, 35, [...q(9), '--stereo', 'lr']),
  // Tiers 1 and 16, mid/side 5+2 (post-filter on both, declicker on), a layer, a file shorter than one context.
  hq('hq_lr_q1_6s', 2, 6, 41, [...q(1), '--stereo', 'lr']),
  hq('hq_lr_q16_6s', 2, 6, 42, [...q(16), '--stereo', 'lr']),
  hq('hq_ms_q5_side2_6s', 2, 6, 43, [...q(5), '--side-codebooks', '2', '--stereo', 'ms']),
  hq('hq_layered_q3_16_6s', 2, 6, 44, [...q(3), '--layer-codebooks', '16'], { layer: true }),
  hq('hq_fx_0.3s_q3', 1, 0.3, 45, q(3)),
  // The samples (961 s each): --samples only.
  sample('ravel_bolero_hq_q3'),
  sample('ravel_bolero_hq_q9'),
  sample('ravel_bolero_hq_q16'),
  sample('ravel_bolero_hq_q3_layered', { layer: true }),
];
