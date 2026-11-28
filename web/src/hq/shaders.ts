/**
 * WGSL kernels of the HQ (Vocos) network besides the shared `CONV_WGSL`. Activations are time-major f32:
 * value `c` of frame `t` of item `b` is at `((b * item) + start + t) * ch + c`.
 *
 * Every layer norm sums in 16 lanes (`lane[c & 15]`, held as four `vec4f`), combines the lanes pairwise (lane
 * `i` + lane `i + 8`, then `i + 4`, `i + 2`, `i + 1`), and computes `rstd = 1 / sqrt(squares / ch + eps)` with
 * eps 1e-6, as `layer_norm_row` in `src/kernels.rs` does on 8-wide SIMD. Channel counts must be multiples of
 * 16 (the weight loader refuses others).
 */

/** Combines 16 lanes pairwise: (i, i + 8), then (i, i + 4), (i, i + 2), (i, i + 1). */
const LANES = /* wgsl */ `
const EPS: f32 = 1e-6;
fn combine(a: vec4f, b: vec4f, c: vec4f, d: vec4f) -> f32 {
  let e = a + c;
  let f = b + d;
  let g = e + f;
  return (g.x + g.z) + (g.y + g.w);
}
`;

/**
 * Depthwise k7 conv (zero padding at both ends of the window) then a layer norm without the affine part, for
 * one item and frame per invocation: `h[t] = bias + sum_j taps[j + 3 - t] * x[j]`, `j` ascending from
 * `max(t - 3, 0)` to `min(t + 3, rows - 1)`. Bindings: uniforms, `x` (read), `taps` `[7][ch]`, `bias`, `h`.
 */
export const DWLN_WGSL = LANES + /* wgsl */ `
struct P { rows: u32, ch4: u32, x_start: u32, x_item: u32, h_start: u32, h_item: u32, batch: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<vec4f>;
@group(0) @binding(2) var<storage, read> taps: array<vec4f>;
@group(0) @binding(3) var<storage, read> bias: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> h: array<vec4f>;

fn dw(c4: u32, xrow: u32, t: u32, j0: u32, j1: u32) -> vec4f {
  var v = bias[c4];
  for (var j = j0; j <= j1; j++) {
    v = fma(taps[(j + 3u - t) * p.ch4 + c4], x[(xrow + j) * p.ch4 + c4], v);
  }
  return v;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let n = gid.x;
  if (n >= p.batch * p.rows) { return; }
  let b = n / p.rows;
  let t = n % p.rows;
  let xrow = b * p.x_item + p.x_start;
  let base = (b * p.h_item + p.h_start + t) * p.ch4;
  let j0 = select(0u, t - 3u, t >= 3u);
  let j1 = min(t + 3u, p.rows - 1u);
  var s0 = vec4f(0.0); var s1 = vec4f(0.0); var s2 = vec4f(0.0); var s3 = vec4f(0.0);
  for (var c4 = 0u; c4 < p.ch4; c4 += 4u) {
    let v0 = dw(c4, xrow, t, j0, j1);
    let v1 = dw(c4 + 1u, xrow, t, j0, j1);
    let v2 = dw(c4 + 2u, xrow, t, j0, j1);
    let v3 = dw(c4 + 3u, xrow, t, j0, j1);
    h[base + c4] = v0; h[base + c4 + 1u] = v1; h[base + c4 + 2u] = v2; h[base + c4 + 3u] = v3;
    s0 += v0; s1 += v1; s2 += v2; s3 += v3;
  }
  let count = f32(p.ch4 * 4u);
  let mean = combine(s0, s1, s2, s3) / count;
  s0 = vec4f(0.0); s1 = vec4f(0.0); s2 = vec4f(0.0); s3 = vec4f(0.0);
  for (var c4 = 0u; c4 < p.ch4; c4 += 4u) {
    let d0 = h[base + c4] - mean;
    let d1 = h[base + c4 + 1u] - mean;
    let d2 = h[base + c4 + 2u] - mean;
    let d3 = h[base + c4 + 3u] - mean;
    s0 = fma(d0, d0, s0); s1 = fma(d1, d1, s1); s2 = fma(d2, d2, s2); s3 = fma(d3, d3, s3);
  }
  let rstd = 1.0 / sqrt(combine(s0, s1, s2, s3) / count + EPS);
  for (var c4 = 0u; c4 < p.ch4; c4++) {
    h[base + c4] = (h[base + c4] - mean) * rstd;
  }
}
`;

/**
 * Layer norm in place, one item and frame per invocation; with `affine = 1`, `fma((v - mean) * rstd, w, b)`.
 * Bindings: uniforms, `x` (read-write), `w`, `b` (bound but unread without the affine part).
 */
export const LN_WGSL = LANES + /* wgsl */ `
struct P { rows: u32, ch4: u32, start: u32, item: u32, batch: u32, affine: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> x: array<vec4f>;
@group(0) @binding(2) var<storage, read> w: array<vec4f>;
@group(0) @binding(3) var<storage, read> bb: array<vec4f>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let n = gid.x;
  if (n >= p.batch * p.rows) { return; }
  let b = n / p.rows;
  let t = n % p.rows;
  let base = (b * p.item + p.start + t) * p.ch4;
  var s0 = vec4f(0.0); var s1 = vec4f(0.0); var s2 = vec4f(0.0); var s3 = vec4f(0.0);
  for (var c4 = 0u; c4 < p.ch4; c4 += 4u) {
    s0 += x[base + c4]; s1 += x[base + c4 + 1u]; s2 += x[base + c4 + 2u]; s3 += x[base + c4 + 3u];
  }
  let count = f32(p.ch4 * 4u);
  let mean = combine(s0, s1, s2, s3) / count;
  s0 = vec4f(0.0); s1 = vec4f(0.0); s2 = vec4f(0.0); s3 = vec4f(0.0);
  for (var c4 = 0u; c4 < p.ch4; c4 += 4u) {
    let d0 = x[base + c4] - mean;
    let d1 = x[base + c4 + 1u] - mean;
    let d2 = x[base + c4 + 2u] - mean;
    let d3 = x[base + c4 + 3u] - mean;
    s0 = fma(d0, d0, s0); s1 = fma(d1, d1, s1); s2 = fma(d2, d2, s2); s3 = fma(d3, d3, s3);
  }
  let rstd = 1.0 / sqrt(combine(s0, s1, s2, s3) / count + EPS);
  if (p.affine == 1u) {
    for (var c4 = 0u; c4 < p.ch4; c4++) {
      x[base + c4] = fma((x[base + c4] - mean) * rstd, w[c4], bb[c4]);
    }
  } else {
    for (var c4 = 0u; c4 < p.ch4; c4++) {
      x[base + c4] = (x[base + c4] - mean) * rstd;
    }
  }
}
`;

/**
 * Exact GELU in place, `x * 0.5 * (1 + erf(x / sqrt 2))`, with the rational `erf` of `src/kernels.rs` (XLA's:
 * clamp at 4, Horner with `fma` on `x * x`, `x * p / q`). Bindings: uniforms, `x` (read-write).
 */
export const GELU_WGSL = /* wgsl */ `
struct P { rows: u32, ch4: u32, start: u32, item: u32, batch: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> x: array<vec4f>;

fn erf4(v: vec4f) -> vec4f {
  let z = clamp(v, vec4f(-4.0), vec4f(4.0));
  let z2 = z * z;
  var a = vec4f(-2.7261423e-10);
  a = fma(z2, a, vec4f(2.7706814e-8));
  a = fma(z2, a, vec4f(-2.101024e-6));
  a = fma(z2, a, vec4f(-5.6925064e-5));
  a = fma(z2, a, vec4f(-7.3499063e-4));
  a = fma(z2, a, vec4f(-2.9546e-3));
  a = fma(z2, a, vec4f(-1.6096033e-2));
  var q = vec4f(-1.4566072e-5);
  q = fma(z2, q, vec4f(-2.1337406e-4));
  q = fma(z2, q, vec4f(-1.682827e-3));
  q = fma(z2, q, vec4f(-7.3733294e-3));
  q = fma(z2, q, vec4f(-1.426474e-2));
  return z * a / q;
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let per = p.rows * p.ch4;
  let total = p.batch * per;
  for (var i = gid.x; i < total; i += nw.x * 256u) {
    let b = i / per;
    let k = (b * p.item + p.start) * p.ch4 + i % per;
    let v = x[k];
    x[k] = (v * 0.5) * (vec4f(1.0) + erf4(v * 0.70710678118654752));
  }
}
`;

/**
 * `exp(x)` for `-87 <= x <= 87` from `exp_parts` of `src/kernels.rs`: `x = n ln 2 + r`, `expm1(r)` by its
 * degree-7 polynomial, `2^n expm1(r) + 2^n`. Good to about an ulp, where the WGSL builtin may lose
 * `|x| log2(e)` ulps to its argument scaling.
 */
export const EXP_WGSL = /* wgsl */ `
fn exp_parts(x: f32) -> f32 {
  let n = round(x * 1.44269504088896341);
  var r = fma(n, -0.69314575, x);
  r = fma(n, -1.4286068e-6, r);
  var poly = 1.0 / 5040.0;
  poly = fma(poly, r, 1.0 / 720.0);
  poly = fma(poly, r, 1.0 / 120.0);
  poly = fma(poly, r, 1.0 / 24.0);
  poly = fma(poly, r, 1.0 / 6.0);
  poly = fma(poly, r, 0.5);
  let expm1 = fma(poly, r * r, r);
  // GPUs flush a subnormal product inside fma: below 2^-64 the scale is applied in two steps (the second,
  // a power of two on a normal result, is exact).
  let ni = i32(n);
  let low = ni < -64;
  let scale = bitcast<f32>(u32(select(ni, ni + 64, low) + 127) << 23u);
  let v = fma(scale, expm1, scale);
  return select(v, v * 5.421010862427522e-20, low);
}
`;

/** The power the post-filter compresses magnitudes with, `0.3 - 1` in f32 as `src/vocos.rs` computes it. */
const PF_POWER = Math.fround(Math.fround(0.3) - 1);

/**
 * The post-filter's input features, one frame and bin `k < 1025` per invocation (batch 1, rows addressed by
 * `head_start` / `feat_start`): from the head's `l = head[k]`, `p = head[1025 + k]`, the spectrum
 * `m = min(exp(clamp(l, -87, 4.7)), 100)` times the cosine and sine of `p` (the polynomials and two-part pi
 * reduction of `polar_vector`, not the builtins, which WGSL allows an error of 2^-11), then
 * `feat = (a, b) * (|(a, b)| + 1e-5)^-0.7`. Columns 2050 to 2063 of `feat` are never written.
 *
 * `ported`: `exp` is `exp_parts` and the power is `exp_parts(-0.7 * log(x))`; otherwise the builtins
 * `exp` and `pow` (the test page's accuracy probe decides; see `PF_FEAT_WGSL`).
 */
export function pfFeatWgsl(ported: boolean): string {
  const exp = ported ? 'exp_parts(lc)' : 'exp(lc)';
  const power = ported ? 'exp_parts(PF_POWER * log(mag + 1e-5))' : 'pow(mag + 1e-5, PF_POWER)';
  return (
    EXP_WGSL +
    /* wgsl */ `
struct P { rows: u32, head_start: u32, feat_start: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> head: array<f32>;
@group(0) @binding(2) var<storage, read_write> feat: array<f32>;

const BINS: u32 = 1025u;
const HEAD: u32 = 2050u;
const FEAT: u32 = 2064u;
const PF_POWER: f32 = ${PF_POWER};
const FRAC_1_PI: f32 = 0.318309886183790672;
const PI_HI: f32 = 3.140625;
const PI_LO: f32 = 9.676536e-4;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let total = p.rows * BINS;
  for (var i = gid.x; i < total; i += nw.x * 256u) {
    let t = i / BINS;
    let k = i % BINS;
    let row = (p.head_start + t) * HEAD;
    let l = head[row + k];
    let ph = head[row + BINS + k];
    let lc = clamp(l, -87.0, 4.7);
    let m = min(${exp}, 100.0);
    let kk = round(ph * FRAC_1_PI);
    let r = (ph - kk * PI_HI) - kk * PI_LO;
    let r2 = r * r;
    var s = -1.0 / 39916800.0;
    s = fma(s, r2, 1.0 / 362880.0);
    s = fma(s, r2, -1.0 / 5040.0);
    s = fma(s, r2, 1.0 / 120.0);
    s = fma(s, r2, -1.0 / 6.0);
    s = fma(s * r2, r, r);
    var c = 1.0 / 479001600.0;
    c = fma(c, r2, -1.0 / 3628800.0);
    c = fma(c, r2, 1.0 / 40320.0);
    c = fma(c, r2, -1.0 / 720.0);
    c = fma(c, r2, 1.0 / 24.0);
    c = fma(c, r2, -1.0 / 2.0);
    c = fma(c, r2, 1.0);
    if ((i32(kk) & 1) != 0) {
      s = -s;
      c = -c;
    }
    let a = m * c;
    let b = m * s;
    let mag = sqrt(a * a + b * b);
    let scale = ${power};
    let out = (p.feat_start + t) * FEAT;
    feat[out + k] = a * scale;
    feat[out + BINS + k] = b * scale;
  }
}
`
  );
}

/** Whether `PF_FEAT_WGSL` uses the ported `exp` and power (set from the test page's accuracy probe). */
export const PF_FEAT_PORTED = true;
export const PF_FEAT_WGSL = pfFeatWgsl(PF_FEAT_PORTED);
