// Checks web/src/hq/weights.ts: the folded layers equal the unfolded chain (LayerNorm affine, Linear, scale)
// computed in doubles, and the context is right. Run: node --test web/src/test/hq-weights.test.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { build } from 'esbuild';

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, '..', '..', '..');
const out = join(mkdtempSync(join(tmpdir(), 'hq-weights-')), 'weights.mjs');
await build({
  entryPoints: [join(here, '..', 'hq', 'weights.ts')],
  outfile: out,
  bundle: true,
  format: 'esm',
  platform: 'node',
  logLevel: 'silent',
});
const W = await import(pathToFileURL(out).href);

const files = {
  tiny_pf: { path: 'tests/data/vocos_tiny_pf.safetensors', context: 41, pf: true },
  real: { path: 'weights/dac44_vocos.safetensors', context: 41, pf: true, config: 'weights/dac44_vocos.json' },
  tiny: { path: 'tests/data/vocos_tiny.safetensors', context: 29, pf: false },
};
const bytesOf = (f) => new Uint8Array(readFileSync(join(root, f.path)));

// Deterministic generator (mulberry32).
function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Checks `folded` against the chain  y[o] = post[o] * (bias[o] + sum_i w[o][i] * (x[i] * scale[i] + shift[i]))
// on 20 random inputs. The tolerance is relative to the sum of the absolute terms (the folded weights are
// rounded to f32, so a cancelling sum has no relative accuracy of its own).
function checkLayer(label, folded, raw, bias, [outputs, inputs], before, after, seed) {
  assert.equal(folded.inputs, inputs, label);
  assert.equal(folded.outputs, outputs, label);
  const next = rng(seed);
  let worst = 0;
  for (let n = 0; n < 20; n++) {
    const x = Array.from({ length: inputs }, () => next() * 4 - 2);
    for (let o = 0; o < outputs; o++) {
      let ref = bias[o];
      let mag = Math.abs(bias[o]);
      for (let i = 0; i < inputs; i++) {
        const xi = before ? x[i] * before[0][i] + before[1][i] : x[i];
        ref += raw[o * inputs + i] * xi;
        mag += Math.abs(raw[o * inputs + i] * xi);
      }
      const post = after ? after[o] : 1;
      ref *= post;
      mag *= Math.abs(post);
      let got = folded.bias[o];
      for (let i = 0; i < inputs; i++) got += folded.weight[i * outputs + o] * x[i];
      worst = Math.max(worst, Math.abs(got - ref) / (mag || 1));
    }
  }
  assert.ok(worst < 1e-6, `${label}: worst relative deviation ${worst}`);
  return worst;
}

for (const [name, f] of Object.entries(files)) {
  test(`hq weights: ${name}`, () => {
    const bytes = bytesOf(f);
    const config = f.config ? JSON.parse(readFileSync(join(root, f.config), 'utf8')) : undefined;
    const w = W.loadHqWeights(bytes, config);
    const t = W.parseSafetensors(bytes);
    const raw = (n) => t.get(n).data;
    assert.equal(w.context, f.context, 'context');
    assert.equal(w.postFilter !== undefined, f.pf);
    assert.equal(w.blocks.length, 8);
    assert.equal(w.codebooks.shape.join(','), '16,1024,8');
    const { dim, mlp } = w;

    // Folded layers.
    const finalNorm = [raw('final_norm.weight'), raw('final_norm.bias')];
    checkLayer('head', w.head, raw('head.weight'), raw('head.bias'), [2050, dim], finalNorm, undefined, 1);
    for (const k of [0, 7]) {
      const p = `block${k}`;
      checkLayer(
        `${p}.pw1`,
        w.blocks[k].pw1,
        raw(`${p}.pw1.weight`),
        raw(`${p}.pw1.bias`),
        [mlp, dim],
        [raw(`${p}.norm.weight`), raw(`${p}.norm.bias`)],
        undefined,
        10 + k,
      );
      checkLayer(
        `${p}.pw2`,
        w.blocks[k].pw2,
        raw(`${p}.pw2.weight`),
        raw(`${p}.pw2.bias`),
        [dim, mlp],
        undefined,
        raw(`${p}.gamma`),
        30 + k,
      );
    }

    // The embed conv and the depthwise taps are transposes only.
    const e = raw('embed.weight');
    for (const [tap, i, o] of [[0, 0, 0], [6, 143, dim - 1], [3, 77, 5], [1, 9, dim >> 1]]) {
      assert.equal(w.embed[(tap * 144 + i) * dim + o], e[(o * 144 + i) * 7 + tap], 'embed');
    }
    const dwc = raw('block3.dwconv.weight');
    for (const [c, tap] of [[0, 0], [dim - 1, 6], [dim >> 1, 3]]) {
      assert.equal(w.blocks[3].taps[tap * dim + c], dwc[c * 7 + tap], 'taps');
    }

    const pf = w.postFilter;
    if (!pf) return;
    assert.equal(pf.blocks.length, 4);
    const { dim: pd, mlp: pm } = pf;
    assert.equal(pf.embed.length, 2064 * pd);
    assert.ok(pf.embed.subarray(2050 * pd).every((v) => v === 0), 'padded rows are zero');
    const pe = raw('pf.embed.weight');
    for (const [i, o] of [[0, 0], [2049, pd - 1], [1025, 7]]) {
      assert.equal(pf.embed[i * pd + o], Math.fround(pe[o * 2050 + i]), 'pf embed');
    }
    checkLayer(
      'pf.h_embed',
      pf.hEmbed,
      raw('pf.h_embed.weight'),
      raw('pf.h_embed.bias'),
      [pd, dim],
      finalNorm,
      undefined,
      50,
    );
    // tierBias[q - 1] is row q (not q - 1) of the tier embedding.
    const tiers = raw('pf.tier_emb.weight');
    for (let q = 1; q <= 5; q++) {
      for (const c of [0, 1, pd - 1]) {
        let hb = raw('pf.h_embed.bias')[c];
        for (let i = 0; i < dim; i++) hb += raw('pf.h_embed.weight')[c * dim + i] * finalNorm[1][i];
        const ref = raw('pf.embed.bias')[c] + hb + tiers[q * pd + c];
        assert.ok(Math.abs(pf.tierBias[q - 1][c] - ref) <= 1e-6 * (Math.abs(ref) + 1e-3), `tierBias q${q}`);
      }
    }
    for (const k of [0, 3]) {
      const p = `pf.block${k}`;
      checkLayer(
        `${p}.pw1`,
        pf.blocks[k].pw1,
        raw(`${p}.pw1.weight`),
        raw(`${p}.pw1.bias`),
        [pm, pd],
        [raw(`${p}.norm.weight`), raw(`${p}.norm.bias`)],
        undefined,
        60 + k,
      );
      checkLayer(
        `${p}.pw2`,
        pf.blocks[k].pw2,
        raw(`${p}.pw2.weight`),
        raw(`${p}.pw2.bias`),
        [pd, pm],
        undefined,
        raw(`${p}.gamma`),
        70 + k,
      );
    }
    checkLayer(
      'pf.head',
      pf.head,
      raw('pf.head.weight'),
      raw('pf.head.bias'),
      [1025, pd],
      [raw('pf.final_norm.weight'), raw('pf.final_norm.bias')],
      undefined,
      80,
    );
    assert.equal(pf.zeroBias.length, pd);
  });
}

test('hq weights: rejects a wrong receptive_frames and non-F32 tensors', () => {
  const bytes = bytesOf(files.tiny);
  assert.throws(() => W.loadHqWeights(bytes, { receptive_frames: 41 }), /receptive_frames/);
  const header = JSON.stringify({ x: { dtype: 'F16', shape: [1], data_offsets: [0, 2] } });
  const h = new TextEncoder().encode(header);
  const buf = new Uint8Array(8 + h.length + 2);
  new DataView(buf.buffer).setBigUint64(0, BigInt(h.length), true);
  buf.set(h, 8);
  assert.throws(() => W.parseSafetensors(buf), /F16/);
});
