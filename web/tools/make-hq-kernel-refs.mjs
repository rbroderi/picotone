// Reference dumps for tools/test-hq-kernels.mjs: `picotone dev codes` of the HQ samples, then
// `picotone dev hq-head` (the Vocos head's raw output and the post-filter's raw gains) for each window of
// each case, plus each window's codes as raw u16 `[frames][codebooks]` for the page.
//
// Usage: node tools/make-hq-kernel-refs.mjs [--dir <dir>] [--exe <picotone.exe>] [--force]
// Default dir: <test dir>/hq-kernels (tools/paths.mjs). The exe (default ../target/release/picotone.exe) is
// copied to <dir> first, so a rebuild of target/ is never blocked. Everything is stamped with the exe, weights,
// samples and the case list (size and mtime); a changed stamp regenerates it. Writes <dir>/cases.json.
// As a module: `makeHqKernelRefs({ dir, exe, force })` (the caller holds the lock).

import { copyFileSync, existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { DEFAULT_TEST_DIR } from './paths.mjs';
import { withLock } from './lock.mjs';

const here = dirname(fileURLToPath(import.meta.url));
const repo = resolve(here, '..', '..');
export const DEFAULT_KERNEL_DIR = join(DEFAULT_TEST_DIR, 'hq-kernels');

const TINY = join(repo, 'tests', 'data', 'vocos_tiny.safetensors');
const TINY_PF = join(repo, 'tests', 'data', 'vocos_tiny_pf.safetensors');
const TINY_CODES = join(repo, 'tests', 'data', 'vocos_tiny.codes.npy');
// The page fetches this file from /models/ (wasm/www/models), so the reference uses the same one.
const REAL = join(repo, 'wasm', 'www', 'models', 'dac44_vocos.safetensors');
const REAL_URL = '/models/dac44_vocos.safetensors';
const TABLES = join(repo, 'models');
const SAMPLES = { q3: 'ravel_bolero_hq_q3.pico', q9: 'ravel_bolero_hq_q9.pico', q16: 'ravel_bolero_hq_q16.pico' };

/**
 * The cases. An item is one coded channel of a window: `codes` names a code file ('tiny', or '<sample>.<channel>'),
 * `codebooks` the tier (its first columns), `start` the first frame. A case runs its items as one batch.
 */
function caseList() {
  const cases = [];
  const one = (name, weights, codes, codebooks, start, frames, extra = {}) =>
    cases.push({ name, weights, frames, items: [{ codes, codebooks, start }], ...extra });
  for (const q of [16, 9, 4, 1]) one(`tiny_q${q}`, 'tiny', 'tiny', q, 0, 80);
  for (const q of [1, 2, 3, 4, 5, 9]) one(`tiny_pf_q${q}`, 'tiny_pf', 'tiny', q, 0, 80);
  // Shorter than the conv reach.
  for (const q of [3, 9]) one(`tiny_pf_q${q}_7f`, 'tiny_pf', 'tiny', q, 0, 7);
  one('real_q3_c0_0+121', 'real', 'q3.0', 3, 0, 121);
  one('real_q3_c0_1000+240', 'real', 'q3.0', 3, 1000, 240);
  one('real_q9_c1_20000+402', 'real', 'q9.1', 9, 20000, 402);
  one('real_q16_c0_40000+722', 'real', 'q16.0', 16, 40000, 722);
  // Buffer reuse: the first window again, after a longer one.
  one('real_q3_c0_0+121', 'real', 'q3.0', 3, 0, 121, { again: true });
  cases.push({
    name: 'real_q3_stereo_40000+722',
    weights: 'real',
    frames: 722,
    items: [
      { codes: 'q3.0', codebooks: 3, start: 40000 },
      { codes: 'q3.1', codebooks: 3, start: 40000 },
    ],
    timeRuns: 5,
  });
  // Mixed tiers in one batch (as mid/side 9+4): the post-filter on channel 1 only.
  cases.push({
    name: 'real_q9+q4_20000+402',
    weights: 'real',
    frames: 402,
    items: [
      { codes: 'q9.0', codebooks: 9, start: 20000 },
      { codes: 'q9.1', codebooks: 4, start: 20000 },
    ],
  });
  return cases;
}

const stampOf = (path) => {
  const s = statSync(path);
  return `${path}:${s.size}:${s.mtimeMs}`;
};

/** Reads a u16 `[frames, K]` .npy file (C order). */
function readNpy(path) {
  const b = readFileSync(path);
  if (b.toString('latin1', 1, 6) !== 'NUMPY') throw new Error(`${path}: not an .npy file`);
  const major = b[6];
  const hlen = major === 1 ? b.readUInt16LE(8) : b.readUInt32LE(8);
  const hstart = major === 1 ? 10 : 12;
  const header = b.toString('latin1', hstart, hstart + hlen);
  if (!/'descr':\s*'<u2'/.test(header) || /'fortran_order':\s*True/.test(header)) throw new Error(`${path}: not C-order <u2`);
  const shape = /'shape':\s*\((\d+),\s*(\d+)\)/.exec(header);
  if (!shape) throw new Error(`${path}: not two-dimensional`);
  const [frames, columns] = [Number(shape[1]), Number(shape[2])];
  const data = new Uint16Array(b.buffer.slice(b.byteOffset + hstart + hlen, b.byteOffset + b.length));
  if (data.length !== frames * columns) throw new Error(`${path}: ${data.length} values for shape ${frames}x${columns}`);
  return { frames, columns, data };
}

function run(exe, args) {
  const r = spawnSync(exe, args, { encoding: 'utf8', maxBuffer: 1 << 26 });
  if (r.status !== 0) throw new Error(`picotone ${args.join(' ')} failed (${r.status}): ${r.stderr}`);
  return r.stderr;
}

export async function makeHqKernelRefs({ dir = DEFAULT_KERNEL_DIR, exe = join(repo, 'target', 'release', 'picotone.exe'), force = false } = {}) {
  mkdirSync(dir, { recursive: true });
  const cases = caseList();
  const inputs = [exe, TINY, TINY_PF, TINY_CODES, REAL, ...Object.values(SAMPLES).map((s) => join(repo, 'samples', s))];
  const stamp = JSON.stringify({ inputs: inputs.map(stampOf), cases });
  const stampPath = join(dir, 'stamp.json');
  if (!force && existsSync(join(dir, 'cases.json')) && existsSync(stampPath) && readFileSync(stampPath, 'utf8') === stamp) {
    console.log(`hq kernel refs: up to date in ${dir}`);
    return JSON.parse(readFileSync(join(dir, 'cases.json'), 'utf8'));
  }
  const local = join(dir, 'picotone.exe');
  copyFileSync(exe, local);
  console.log(`hq kernel refs: ${stampOf(exe)} -> ${dir}`);
  copyFileSync(TINY, join(dir, 'vocos_tiny.safetensors'));
  copyFileSync(TINY_PF, join(dir, 'vocos_tiny_pf.safetensors'));
  const weights = {
    tiny: { path: TINY, url: '/test-data/vocos_tiny.safetensors' },
    tiny_pf: { path: TINY_PF, url: '/test-data/vocos_tiny_pf.safetensors' },
    real: { path: REAL, url: REAL_URL },
  };
  const codeFiles = { tiny: readNpy(TINY_CODES) };
  for (const [key, sample] of Object.entries(SAMPLES)) {
    const t0 = Date.now();
    run(local, ['dev', 'codes', '--tables', TABLES, join(repo, 'samples', sample), join(dir, `${key}.npy`)]);
    for (const c of [0, 1]) codeFiles[`${key}.${c}`] = readNpy(join(dir, `${key}.${c}.npy`));
    console.log(`  dev codes ${sample}: ${((Date.now() - t0) / 1000).toFixed(1)} s`);
  }
  const descriptors = [];
  for (const c of cases) {
    const items = c.items.map((it, ch) => {
      const base = `${c.name.replace(/[^\w.+-]/g, '_')}.${ch}`;
      const src = codeFiles[it.codes];
      if (it.start + c.frames > src.frames || it.codebooks > src.columns) throw new Error(`${c.name}: the codes are too short`);
      // The page's codes: [frames][codebooks] of the window.
      const cut = new Uint16Array(c.frames * it.codebooks);
      for (let f = 0; f < c.frames; f++) {
        for (let q = 0; q < it.codebooks; q++) cut[f * it.codebooks + q] = src.data[(it.start + f) * src.columns + q];
      }
      writeFileSync(join(dir, `${base}.u16`), new Uint8Array(cut.buffer));
      const npy = it.codes === 'tiny' ? TINY_CODES : join(dir, `${it.codes}.npy`);
      const ref = join(dir, `${base}.f32`);
      if (!c.again) {
        const args = ['dev', 'hq-head', '--decoder', weights[c.weights].path, '--codes', npy, '--codebooks', String(it.codebooks), '--start', String(it.start), '--frames', String(c.frames), ref];
        const line = run(local, args).trim().split(/\r?\n/).pop();
        const info = JSON.parse(line);
        if (info.frames !== c.frames || info.bins !== 1025) throw new Error(`${c.name}: hq-head said ${line}`);
        writeFileSync(`${ref}.json`, JSON.stringify(info));
      }
      const info = JSON.parse(readFileSync(`${ref}.json`, 'utf8'));
      return { codes: `/test-data/${base}.u16`, codebooks: it.codebooks, ref: `/test-data/${base}.f32`, gains: info.gains };
    });
    descriptors.push({
      name: c.name,
      weights: weights[c.weights].url,
      frames: c.frames,
      items,
      ...(c.again ? { again: true } : {}),
      ...(c.timeRuns ? { timeRuns: c.timeRuns } : {}),
    });
  }
  writeFileSync(join(dir, 'cases.json'), JSON.stringify(descriptors, null, 1));
  writeFileSync(stampPath, stamp);
  console.log(`hq kernel refs: ${descriptors.length} cases`);
  return descriptors;
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const args = process.argv.slice(2);
  const opt = (name, dflt) => {
    const i = args.indexOf(name);
    return i >= 0 ? args[i + 1] : dflt;
  };
  await withLock(() =>
    makeHqKernelRefs({
      dir: resolve(opt('--dir', DEFAULT_KERNEL_DIR)),
      exe: resolve(opt('--exe', join(repo, 'target', 'release', 'picotone.exe'))),
      force: args.includes('--force'),
    }),
  );
}
