// Generates synthetic test audio and reference decodes with the Rust CLI, from the case lists in
// tools/cases-encodec.mjs and tools/cases-hq.mjs.
//
// Usage: node tools/make-refs.mjs [--dir <scratch dir>] [--exe <picotone.exe>] [--weights <dir>] [--tables <dir>]
//                                 [--force] [--only a,b] [--samples] [--cases <extra case file>]
//                                 [--timeout-min 120]
// Defaults: $PICOTONE_TEST_DIR (else <os tmp>/picotone-web-test), $PICOTONE_EXE (else
// ../target/release/picotone.exe), ../weights, ../models. The exe is copied to <dir> first, so a rebuild of
// target/ is never blocked by a running test. References are stamped with the encode and decode arguments and
// with the exe, weights and tables (size and mtime); a changed stamp regenerates them.
// Writes <dir>/<case>.pico and the references, plus <dir>/cases.json (the descriptors test-parity.mjs runs).
//
// A case (an object exported by a case file) has:
//   name, model ('encodec-24k' | 'encodec-48k' | 'hq'), rate, channels, seconds, seed   the synthetic input
//   encode: [...]       arguments of `picotone encode` after the model
//   sourceWav           an existing WAV to encode instead of the synthetic input
//   refs: [{ kind: 'final' | 'raw' | <name>, args: [...] }]
//                       one reference per entry: extra `decode` arguments (default: one 'final' with none).
//                       'final' -> <case>.ref.wav, 'raw' -> <case>.raw.wav, other kinds -> <case>.<kind>.wav
//   layer: true         the encode writes a .picol next to the .pico; adds a reference without the layer
//                       (kind 'final-nolayer', `decode --no-layer`)
//   source              an existing .pico (and .picol beside it) to copy instead of encoding: the samples,
//                       made only with --samples
//   starts: [..]        seek positions for the page; a number is a sample, { frac: 0.37 } a fraction of the
//                       length, { fromEnd: 1 } counts back from the end
//   windows: [{ start, seconds }]   decode natively once, cut each window (start as in `starts`) to
//                       <case>@<start>.ref.f32 (planar float32) with a .json sidecar, delete the WAV; one
//                       descriptor per window instead of one for the whole file. A window may say
//                       `sensitive: true` (a spot where native, wasm and GPU disagree): test-parity gates it on
//                       identity with a decode from sample 0 and a lower SNR floor
// A descriptor is { name, pico, ref, layer?, raw?, refs: { kind: url }, starts?: number[], window?: { start, seconds } }.

import { copyFileSync, existsSync, mkdirSync, readFileSync, readSync, openSync, closeSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { join, resolve, dirname } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { DEFAULT_TEST_DIR } from './paths.mjs';
import { withLock } from './lock.mjs';
import { startGuard, timeoutMin } from './run-guard.mjs';

const here = dirname(fileURLToPath(import.meta.url));
const repo = resolve(here, '..', '..');
const args = process.argv.slice(2);
const opt = (name, dflt) => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : dflt;
};
const dir = resolve(opt('--dir', DEFAULT_TEST_DIR));
const exeSrc = resolve(opt('--exe', process.env.PICOTONE_EXE ?? join(repo, 'target', 'release', 'picotone.exe')));
const weights = resolve(opt('--weights', join(repo, 'weights')));
const tables = resolve(opt('--tables', join(repo, 'models')));
const force = args.includes('--force');
const withSamples = args.includes('--samples');
const only = opt('--only', '')
  .split(',')
  .filter(Boolean);
const extraCases = opt('--cases', null);

// Deterministic PRNG.
function rng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

/** Synthetic "music": plucked notes with harmonics, a bass line, hi-hat noise bursts. */
function synth(rate, seconds, channels, seed) {
  const n = Math.round(rate * seconds);
  const out = Array.from({ length: channels }, () => new Float32Array(n));
  const rand = rng(seed);
  const scale = [0, 2, 4, 7, 9, 12, 14, 16];
  const beat = 0.25;
  for (let start = 0; start < seconds; start += beat) {
    const note = scale[Math.floor(rand() * scale.length)];
    const f = 220 * 2 ** (note / 12);
    const pan = rand();
    const amp = 0.15 + 0.1 * rand();
    const s0 = Math.floor(start * rate);
    const len = Math.min(n - s0, Math.floor(rate * 0.6));
    for (let i = 0; i < len; i++) {
      const t = i / rate;
      const env = Math.exp(-t * 6) * Math.min(1, t * 200);
      let v = 0;
      for (let h = 1; h <= 5; h++) v += Math.sin(2 * Math.PI * f * h * t) / (h * h);
      v *= amp * env;
      for (let c = 0; c < channels; c++) out[c][s0 + i] += v * (channels === 1 ? 1 : c === 0 ? 1 - pan : pan) * 1.4;
    }
    // Hi-hat burst on every other beat.
    if (Math.round(start / beat) % 2 === 1) {
      const hl = Math.min(n - s0, Math.floor(rate * 0.05));
      for (let i = 0; i < hl; i++) {
        const v = (rand() * 2 - 1) * 0.08 * Math.exp(-i / (rate * 0.01));
        for (let c = 0; c < channels; c++) out[c][s0 + i] += v;
      }
    }
  }
  for (let i = 0; i < n; i++) {
    const t = i / rate;
    const bass = 0.12 * Math.sin(2 * Math.PI * (55 * (1 + Math.floor(t / 2) % 2 * 0.5)) * t);
    for (let c = 0; c < channels; c++) out[c][i] += bass;
  }
  return out;
}

function writeWav16(path, rate, chans) {
  const C = chans.length;
  const n = chans[0].length;
  const buf = Buffer.alloc(44 + n * C * 2);
  buf.write('RIFF', 0);
  buf.writeUInt32LE(36 + n * C * 2, 4);
  buf.write('WAVEfmt ', 8);
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(C, 22);
  buf.writeUInt32LE(rate, 24);
  buf.writeUInt32LE(rate * C * 2, 28);
  buf.writeUInt16LE(C * 2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36);
  buf.writeUInt32LE(n * C * 2, 40);
  let o = 44;
  for (let i = 0; i < n; i++)
    for (let c = 0; c < C; c++) {
      buf.writeInt16LE(Math.round(Math.max(-1, Math.min(1, chans[c][i])) * 32767), o);
      o += 2;
    }
  writeFileSync(path, buf);
}

/** Header of a float32 WAV the CLI wrote: where the samples start and how many there are. */
function wavInfo(path) {
  const fd = openSync(path, 'r');
  try {
    const head = Buffer.alloc(4096);
    const got = readSync(fd, head, 0, head.length, 0);
    let at = 12;
    let info = null;
    while (at + 8 <= got) {
      const id = head.toString('latin1', at, at + 4);
      const size = head.readUInt32LE(at + 4);
      if (id === 'fmt ') {
        info = { format: head.readUInt16LE(at + 8), channels: head.readUInt16LE(at + 10), rate: head.readUInt32LE(at + 12), bits: head.readUInt16LE(at + 22) };
        if (info.format === 0xfffe) info.format = head.readUInt16LE(at + 32);
      } else if (id === 'data') {
        if (!info || info.format !== 3 || info.bits !== 32) throw new Error(`${path}: not a float32 WAV`);
        return { ...info, dataOffset: at + 8, frames: Math.floor(size / 4 / info.channels) };
      }
      at += 8 + size + (size & 1);
    }
    throw new Error(`${path}: no data chunk in the first 4 KiB`);
  } finally {
    closeSync(fd);
  }
}

/** Cuts `frames` frames from `start` out of a float32 WAV, as planar float32. */
function cutWindow(path, info, start, frames) {
  const fd = openSync(path, 'r');
  try {
    const bytes = Buffer.alloc(frames * info.channels * 4);
    const got = readSync(fd, bytes, 0, bytes.length, info.dataOffset + start * info.channels * 4);
    if (got !== bytes.length) throw new Error(`${path}: short read for the window at ${start}`);
    const inter = new Float32Array(bytes.buffer, bytes.byteOffset, frames * info.channels);
    const planar = new Float32Array(frames * info.channels);
    for (let t = 0; t < frames; t++) for (let c = 0; c < info.channels; c++) planar[c * frames + t] = inter[t * info.channels + c];
    return Buffer.from(planar.buffer);
  } finally {
    closeSync(fd);
  }
}

/** A start given as a sample, { frac } or { fromEnd }, in samples for a file of n samples. */
function resolveStart(s, n) {
  if (typeof s === 'number') return Math.max(0, Math.min(n - 1, Math.floor(s)));
  if (typeof s?.frac === 'number') return Math.max(0, Math.min(n - 1, Math.floor(s.frac * n)));
  if (typeof s?.fromEnd === 'number') return Math.max(0, n - s.fromEnd);
  throw new Error(`bad start ${JSON.stringify(s)}`);
}

const refFile = (name, kind) => `${name}.${kind === 'final' ? 'ref' : kind}.wav`;

const LIMIT_MIN = timeoutMin(120);
await withLock(async () => {
  // The clock starts once the lock is held; the lock records this limit.
  const guard = startGuard({ timeoutMin: LIMIT_MIN });
  mkdirSync(dir, { recursive: true });

  // Run a private copy of the exe so a rebuild of target/ is never blocked by a running test.
  const exe = join(dir, 'picotone.exe');
  if (!existsSync(exe) || statSync(exeSrc).mtimeMs > statSync(exe).mtimeMs || statSync(exeSrc).size !== statSync(exe).size) copyFileSync(exeSrc, exe);
  // The references depend on the exe, the weights and the tables, not only the arguments.
  const inputsStamp = [exeSrc, ...[weights, tables].flatMap((d) => readdirSync(d).filter((f) => /\.(safetensors|ecxm|json)$/.test(f)).sort().map((f) => join(d, f)))]
    .map((p) => `${p}:${statSync(p).size}:${Math.round(statSync(p).mtimeMs)}`)
    .join('|');
  const cli = (a) => execFileSync(exe, ['--weights', weights, '--tables', tables, ...a], { stdio: ['ignore', 'inherit', 'inherit'], timeout: 20 * 60_000 });

  let list = (await import('./cases-encodec.mjs')).cases.concat((await import('./cases-hq.mjs')).cases);
  if (extraCases) list = list.concat((await import(pathToFileURL(resolve(extraCases)).href)).cases);
  list = list.filter((c) => (withSamples || !c.source) && (only.length === 0 || only.some((o) => c.name.includes(o))));

  const descriptors = [];
  for (const c of list) {
    const pico = join(dir, `${c.name}.pico`);
    const picol = join(dir, `${c.name}.picol`);
    const refs = [...(c.refs ?? [{ kind: 'final', args: [] }])];
    if (c.layer) refs.push({ kind: 'final-nolayer', args: ['--no-layer'] });
    const windows = c.windows ?? null;
    const stamp = join(dir, `${c.name}.args`);
    const stampText = JSON.stringify([c.source ?? c.encode, refs, windows, c.layer ?? false, inputsStamp]);
    const stale = force || !existsSync(stamp) || readFileSync(stamp, 'utf8') !== stampText;
    const wavOf = (kind) => join(dir, refFile(c.name, kind));
    const windowsOf = (n) => (windows ?? []).map((w) => ({ start: resolveStart(w.start, n), seconds: w.seconds, ...(w.sensitive ? { sensitive: true } : {}) }));
    const f32Of = (w) => join(dir, `${c.name}@${w.start}.ref.f32`);

    const complete = () => existsSync(pico) && (c.layer ? existsSync(picol) : true) && (windows ? existsSync(join(dir, `${c.name}.len`)) && windowsOf(Number(readFileSync(join(dir, `${c.name}.len`), 'utf8'))).every((w) => existsSync(f32Of(w))) : refs.every((r) => existsSync(wavOf(r.kind))));
    if (stale || !complete()) {
      if (c.source) {
        copyFileSync(resolve(repo, c.source), pico);
        const layerSrc = resolve(repo, c.source).replace(/\.pico$/, '.picol');
        if (c.layer) copyFileSync(layerSrc, picol);
      } else {
        const wav = join(dir, `${c.name}.in.wav`);
        if (c.sourceWav) copyFileSync(c.sourceWav, wav);
        else writeWav16(wav, c.rate, synth(c.rate, c.seconds, c.channels, c.seed));
        cli(['encode', wav, pico, '--model', c.model, ...c.encode]);
        if (c.layer && !existsSync(picol)) throw new Error(`${c.name}: layer: true, but the encode wrote no .picol`);
      }
      for (const r of refs) {
        // Windows are cut from the final reference only.
        if (windows && r.kind !== 'final') continue;
        cli(['decode', pico, wavOf(r.kind), '--float', ...r.args]);
      }
      if (windows) {
        const info = wavInfo(wavOf('final'));
        writeFileSync(join(dir, `${c.name}.len`), String(info.frames));
        for (const w of windowsOf(info.frames)) {
          const frames = Math.min(info.frames - w.start, Math.round(w.seconds * info.rate));
          writeFileSync(f32Of(w), cutWindow(wavOf('final'), info, w.start, frames));
          writeFileSync(`${f32Of(w)}.json`, JSON.stringify({ start: w.start, length: frames, channels: info.channels, sampleRate: info.rate, layout: 'planar-f32' }));
        }
        rmSync(wavOf('final'));
      }
      writeFileSync(stamp, stampText);
      console.log(`made ${c.name}`);
    }

    const url = (file) => `/test-data/${file}`;
    const base = { pico: url(`${c.name}.pico`), ...(c.layer ? { layer: url(`${c.name}.picol`) } : {}) };
    if (windows) {
      const n = Number(readFileSync(join(dir, `${c.name}.len`), 'utf8'));
      for (const w of windowsOf(n)) {
        const f32 = `${c.name}@${w.start}.ref.f32`;
        descriptors.push({ name: `${c.name}@${w.start}`, ...base, ref: url(f32), window: w });
      }
      continue;
    }
    const refUrls = Object.fromEntries(refs.map((r) => [r.kind, url(refFile(c.name, r.kind))]));
    const d = { name: c.name, ...base, ref: refUrls.final, refs: refUrls };
    if (refUrls.raw) d.raw = refUrls.raw;
    if (c.starts?.length) {
      const n = wavInfo(wavOf('final')).frames;
      d.starts = c.starts.map((s) => resolveStart(s, n));
    }
    descriptors.push(d);
  }
  writeFileSync(join(dir, 'cases.json'), JSON.stringify(descriptors, null, 1));
  console.log(`${descriptors.length} reference cases in ${dir}`);
  guard.stop();
}, { timeoutMin: LIMIT_MIN });
