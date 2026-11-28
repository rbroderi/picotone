// End-to-end test: synthetic audio -> native encode -> native float reference
// decode -> browser decode with every WebAssembly build in headless Chrome ->
// parity (SNR) and speed report.
//
//   node test/run.mjs [--quick] [--keep-refs] [--only name,name] [--timeout-min 30] [--variant webgpu]
//
// Without --variant it runs the three WebAssembly variants (threaded, single, single plain SIMD) and writes
// results.json. `--variant webgpu` runs the WebGPU backend (gpu-worker.js; build it with `node web/tools/build.mjs`)
// in Chrome with the GPU flags: every case and the seeks at >= 96 dB, the speed and first-chunk gates of the
// WebGPU plan, play() underruns, a cancel test and a main-thread long-task check; it writes report-webgpu.json.
// `--variant auto` tests backend 'auto' with faults the GPU worker injects: no adapter (falls back to wasm),
// and the device destroyed after 3 chunks (the decodes continue on wasm); it writes report-auto.json.
// `--variant <label>` with any other label runs that one variant.
//
// Env: PICOTONE_TEST_DIR (scratch; default <tmp>/picotone-wasm-test),
//      PICOTONE_EXE (default ../target/release/picotone.exe),
//      PICOTONE_TEST_THREADS (threaded build pool size; default 0 = hardwareConcurrency),
//      CHROME (default C:\Program Files\Google\Chrome\Application\chrome.exe).
// Exit code 1 when any case falls below its gate (100 dB SNR for WebAssembly, 96 dB for WebGPU) or fails.

import { spawn, spawnSync } from "node:child_process";
import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import puppeteer from "puppeteer-core";
import { holdLock } from "../../web/tools/lock.mjs";
import { CaseTimeout, closePage, startGuard, timeoutMin } from "../../web/tools/run-guard.mjs";

const here = dirname(fileURLToPath(import.meta.url));
const wasmDir = resolve(here, "..");
const repo = resolve(wasmDir, "..");
const quick = process.argv.includes("--quick");
const onlyAt = process.argv.indexOf("--only");
const only = onlyAt >= 0 ? (process.argv[onlyAt + 1] ?? "").split(",") : null;
const variantAt = process.argv.indexOf("--variant");
const variantArg = variantAt >= 0 ? (process.argv[variantAt + 1] ?? "") : null;
const dir = process.env.PICOTONE_TEST_DIR ?? join(tmpdir(), "picotone-wasm-test");
const exeSrc = process.env.PICOTONE_EXE ?? join(repo, "target", "release", "picotone.exe");
const chrome = process.env.CHROME ?? "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const MIN_SNR_DB = 100;
/** WebGPU gate (HQ and EnCodec alike: every EnCodec baseline f32 case measured >= 100 dB). */
const GPU_MIN_SNR_DB = 96;
const THREADS = Number(process.env.PICOTONE_TEST_THREADS ?? 0);

// The whole run holds the lock (web/tools/lock.mjs; it is released when the process exits), stops after
// --timeout-min (default 30; exit 3), and gives each browser case 300 s.
// The limit defaults to the enclosing lock.mjs command's; its clock starts once the lock is held.
await holdLock({ label: "wasm/test/run.mjs", timeoutMin: timeoutMin(30) });
const guard = startGuard({ timeoutMin: timeoutMin(30) });

mkdirSync(dir, { recursive: true });

// ---------- synthetic audio ----------

function rng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 2 ** 32;
  };
}

function writeWav16(path, rate, channels) {
  const n = channels[0].length;
  const c = channels.length;
  const buf = Buffer.alloc(44 + n * c * 2);
  buf.write("RIFF", 0);
  buf.writeUInt32LE(36 + n * c * 2, 4);
  buf.write("WAVEfmt ", 8);
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(c, 22);
  buf.writeUInt32LE(rate, 24);
  buf.writeUInt32LE(rate * c * 2, 28);
  buf.writeUInt16LE(c * 2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write("data", 36);
  buf.writeUInt32LE(n * c * 2, 40);
  let at = 44;
  for (let t = 0; t < n; t++) {
    for (let ch = 0; ch < c; ch++) {
      const v = Math.max(-1, Math.min(1, channels[ch][t]));
      buf.writeInt16LE(Math.round(v * 32767), at);
      at += 2;
    }
  }
  writeFileSync(path, buf);
}

/** Music-like stereo: chord stabs with harmonics, kick and hi-hat, panned. */
function music(rate, seconds, seed) {
  const n = Math.round(rate * seconds);
  const L = new Float32Array(n);
  const R = new Float32Array(n);
  const rand = rng(seed);
  const roots = [110, 146.83, 164.81, 130.81];
  const beat = 0.5;
  for (let b = 0; b * beat < seconds; b++) {
    const t0 = Math.round(b * beat * rate);
    const root = roots[Math.floor(b / 4) % roots.length];
    const chord = [1, 1.25, 1.5, 2].map((r) => root * r);
    const pan = 0.5 + 0.4 * Math.sin(b * 0.7);
    const len = Math.min(n - t0, Math.round(rate * 0.9));
    for (let i = 0; i < len; i++) {
      const t = i / rate;
      const env = Math.exp(-3 * t) * Math.min(1, t * 200);
      let v = 0;
      for (const f of chord) for (let h = 1; h <= 4; h++) v += Math.sin(2 * Math.PI * f * h * t) / (h * h);
      v *= 0.06 * env;
      L[t0 + i] += v * (1 - pan);
      R[t0 + i] += v * pan;
    }
    // kick on every other beat, hat on every beat
    if (b % 2 === 0) {
      for (let i = 0; i < Math.min(n - t0, rate * 0.25); i++) {
        const t = i / rate;
        const v = 0.35 * Math.sin(2 * Math.PI * (50 + 100 * Math.exp(-30 * t)) * t) * Math.exp(-12 * t);
        L[t0 + i] += v;
        R[t0 + i] += v;
      }
    }
    const h0 = t0 + Math.round(rate * beat * 0.5);
    let prev = 0;
    for (let i = 0; i < Math.min(n - h0, rate * 0.06); i++) {
      const white = rand() * 2 - 1;
      const v = (white - prev) * 0.08 * Math.exp((-60 * i) / rate);
      prev = white;
      L[h0 + i] += v * 0.7;
      R[h0 + i] += v;
    }
  }
  return [L, R];
}

/** Mono effect-like signal: sweep, tones and a noise burst. */
function effect(rate, seconds, seed) {
  const n = Math.round(rate * seconds);
  const x = new Float32Array(n);
  const rand = rng(seed);
  let phase = 0;
  for (let i = 0; i < n; i++) {
    const t = i / rate;
    const f = 200 + 1800 * (t / seconds);
    phase += (2 * Math.PI * f) / rate;
    x[i] = 0.3 * Math.sin(phase) * Math.min(1, t * 50) + 0.1 * Math.sin(2 * Math.PI * 440 * t);
    if (t > seconds * 0.6 && t < seconds * 0.7) x[i] += 0.2 * (rand() * 2 - 1);
  }
  return [x];
}

/** A seamless stereo loop: every component has a whole number of cycles. */
function loop(rate, seconds) {
  const n = Math.round(rate * seconds);
  const L = new Float32Array(n);
  const R = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / rate;
    const am = 0.6 + 0.4 * Math.sin((2 * Math.PI * 2 * t) / seconds);
    L[i] = am * (0.25 * Math.sin(2 * Math.PI * 110 * t) + 0.1 * Math.sin(2 * Math.PI * 330 * t));
    R[i] = am * (0.25 * Math.sin(2 * Math.PI * 165 * t) + 0.1 * Math.sin(2 * Math.PI * 440 * t));
  }
  return [L, R];
}

// The listening clips (120 s, 48 kHz stereo) from PICOTONE_LISTEN_DIR, when set (full runs only).
const listenDir = process.env.PICOTONE_LISTEN_DIR ?? null;
const listenCases =
  listenDir === null
    ? []
    : ["orchestral", "ambient-electronic"]
        .map((clip) => ({ clip, src: join(listenDir, `${clip}-0-original.wav`) }))
        .filter(({ src }) => existsSync(src))
        .map(({ clip, src }) => ({ name: `${clip}_music12`, mode: "stereo", rate: 48000, src, args: ["--preset", "music12"] }));

const B6 = ["-b", "6"];
const SEEK_CASES = [
  "mono_6s",
  "stereo_8s_music24",
  "stereo_8s_music6",
  "stereo_8s_edge",
  "stereo_music_6s_gapless",
  "hq_lr_q5_4s",
  "hq_ms_q9_streamed",
  "hq_ps_q3_4s",
];
const HQ = "hq";
const CASES = [
  { name: "mono_sfx_1s", mode: "mono", rate: 24000, make: () => effect(24000, 1.2, 7) },
  { name: "mono_6s_streamed", mode: "mono", rate: 24000, make: () => effect(24000, 6, 11), args: [...["-b", "6"], "--no-length", "--page-length", "30"] },
  { name: "mono_6s", mode: "mono", rate: 24000, make: () => effect(24000, 6, 3) },
  { name: "stereo_8s", mode: "stereo", rate: 48000, make: () => music(48000, 8, 1) },
  // Configurable stride and cross-fade.
  { name: "stereo_8s_music24", mode: "stereo", rate: 48000, make: () => music(48000, 8, 1), args: ["--preset", "music24", "--beam", "1"] },
  { name: "stereo_8s_music12", mode: "stereo", rate: 48000, make: () => music(48000, 8, 5), args: ["--preset", "music12", "--beam", "1"] },
  { name: "stereo_8s_music6", mode: "stereo", rate: 48000, make: () => music(48000, 8, 6), args: ["--preset", "music6", "--beam", "1"] },
  { name: "stereo_8s_edge", mode: "stereo", rate: 48000, make: () => music(48000, 8, 9), args: ["--codebooks", "4", "--stride", "46560", "--crossfade", "edge"] },
  // A plain whole-file loop clicks a little at the seam; --loop (pre-skip, end trim, loop flag) must not.
  // The music presets write 1, 2 or 4 segments per page; mono_6s_streamed has no length in its header.
  { name: "stereo_loop_4s", mode: "stereo", rate: 48000, make: () => loop(48000, 4), seam: true },
  { name: "stereo_loop_4s_gapless", mode: "stereo", rate: 48000, make: () => loop(48000, 4), args: [...B6, "--loop"], seam: true, maxSeamRatio: 3 },
  { name: "stereo_music_6s_gapless", mode: "stereo", rate: 48000, make: () => music(48000, 6, 8), args: ["--preset", "music6", "--beam", "1", "--loop"], seam: true, maxSeamRatio: 3 },
  { name: "mono_loop_3s_gapless", mode: "mono", rate: 24000, make: () => [loop(24000, 3)[0]], args: [...B6, "--loop"], seam: true, maxSeamRatio: 3 },
  // HQ (DAC 44.1 kHz codes, the Vocos decoder): every layout, several codebook counts.
  { name: "hq_mono_q9_3s", model: HQ, rate: 44100, make: () => effect(44100, 3, 21), args: ["--codebooks", "9", "--channel-format", "mono"] },
  { name: "hq_lr_q5_4s", model: HQ, rate: 44100, make: () => music(44100, 4, 31), args: ["--codebooks", "5", "--stereo", "lr"] },
  {
    name: "hq_ms_q9_streamed",
    model: HQ,
    rate: 44100,
    make: () => music(44100, 4, 32),
    args: ["--codebooks", "9", "--side-codebooks", "4", "--stereo", "ms", "--no-length", "--page-length", "30"],
  },
  { name: "hq_ps_q3_4s", model: HQ, rate: 44100, make: () => music(44100, 4, 33), args: ["--codebooks", "3", "--stereo", "parametric"] },
  { name: "hq_ps10_q1_3s", model: HQ, rate: 44100, make: () => music(44100, 3, 34), args: ["--codebooks", "1", "--stereo", "parametric", "--ps-bands", "10", "--ps-frames", "4"] },
  { name: "hq_loop_q6_3s", model: HQ, rate: 44100, make: () => loop(44100, 3), args: ["--codebooks", "6", "--stereo", "lr", "--loop"], seam: true },
  ...(quick
    ? []
    : [
        // Speed: 30 s of stereo at q5 and q9.
        { name: "hq_stereo_q5_30s", model: HQ, rate: 44100, make: () => music(44100, 30, 35), args: ["--codebooks", "5", "--stereo", "lr"] },
        { name: "hq_stereo_q9_30s", model: HQ, rate: 44100, make: () => music(44100, 30, 35), args: ["--codebooks", "9", "--stereo", "lr"] },
        // One coded channel of the above, for the one-worker-per-channel measurement.
        { name: "hq_mono_q9_30s", model: HQ, rate: 44100, make: () => [music(44100, 30, 35)[0]], args: ["--codebooks", "9", "--channel-format", "mono"] },
        { name: "mono_music_75s", mode: "mono", rate: 24000, make: () => [music(24000, 75, 4)[0]] },
        { name: "stereo_music_75s", mode: "stereo", rate: 48000, make: () => music(48000, 75, 2) },
        ...listenCases,
      ]),
].filter((c) => only === null || only.includes(c.name));
// Cases only --variant auto uses: a file with its enhancement layer (the encode writes <name>.picol; the
// native reference decodes with it).
const AUTO_CASES = [
  { name: "hq_layered_q3_16_6s", model: HQ, rate: 44100, make: () => music(44100, 6, 44), args: ["--codebooks", "3", "--layer-codebooks", "16"], layer: true },
].filter((c) => only === null || only.includes(c.name));

// ---------- native references ----------

// Run a private copy of the exe so a rebuild of target/ is never blocked by a lock.
const exe = join(dir, "picotone.exe");
if (!existsSync(exe) || statSync(exeSrc).mtimeMs > statSync(exe).mtimeMs) copyFileSync(exeSrc, exe);
const weights = join(repo, "weights");
// Size and modification time of the exe and of every weights and table file, so that new weights or a new
// build regenerate the native references (they were once kept from a random-init stand-in decoder).
const inputsStamp = [exeSrc, ...[weights, join(repo, "models")].flatMap((d) =>
  readdirSync(d).filter((f) => /\.(safetensors|ecxm|json)$/.test(f)).sort().map((f) => join(d, f)))]
  .map((p) => `${p}:${statSync(p).size}:${Math.round(statSync(p).mtimeMs)}`)
  .join("|");

function run(args) {
  const r = spawnSync(exe, ["--weights", weights, ...args], { encoding: "utf8", timeout: 20 * 60_000 });
  if (r.status !== 0) throw new Error(`picotone ${args.join(" ")} failed:\n${r.stderr}`);
  return r.stderr;
}

for (const c of [...CASES, ...AUTO_CASES]) {
  const wav = join(dir, `${c.name}.wav`);
  const pico = join(dir, `${c.name}.pico`);
  const ref = join(dir, `${c.name}.ref.wav`);
  const stamp = join(dir, `${c.name}.args`);
  const args = c.args ?? B6;
  // The references depend on the exe, the weights and the tables too, not only the arguments.
  const stampText = [...args, inputsStamp].join(" ");
  const stale = !existsSync(stamp) || readFileSync(stamp, "utf8") !== stampText;
  if (stale || !existsSync(ref) || !existsSync(pico) || process.argv.includes("--fresh")) {
    if (c.src) copyFileSync(c.src, wav);
    else writeWav16(wav, c.rate, c.make());
    run(["encode", wav, pico, "--model", c.model ?? (c.mode === "mono" ? "encodec-24k" : "encodec-48k"), ...args]);
    writeFileSync(stamp, stampText);
    run(["decode", pico, ref, "--float"]);
    console.log(`made ${c.name}: ${statSync(pico).size} bytes .pico`);
  }
}

// Native speed for comparison (single thread and all threads).
const nativeSpeed = {};
const NATIVE_TIMED = ["stereo_8s", "mono_6s", "hq_stereo_q5_30s", "hq_stereo_q9_30s"];
for (const c of CASES.filter((k) => NATIVE_TIMED.includes(k.name))) {
  for (const threads of [1, 0]) {
    const args = threads ? ["--threads", "1"] : [];
    const t0 = performance.now();
    const r = spawnSync(exe, ["--weights", weights, ...args, "decode", join(dir, `${c.name}.pico`), join(dir, "native-tmp.wav")], { timeout: 20 * 60_000 });
    if (r.status !== 0) throw new Error(`native decode failed`);
    const secs = (performance.now() - t0) / 1000;
    nativeSpeed[`${c.name}/${threads ? 1 : "all"}`] = secs;
  }
}

// ---------- browser ----------

function startServer(extraArgs) {
  return new Promise((resolveServer, reject) => {
    const child = spawn(process.execPath, [join(wasmDir, "serve.mjs"), "--port", "0", "--extra", dir, ...extraArgs], {
      stdio: ["ignore", "pipe", "inherit"],
    });
    child.stdout.on("data", (data) => {
      const m = /http:\/\/[^ ]+:(\d+)\//.exec(String(data));
      if (m) resolveServer({ child, url: `http://127.0.0.1:${m[1]}/` });
    });
    child.on("exit", (code) => reject(new Error(`server exited ${code}`)));
  });
}

const BROWSER_ARGS = ["--autoplay-policy=no-user-gesture-required", "--no-first-run", "--mute-audio"];
// The flags the WebGPU parity test uses (web/tools/test-parity.mjs): a hardware adapter in headless Chrome.
const GPU_ARGS = ["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--disable-gpu-sandbox", "--ignore-gpu-blocklist"];
const browsers = new Map();
async function browserFor(gpu) {
  let b = browsers.get(gpu);
  if (b === undefined) {
    b = await puppeteer.launch({
      executablePath: chrome,
      headless: true,
      args: gpu ? [...BROWSER_ARGS, ...GPU_ARGS] : BROWSER_ARGS,
      protocolTimeout: 600_000,
    });
    browsers.set(gpu, b);
    guard.onAbort(() => b.close());
  }
  return b;
}

const VARIANTS = [
  { label: "threaded", serverArgs: [], build: "auto", relaxed: true, expect: "threaded" },
  { label: "single", serverArgs: ["--no-isolation"], build: "auto", relaxed: true, expect: "single" },
  { label: "single, plain SIMD", serverArgs: ["--no-isolation"], build: "auto", relaxed: false, expect: "single" },
  { label: "webgpu", serverArgs: [], build: "auto", relaxed: true, expect: "single", backend: "webgpu", gpu: true, minSnr: GPU_MIN_SNR_DB },
  // backend 'auto' and the failover after a device loss, with injected faults (autoChecks below).
  { label: "auto", serverArgs: [], build: "auto", relaxed: true, backend: "auto", gpu: true, auto: true, minSnr: GPU_MIN_SNR_DB },
];
const variants = variantArg === null ? VARIANTS.filter((v) => v.backend === undefined) : VARIANTS.filter((v) => v.label === variantArg);
if (variants.length === 0) throw new Error(`no variant ${variantArg}; known: ${VARIANTS.map((v) => v.label).join(", ")}`);

// The speed and first-chunk gates of the WebGPU backend (warm, through the worker). EnCodec gates compare with
// the T0 baselines of the WebGPU engine on the main thread (web/tools/test-parity.mjs, f32, warm): speed not
// more than 15% lower, first chunk not more than 15% later, first chunk after a seek to 37% within 1.5x.
const GPU_GATES = [
  { name: "hq_stereo_q9_30s", minSpeed: 15, maxFirstMs: 250, maxSeekFirstMs: 250 },
  { name: "hq_stereo_q5_30s", minSpeed: 12, maxFirstMs: 300, maxSeekFirstMs: 500 },
  // Baseline stereo48_75s_6k: 39.4x, first audio 93 ms.
  { name: "stereo_music_75s", minSpeed: 0.85 * 39.4, maxFirstMs: 1.15 * 93, maxSeekFirstMs: 1.5 * 93, baseline: "stereo48_75s_6k" },
  // Baseline mono24_60s_6k: 42.3x, first audio 151 ms.
  { name: "mono_music_75s", minSpeed: 0.85 * 42.3, maxFirstMs: 1.15 * 151, baseline: "mono24_60s_6k" },
];
const UNDERRUN_FREE = ["hq_stereo_q5_30s", "hq_stereo_q9_30s"];
const CANCEL_FILES = ["hq_stereo_q9_30s", "stereo_8s_music12", "hq_lr_q5_4s", "mono_6s"];
// Chunk messages the worker may post for a cancelled decode after it has handled the cancel (its test-only
// `cancelHandled` reply). Messages it posted before it saw the cancel can still arrive after the cancel was
// sent; they are counted and printed, not gated.
const MAX_POSTED_AFTER_CANCEL = 0;
// Two decodes at once on one model: B starts while A (a long file) runs. B's first chunk must come within
// about two of A's windows (A's chunk messages in between), and both must match their references.
const OVERLAP_PAIRS = [
  ["hq_stereo_q9_30s", "hq_lr_q5_4s"],
  ["stereo_music_75s", "stereo_8s_music12"],
  ["mono_music_75s", "mono_6s"],
];
const MAX_A_CHUNKS_BEFORE_B = 3;
// Starts of the helpers-on/off identity check (under 1: a fraction of the file; clamped to its last sample).
const HELPER_STARTS = [0, 2426, 0.37, 0.81, 97466];
// Runs of each side of the startup check (helpers on and off, alternating).
const HELPER_STARTUP_RUNS = 4;
// Files of the damaged-page check (a page at 90% of the file damaged).
const HELPER_DAMAGED = ["hq_stereo_q9_30s", "hq_mono_q9_30s", "hq_ms_q9_streamed", "hq_ps_q3_4s"];

// 'auto': the device is destroyed after this many chunk messages, on these files (one decoder each).
const LOSS_AFTER_CHUNKS = 3;
// The GPU EnCodec engine sends mono_6s in 3 chunks, so a loss after 3 would come after its last sample;
// it is lost after 2 (the loss after the last chunk is checked by the tail case below).
const LOSS_FILES = [
  ["hq_stereo_q9_30s", LOSS_AFTER_CHUNKS],
  ["hq_stereo_q5_30s", LOSS_AFTER_CHUNKS],
  ["stereo_8s_music12", LOSS_AFTER_CHUNKS],
  ["mono_6s", 2],
  // A seek (HQ and EnCodec), a layered decode, and play() with loop: true.
  ["hq_stereo_q9_30s", LOSS_AFTER_CHUNKS, { fraction: 0.37 }],
  ["stereo_music_75s", LOSS_AFTER_CHUNKS, { fraction: 0.37 }],
  ["hq_layered_q3_16_6s", 2, { layer: true }],
  ["stereo_music_6s_gapless", 2, { loop: true }],
  ["hq_stereo_q9_30s", LOSS_AFTER_CHUNKS, { loop: true }],
];
// Decoded on WebAssembly at >= 100 dB after init found no adapter.
const NO_ADAPTER_FILES = ["mono_6s", "stereo_8s_music12", "hq_lr_q5_4s"];
// Two decodes running at the loss (different models, so both are reloaded on WebAssembly).
const LOSS_PAIR = ["hq_stereo_q9_30s", "stereo_8s_music12"];

const results = [];
const gpuReport = { gates: [], cancel: null, overlap: [], longTasks: null, underruns: [], helpers: null };
const autoReport = { noFault: null, noAdapter: null, failover: [], pair: null, webgpu: null, cancelSwitch: null };
let failed = false;
try {
  for (const variant of variants) {
    const browser = await browserFor(variant.gpu === true);
    const minSnr = variant.minSnr ?? MIN_SNR_DB;
    const server = await startServer(variant.serverArgs);
    guard.onAbort(() => server.child.kill());
    let page = null;
    try {
      page = await browser.newPage();
      page.on("console", (msg) => {
        if (msg.type() === "error" || msg.type() === "warn") console.log(`  [page ${msg.type()}] ${msg.text()}`);
      });
      page.on("pageerror", (e) => console.log(`  [page error] ${e.message}`));
      await page.goto(`${server.url}test.html`);
      await page.waitForFunction("window.picotoneReady === true", { timeout: 30_000 });
      if (variant.auto === true) {
        await autoChecks(page, variant);
        continue;
      }
      const env = await guard.withCaseTimeout(
        page.evaluate(
          (b, relaxed, threads, backend) => window.picotoneTest.init(b, threads, relaxed, backend),
          variant.build,
          variant.relaxed,
          THREADS,
          variant.backend ?? "wasm",
        ),
        `${variant.label}: init`,
      );
      console.log(`\n== ${variant.label}: ${env.build.backend} ${env.build.kind} (${env.build.threads} threads); ${env.build.reason}`);
      if (env.build.backend !== (variant.backend ?? "wasm")) {
        failed = true;
        console.log(`   FAIL: expected the ${variant.backend ?? "wasm"} backend`);
      }
      console.log(`   isSecureContext=${env.isSecureContext} crossOriginIsolated=${env.crossOriginIsolated} hardwareConcurrency=${env.hardwareConcurrency}`);
      if (env.build.kind !== variant.expect) {
        failed = true;
        console.log(`   FAIL: expected the ${variant.expect} build`);
      }
      // Chrome has relaxed SIMD, so the single-threaded build must be that variant when allowed.
      if (variant.backend === undefined && env.build.relaxedSimd !== (variant.expect === "single" && variant.relaxed)) {
        failed = true;
        console.log(`   FAIL: relaxed SIMD is ${env.build.relaxedSimd}`);
      }
      for (const c of CASES) {
        const r = await guard.withCaseTimeout(
          page.evaluate((name, seamCheck) => window.picotoneTest.runCase(name, { stream: true, seamCheck }), c.name, c.seam === true),
          `${variant.label}: ${c.name}`,
        );
        r.label = c.name;
        r.variant = variant.label;
        r.build = env.build.kind;
        r.relaxedSimd = env.build.relaxedSimd;
        r.threads = env.build.threads;
        results.push(r);
        // Infinity (bit-exact) arrives as null through page.evaluate.
        const ok = r.parity.snrDb === null || r.parity.snrDb >= minSnr;
        if (!ok) failed = true;
        if (variant.gpu === true && UNDERRUN_FREE.includes(c.name)) {
          gpuReport.underruns.push({ name: c.name, underruns: r.underruns, startedMs: r.startedMs });
          if (r.underruns !== 0) {
            failed = true;
            console.log(`   FAIL ${c.name}: ${r.underruns} underruns in play()`);
          }
        }
        console.log(
          `   ${c.name.padEnd(18)} ${r.seconds.toFixed(1).padStart(5)} s  ` +
            `decode ${(r.stats.decodeMs / 1000).toFixed(2).padStart(6)} s = ${r.stats.speed.toFixed(2).padStart(5)}x  ` +
            `first audio ${r.startedMs.toFixed(0).padStart(5)} ms (chunk ${r.stats.firstChunkMs.toFixed(0)} ms)  underruns ${r.underruns}  chunks ${r.chunks}  ` +
            `SNR ${r.parity.snrDb === null ? "inf" : r.parity.snrDb.toFixed(1)} dB  max|d| ${r.parity.maxAbsDiff.toExponential(2)}  ` +
            `exact ${(100 * r.parity.exactFraction).toFixed(1)}%  mem ${(r.stats.memoryBytes / 2 ** 20).toFixed(0)} MiB  ` +
            `cx2 ${r.stats.cx2Ms.toFixed(0)} ms  net ${r.stats.networkMs.toFixed(0)} ms  ` +
            `${ok ? "ok" : "FAIL"}`,
        );
        if (r.seam) {
          const s = r.seam.decoded;
          // A gapless loop's wrap-around step must look like any other step.
          const seamOk = c.maxSeamRatio === undefined || s.jump <= c.maxSeamRatio * s.p999Step;
          if (!seamOk) failed = true;
          console.log(
            `     loop seam (whole file): jump ${s.jump.toExponential(2)} ` +
              `vs median step ${s.medianStep.toExponential(2)}, 99.9th pct step ${s.p999Step.toExponential(2)}` +
              `${c.maxSeamRatio === undefined ? "" : seamOk ? "  ok" : "  FAIL"}`,
          );
        }
      }
      // Seeks: decoding from a later sample must give the same samples as the whole decode.
      const seekCases = variant.gpu === true ? [...SEEK_CASES, "hq_stereo_q5_30s", "hq_stereo_q9_30s"] : SEEK_CASES;
      for (const c of CASES.filter((k) => seekCases.includes(k.name))) {
        for (const fraction of [0.37, 0.81]) {
          const r = await guard.withCaseTimeout(
            page.evaluate(
              (name, f) =>
                fetch(`/test-data/${name}.pico`)
                  .then((res) => res.arrayBuffer())
                  .then((b) => window.picotoneTest.runCase(name, { stream: false, startSample: Math.floor(f * window.picotoneInfo(b)) })),
              c.name,
              fraction,
            ),
            `${variant.label}: seek ${c.name} ${fraction}`,
          );
          const ok = r.parity.snrDb === null || r.parity.snrDb >= minSnr;
          if (!ok) failed = true;
          r.label = `seek ${c.name} ${fraction}`;
          r.variant = variant.label;
          results.push(r);
          console.log(
            `   seek ${c.name} from sample ${r.startSample}: SNR ${r.parity.snrDb === null ? "inf" : r.parity.snrDb.toFixed(1)} dB  ` +
              `exact ${(100 * r.parity.exactFraction).toFixed(1)}%  first chunk ${r.stats.firstChunkMs.toFixed(0)} ms  ${ok ? "ok" : "FAIL"}`,
          );
        }
      }
      // One single-threaded worker per coded channel: n workers decoding a mono file at once.
      for (const c of CASES.filter((k) => k.name === "hq_mono_q9_30s")) {
        if (quick || env.build.kind !== "single" || !env.build.relaxedSimd) break;
        for (const workers of [1, 2]) {
          const r = await guard.withCaseTimeout(page.evaluate((name, n) => window.picotoneConcurrent(name, n), c.name, workers), `${variant.label}: ${workers} workers`);
          const channelSeconds = r.seconds * workers;
          console.log(
            `   ${workers} worker(s) x ${c.name} at once: ${(r.wallMs / 1000).toFixed(2)} s wall = ` +
              `${(channelSeconds / (r.wallMs / 1000)).toFixed(2)} channel-seconds/s ` +
              `(cx2 ${r.stats.map((s) => s.cx2Ms.toFixed(0)).join("/")} ms, net ${r.stats.map((s) => s.networkMs.toFixed(0)).join("/")} ms)`,
          );
          results.push({ label: `${c.name}_workers_${workers}`, concurrent: r });
        }
      }
      if (variant.gpu === true) await gpuChecks(page, variant);
      console.log(`   model load: ${results.filter((r) => r.variant === variant.label && r.modelLoadMs !== undefined).map((r) => `${r.model} ${r.modelLoadMs.toFixed(0)} ms`).filter((v, i, a) => a.indexOf(v) === i).join(", ")}`);
    } catch (e) {
      if (!(e instanceof CaseTimeout)) throw e;
      // A hung case: its page is closed below, and the rest of this variant is skipped.
      failed = true;
      console.log(`   FAIL ${e.message}`);
    } finally {
      if (page) await closePage(page, browser);
      server.child.kill();
    }
  }
} finally {
  for (const b of browsers.values()) await b.close().catch(() => {});
}
guard.stop();

/** The WebGPU backend's speed and first-chunk gates, the cancel test and the long-task check. */
async function gpuChecks(page, variant) {
  const names = new Set(CASES.map((c) => c.name));
  console.log("   gates (warm, through the worker):");
  for (const g of GPU_GATES.filter((x) => names.has(x.name))) {
    // Warm: every case has run once already; this decode is timed again, whole and from 37%.
    const whole = await guard.withCaseTimeout(
      page.evaluate((name) => window.picotoneTest.runCase(name, { stream: false }), g.name),
      `${variant.label}: gate ${g.name}`,
    );
    const seek =
      g.maxSeekFirstMs === undefined
        ? null
        : await guard.withCaseTimeout(
            page.evaluate(
              (name) =>
                fetch(`/test-data/${name}.pico`)
                  .then((res) => res.arrayBuffer())
                  .then((b) => window.picotoneTest.runCase(name, { stream: false, startSample: Math.floor(0.37 * window.picotoneInfo(b)) })),
              g.name,
            ),
            `${variant.label}: gate seek ${g.name}`,
          );
    const checks = [
      { what: "speed", value: whole.stats.speed, ok: whole.stats.speed >= g.minSpeed, limit: `>= ${g.minSpeed.toFixed(1)}x` },
      { what: "first chunk", value: whole.stats.firstChunkMs, ok: whole.stats.firstChunkMs <= g.maxFirstMs, limit: `<= ${g.maxFirstMs.toFixed(0)} ms` },
      ...(seek === null
        ? []
        : [{ what: "first chunk after a seek to 37%", value: seek.stats.firstChunkMs, ok: seek.stats.firstChunkMs <= g.maxSeekFirstMs, limit: `<= ${g.maxSeekFirstMs.toFixed(0)} ms` }]),
    ];
    for (const k of checks) {
      if (!k.ok) failed = true;
      console.log(
        `     ${g.name.padEnd(18)} ${k.what.padEnd(32)} ${k.value.toFixed(k.what === "speed" ? 1 : 0).padStart(6)}${k.what === "speed" ? "x" : " ms"}  ` +
          `(gate ${k.limit}${g.baseline ? `, from baseline ${g.baseline}` : ""})  ${k.ok ? "ok" : "FAIL"}`,
      );
    }
    gpuReport.gates.push({ name: g.name, baseline: g.baseline ?? null, whole: whole.stats, seek: seek?.stats ?? null, seekStart: seek?.startSample ?? null, checks });
  }

  const cancelFiles = CANCEL_FILES.filter((n) => names.has(n));
  if (cancelFiles.length > 0) {
    const rounds = await guard.withCaseTimeout(page.evaluate((n) => window.picotoneCancel(n, 20, 200), cancelFiles), `${variant.label}: cancel test`);
    let passed = 0;
    for (const r of rounds) {
      const ok =
        r.late === 0 &&
        (!r.cancelSent || r.cancelHandled) &&
        r.postedAfterCancel <= MAX_POSTED_AFTER_CANCEL &&
        r.nextFirstChunkMs !== null &&
        (r.parity.snrDb === null || r.parity.snrDb >= GPU_MIN_SNR_DB);
      if (ok) passed++;
      else
        console.log(
          `     cancel FAIL ${r.name} from ${r.startSample}: ${r.late} chunks after stop(), ` +
            `${r.postedAfterCancel} chunks posted after the worker handled the cancel (handled: ${r.cancelHandled}), ` +
            `${r.lateMessages} chunk messages received after the cancel was sent, next first chunk ${r.nextFirstChunkMs} ms, SNR ${r.parity.snrDb}`,
        );
    }
    const lateTotal = rounds.reduce((n, r) => n + r.late, 0);
    const lateMessages = rounds.map((r) => r.lateMessages);
    const postedAfter = rounds.reduce((n, r) => n + r.postedAfterCancel, 0);
    const waits = rounds.map((r) => r.nextFirstChunkMs ?? Infinity).sort((a, b) => a - b);
    const minSnrSeen = Math.min(...rounds.map((r) => (r.parity.snrDb === null ? Infinity : r.parity.snrDb)));
    console.log(
      `   cancel test (play, stop after 200 ms, decode from a later sample): ${passed}/${rounds.length} passed, ${lateTotal} chunks after stop(), ` +
        `chunks posted after the worker handled the cancel ${postedAfter} (gate <= ${MAX_POSTED_AFTER_CANCEL} each), ` +
        `chunk messages received after the cancel was sent max ${Math.max(...lateMessages)} (total ${lateMessages.reduce((a, b) => a + b, 0)}, not gated), ` +
        `cancels sent ${rounds.filter((r) => r.cancelSent).length}, next decode's first chunk median ${waits[Math.floor(waits.length / 2)].toFixed(0)} ms max ${waits.at(-1).toFixed(0)} ms, ` +
        `lowest SNR ${minSnrSeen.toFixed(1)} dB`,
    );
    if (passed !== rounds.length) failed = true;
    gpuReport.cancel = { passed, rounds };
  }

  for (const [a, b] of OVERLAP_PAIRS.filter(([x, y]) => names.has(x) && names.has(y))) {
    const r = await guard.withCaseTimeout(page.evaluate((x, y) => window.picotoneOverlap(x, y), a, b), `${variant.label}: overlap ${a} + ${b}`);
    const snr = (q) => (q.snrDb === null ? Infinity : q.snrDb);
    const ok =
      r.bFirstChunkMs !== null && r.aChunksBeforeB <= MAX_A_CHUNKS_BEFORE_B && snr(r.parityA) >= GPU_MIN_SNR_DB && snr(r.parityB) >= GPU_MIN_SNR_DB;
    if (!ok) failed = true;
    console.log(
      `   overlap: ${b} started while ${a} runs: B's first chunk ${r.bFirstChunkMs?.toFixed(0)} ms after ${r.aChunksBeforeB} of A's chunks ` +
        `(gate <= ${MAX_A_CHUNKS_BEFORE_B}; A's median chunk gap ${r.aMedianChunkGapMs?.toFixed(0)} ms, ${r.aChunks} chunks), B done first ${r.bFinishedFirst}, ` +
        `SNR A ${snr(r.parityA).toFixed(1)} B ${snr(r.parityB).toFixed(1)} dB  ${ok ? "ok" : "FAIL"}`,
    );
    gpuReport.overlap.push({ a, b, ...r });
  }

  if (names.has("hq_stereo_q9_30s")) {
    const lt = await guard.withCaseTimeout(page.evaluate((n) => window.picotoneLongTasks(n), "hq_stereo_q9_30s"), `${variant.label}: long tasks`);
    const ok = lt.supported && lt.maxMs <= 50;
    if (!ok) failed = true;
    console.log(
      `   main-thread long tasks during a 30 s HQ play(): ${lt.supported ? `${lt.count}, longest ${lt.maxMs.toFixed(0)} ms` : "longtask entries unsupported"} ` +
        `(decode ${lt.decodeMs.toFixed(0)} ms)  ${ok ? "ok" : "FAIL"}`,
    );
    gpuReport.longTasks = lt;
  }

  // Last, so the garbage of its decodes does not land in the long-task check.
  const helperCases = [...CASES, ...AUTO_CASES].filter((c) => c.model === HQ).map((c) => ({ name: c.name, layer: c.layer === true }));
  if (helperCases.length > 0) {
    // Helpers on (the defaults) and off decode the same samples, whole and from seeks.
    const r = await guard.withCaseTimeout(
      page.evaluate((cs, st) => window.picotoneHqHelpers(cs, st), helperCases, HELPER_STARTS),
      `${variant.label}: helpers on and off`,
    );
    await page.evaluate(() => window.picotoneHqHelpersDispose());
    const want = Math.min(2, Math.max(0, r.hardwareConcurrency - 2));
    const counts = (b) => `${b.hqWorkers.cx2} cx2 + ${b.hqWorkers.render} render`;
    const countsOk =
      r.on.hqWorkers.cx2 === want && r.on.hqWorkers.render === want && r.off.hqWorkers.cx2 === 0 && r.off.hqWorkers.render === 0;
    const differing = r.rows.filter((x) => !x.same);
    const layeredOk = r.rows.every((x) => x.layered[0] === x.layered[1]);
    const ok = countsOk && differing.length === 0 && layeredOk;
    if (!ok) failed = true;
    const peak = (k) => Math.max(0, ...r.rows.map((x) => x.helperMemoryBytes[k] ?? 0)) / 1048576;
    const memory = r.on.hqWorkers.cx2 + r.on.hqWorkers.render === 0 ? "-" : r.rows[0].helperMemoryBytes.map((_, k) => peak(k).toFixed(1)).join(" / ");
    console.log(
      `   HQ helpers on (${counts(r.on)}, default for ${r.hardwareConcurrency} cores) vs off (${counts(r.off)}): ` +
        `${r.rows.length - differing.length}/${r.rows.length} decodes byte-identical over ${helperCases.length} files` +
        `${differing.length ? ` (differ: ${differing.map((x) => `${x.name}@${x.startSample}`).join(", ")})` : ""}; ` +
        `peak helper memory ${memory} MiB  ${ok ? "ok" : "FAIL"}`,
    );
    gpuReport.helpers = r;
    await helperFaultChecks(page, variant, helperCases);
  }
}

/**
 * The HQ helpers' startup (init does not wait for them), a damaged page ahead (the same audio and error with
 * and without helpers) and the test faults (a kind that never starts, a worker that crashes mid-decode).
 */
async function helperFaultChecks(page, variant, helperCases) {
  const ev = (label, fn, ...args) => guard.withCaseTimeout(page.evaluate(fn, ...args), `${variant.label}: ${label}`);
  const check = (ok, text) => {
    if (!ok) failed = true;
    console.log(`   ${text}  ${ok ? "ok" : "FAIL"}`);
  };
  const med = (a) => {
    const v = a.filter((x) => x !== null).sort((x, y) => x - y);
    if (v.length === 0) return NaN;
    return v.length % 2 ? v[(v.length - 1) / 2] : (v[v.length / 2 - 1] + v[v.length / 2]) / 2;
  };
  const names = new Set(helperCases.map((c) => c.name));
  const ms = (x) => (Number.isFinite(x) ? x.toFixed(0) : "-");

  if (names.has("hq_stereo_q9_30s")) {
    const st = await ev("helper startup", (n, r) => window.picotoneHqStartup(n, r), "hq_stereo_q9_30s", HELPER_STARTUP_RUNS);
    const on = st.rows.filter((x) => x.helpers);
    const off = st.rows.filter((x) => !x.helpers);
    const readyOn = med(on.map((x) => x.readyMs));
    const readyOff = med(off.map((x) => x.readyMs));
    // Same within noise: the medians within 10 ms (or 25%) of each other.
    const close = Math.abs(readyOn - readyOff) <= Math.max(10, 0.25 * readyOff);
    check(
      close,
      `create() to ready, ${on.length} runs each (alternating): helpers ${ms(readyOn)} ms [${on.map((x) => ms(x.readyMs)).join(" ")}], ` +
        `none ${ms(readyOff)} ms [${off.map((x) => ms(x.readyMs)).join(" ")}]`,
    );
    console.log(
      `   first decode right after create() + loadModel: first chunk helpers ${ms(med(on.map((x) => x.firstChunkMs)))} ms ` +
        `(helpers in use then: ${on.map((x) => `${x.atDecode.cx2}+${x.atDecode.render}`).join(" ")}), none ${ms(med(off.map((x) => x.firstChunkMs)))} ms; ` +
        `helpers in use after (from create): render ${ms(med(on.map((x) => x.renderUpMs)))} ms, cx2 ${ms(med(on.map((x) => x.cx2UpMs)))} ms ` +
        `(loadModel done at ${ms(med(on.map((x) => x.loadedMs)))} ms)`,
    );
    gpuReport.helperStartup = st;
  }

  const damaged = HELPER_DAMAGED.filter((n) => names.has(n));
  if (damaged.length > 0) {
    const r = await ev("damaged page", (ns, at) => window.picotoneHqDamaged(ns, at), damaged, 0.9);
    for (const x of r.rows) {
      const ok = x.same && x.prefix && x.samplesOn === x.samplesOff && x.errorOn !== null && x.errorOn === x.errorOff && x.samplesOn < x.audioLength;
      check(
        ok,
        `damaged page ${x.page}/${x.pages} of ${x.name}: helpers ${x.samplesOn}, none ${x.samplesOff} of ${x.audioLength} samples ` +
          `before the error (${x.same ? "same" : "DIFFERENT"}, ${x.prefix ? "equal to the undamaged decode" : "NOT the undamaged decode"}); ` +
          `errors ${x.errorOn === x.errorOff ? `the same: "${x.errorOn}"` : `"${x.errorOn}" vs "${x.errorOff}"`}`,
      );
    }
    gpuReport.helperDamaged = r;
  }

  if (names.has("hq_stereo_q9_30s") && names.has("hq_mono_q9_30s")) {
    const r = await ev("helper faults", (a, b) => window.picotoneHqFaults(a, b), "hq_stereo_q9_30s", "hq_mono_q9_30s");
    check(
      r.counts.same && r.counts.build.hqWorkers.render === 1 && r.counts.build.reason.includes("hqWorkers.cx2: 1.5 is not a worker count"),
      `hqWorkers { cx2: 1.5, render: 1 }: ${r.counts.build.hqWorkers.cx2} cx2 + ${r.counts.build.hqWorkers.render} render in use ` +
        `("${r.counts.build.reason.slice(r.counts.build.reason.indexOf("hqWorkers.cx2"))}"), decode ${r.counts.same ? "equal" : "DIFFERENT"}`,
    );
    for (const x of r.noStart) {
      check(
        x.earlySame && x.lateSame && x.build.hqWorkers[x.helper] === 0 && x.readyMs < 2000,
        `fault helper-no-start (${x.helper}): ready after ${ms(x.readyMs)} ms, ${x.helper} off after ${ms(x.offAfterMs)} ms ` +
          `(${x.build.hqWorkers.cx2} cx2 + ${x.build.hqWorkers.render} render in use); decodes before and after ` +
          `${x.earlySame && x.lateSame ? "equal" : "DIFFER FROM"} those without helpers`,
      );
    }
    for (const x of r.crash) {
      const failedOnes = x.results.filter((y) => !y.ok);
      const fine = x.results.filter((y) => y.ok);
      const ok =
        failedOnes.length === 1 &&
        failedOnes[0].error.includes(`a ${x.helper} worker failed`) &&
        fine.every((y) => y.same) &&
        x.build.hqWorkers[x.helper] === x.counts[x.helper] - 1 &&
        x.afterSame;
      check(
        ok,
        `fault helper-crash (${x.helper}, ${x.counts.cx2} cx2 + ${x.counts.render} render): ` +
          `${x.results.map((y) => `${y.name} ${y.ok ? (y.same ? "same" : "DIFFERENT") : `failed ("${y.error}")`}`).join(", ")}; ` +
          `then ${x.build.hqWorkers.cx2} cx2 + ${x.build.hqWorkers.render} render in use, a later decode ${x.afterSame ? "equal" : "DIFFERENT"}`,
      );
    }
    const tc = r.tablesCrash;
    check(
      tc.same && tc.build.hqWorkers.cx2 === 1 && tc.build.hqWorkers.render === 1,
      `fault helper-crash (cx2 on its table load, 2 cx2 + 1 render): ${tc.build.hqWorkers.cx2} cx2 + ` +
        `${tc.build.hqWorkers.render} render in use, decode ${tc.same ? "equal" : "DIFFERENT"}`,
    );
    const tf = r.tablesFail;
    check(
      tf.earlySame && tf.lateSame && tf.failed.hqWorkers.cx2 === 0 && tf.build.hqWorkers.cx2 === r.want,
      `fault helper-tables-fail: ${tf.failed.hqWorkers.cx2} cx2 in use after the failed load, ` +
        `${tf.build.hqWorkers.cx2} after the next loadModel("dac44"); decodes ${tf.earlySame && tf.lateSame ? "equal" : "DIFFERENT"}`,
    );
    gpuReport.helperFaults = r;
  }
}

/**
 * backend 'auto': its choice with and without an adapter, the failover after a device loss (play() through the
 * switch, two decodes at once, a cancel during the switch), and 'webgpu' failing on the same fault.
 */
async function autoChecks(page, variant) {
  const names = new Set([...CASES, ...AUTO_CASES].map((c) => c.name));
  const ev = (label, fn, ...args) => guard.withCaseTimeout(page.evaluate(fn, ...args), `${variant.label}: ${label}`);
  const snr = (p) => (p.snrDb === null ? Infinity : p.snrDb);
  const db = (p) => (p === null ? "-" : snr(p) === Infinity ? "inf" : snr(p).toFixed(1));
  const check = (ok, text) => {
    if (!ok) failed = true;
    console.log(`   ${text}  ${ok ? "ok" : "FAIL"}`);
  };
  console.log(`\n== ${variant.label}: backend 'auto' and failover (faults injected by gpu-worker.js)`);

  const plain = await ev("init", () => window.picotoneTest.init("auto", 0, true, "auto"));
  autoReport.noFault = plain.build;
  check(plain.build.backend === "webgpu", `no fault: auto picks ${plain.build.backend} (${plain.build.gpu})`);

  const na = await ev("init no-adapter", () => window.picotoneTest.init("auto", 0, true, "auto", { kind: "no-adapter" }));
  autoReport.noAdapter = { build: na.build, cases: [] };
  check(na.build.backend === "wasm" && /adapter/i.test(na.build.reason), `fault no-adapter: ${na.build.backend} ${na.build.kind}; reason: ${na.build.reason}`);
  for (const name of NO_ADAPTER_FILES.filter((n) => names.has(n))) {
    const r = await ev(`no-adapter ${name}`, (n) => window.picotoneTest.runCase(n, { stream: true }), name);
    autoReport.noAdapter.cases.push({ name, parity: r.parity, backend: r.stats.backend });
    check(snr(r.parity) >= MIN_SNR_DB && r.stats.backend === "wasm", `  no-adapter ${name.padEnd(18)} ${r.stats.backend}  SNR ${db(r.parity)} dB (gate ${MIN_SNR_DB})`);
  }

  const lossLine = (r, k = LOSS_AFTER_CHUNKS) =>
    `switch at sample ${r.switchAt} after ${k} chunks (${r.chunks} chunks in all), gaps ${r.contiguity.gaps} repeats ${r.contiguity.repeats}, ` +
    `SNR whole ${db(r.parity)} dB, +-0.1 s around the switch ${db(r.around)} dB (max|d| ${r.around?.maxAbsDiff.toExponential(2) ?? "-"}), result on ${r.statsBackend}`;
  for (const [name, after, opts = {}] of LOSS_FILES.filter(([n]) => names.has(n))) {
    const what = [name, opts.fraction ? `from ${opts.fraction}` : "", opts.layer ? "+layer" : "", opts.loop ? "loop" : ""].filter(Boolean).join(" ");
    const r = await ev(`failover ${what}`, (n, k, o) => window.picotoneFailover(n, k, o), name, after, opts);
    autoReport.failover.push(r);
    const ok =
      r.initialBackend === "webgpu" &&
      r.switchAt !== null &&
      r.contiguity.contiguous &&
      snr(r.parity) >= GPU_MIN_SNR_DB &&
      r.statsBackend === "wasm" &&
      r.playStartedMs !== null &&
      r.backendAfter === "wasm" &&
      r.backendChanges === 1 &&
      r.gpuTerminated &&
      (opts.layer !== true || r.layered === true);
    check(
      ok,
      `lose-device ${what.padEnd(18)} ${lossLine(r, after)}${opts.layer ? `, layered ${r.layered}` : ""}; play() done, backend after ${r.backendAfter}, onBackendChange x${r.backendChanges}, ` +
        `GPU worker ended ${r.gpuTerminated}, reloaded on wasm [${r.wasmLoads.join(", ")}]`,
    );
  }

  if (LOSS_PAIR.every((n) => names.has(n))) {
    const r = await ev("failover pair", (a, b, k) => window.picotoneFailoverPair(a, b, k), ...LOSS_PAIR, LOSS_AFTER_CHUNKS);
    autoReport.pair = r;
    const one = (x) => x.switchAt !== null && x.contiguity.contiguous && snr(x.parity) >= GPU_MIN_SNR_DB && x.statsBackend === "wasm";
    const reloaded = [...r.wasmLoads].sort().join(",") === [...r.loadedBefore].sort().join(",");
    check(
      one(r.a) && one(r.b) && reloaded && r.backendChanges === 1 && r.backendAfter === "wasm" && r.gpuTerminated,
      `two decodes at the loss: continuations [${r.continuations.join(", ")}], reloaded [${r.wasmLoads.join(", ")}] of [${r.loadedBefore.join(", ")}], ` +
        `onBackendChange x${r.backendChanges}\n     A ${r.a.name}: ${lossLine(r.a)}\n     B ${r.b.name}: ${lossLine(r.b)}\n    `,
    );
  }

  if (names.has("mono_6s")) {
    const r = await ev("loss at the last chunk", (n, k) => window.picotoneLossAtEnd(n, k), "mono_6s", LOSS_AFTER_CHUNKS);
    autoReport.lossAtEnd = r;
    check(
      r.first.backend === "webgpu" && snr(r.first.parity) >= GPU_MIN_SNR_DB && r.second.backend === "wasm" && snr(r.second.parity) >= GPU_MIN_SNR_DB && r.backendChanges === 1,
      `loss at mono_6s's last chunk (${r.chunks} chunks): that decode ends on ${r.first.backend} SNR ${db(r.first.parity)} dB; ` +
        `the next on ${r.second.backend} SNR ${db(r.second.parity)} dB, onBackendChange x${r.backendChanges}`,
    );
  }

  if (names.has("hq_layered_q3_16_6s")) {
    const r = await ev("loss before done", (n) => window.picotoneLossBeforeDone(n, true), "hq_layered_q3_16_6s");
    autoReport.lossBeforeDone = r;
    check(
      r.contiguity.contiguous &&
        r.first.backend === "webgpu" &&
        r.first.layered === true &&
        r.first.layerError === null &&
        r.first.unmeasured.length === 4 &&
        snr(r.first.parity) >= GPU_MIN_SNR_DB &&
        r.second.backend === "wasm" &&
        r.second.layered === true &&
        snr(r.second.parity) >= GPU_MIN_SNR_DB &&
        r.backendChanges === 1,
      `loss between the last chunk and done (hq_layered_q3_16_6s + layer, ${r.chunks} chunks): resolved on ${r.first.backend}, layered ${r.first.layered}, ` +
        `unmeasured [${r.first.unmeasured.join(", ")}], gaps ${r.contiguity.gaps} repeats ${r.contiguity.repeats}, SNR ${db(r.first.parity)} dB; ` +
        `next decode on ${r.second.backend} layered ${r.second.layered} SNR ${db(r.second.parity)} dB`,
    );
  }

  for (const backend of ["auto", "webgpu"]) {
    const r = await ev(`init timeout ${backend}`, (b) => window.picotoneInitTimeout(b), backend);
    autoReport[`initTimeout_${backend}`] = r;
    const ok =
      backend === "auto"
        ? r.ok && r.backend === "wasm" && /did not answer init/.test(r.reason)
        : !r.ok && r.code === "webgpu-unavailable";
    check(ok, `init never answered, backend '${backend}': after ${r.ms.toFixed(0)} ms ${r.ok ? `${r.backend}; reason: ${r.reason}` : `rejected ${r.code} (${r.message})`}`);
  }

  for (const during of ["switch", "decode"]) {
    const r = await ev(`dispose during ${during}`, (n, d) => window.picotoneDispose(n, d), "hq_stereo_q9_30s", during);
    autoReport[`dispose_${during}`] = r;
    check(
      r.disposed && r.code === "disposed" && r.rejectMs !== null && r.rejectMs < 100 && r.afterDispose === "disposed",
      `dispose() during the ${during}: pending decode ${r.code} after ${r.rejectMs?.toFixed(1)} ms; a decode after dispose ${r.afterDispose}`,
    );
  }

  if (names.has("hq_stereo_q9_30s")) {
    const r = await ev("webgpu lose-device", (n, k) => window.picotoneLossWebgpu(n, k), "hq_stereo_q9_30s", LOSS_AFTER_CHUNKS);
    autoReport.webgpu = r;
    check(r.rejected && r.code === "device-lost" && r.backendAfter === "webgpu", `backend 'webgpu', same fault: rejected ${r.rejected} with ${r.code} after ${r.chunks} chunks (${r.message})`);

    const c = await ev("cancel during the switch", (n, k) => window.picotoneCancelSwitch(n, k), "hq_stereo_q9_30s", LOSS_AFTER_CHUNKS);
    autoReport.cancelSwitch = c;
    check(
      c.code === "cancelled" && c.continuationsSent === 0 && c.backendChanges === 1 && c.afterBackend === "wasm" && snr(c.afterParity) >= GPU_MIN_SNR_DB,
      `cancel during the switch: ${c.code}, continuations sent ${c.continuationsSent}; next decode on ${c.afterBackend} SNR ${db(c.afterParity)} dB`,
    );
  }
}

console.log("\nnative (wall time incl. model load):");
for (const [k, v] of Object.entries(nativeSpeed)) console.log(`   ${k.padEnd(22)} ${v.toFixed(2)} s`);
const wasmRan = variants.some((v) => v.backend === undefined);
const gpuRan = variants.some((v) => v.gpu === true && v.auto !== true);
if (variants.some((v) => v.auto === true)) {
  writeFileSync(join(dir, "report-auto.json"), JSON.stringify(autoReport, null, 2));
  console.log(`\nreport: ${join(dir, "report-auto.json")}`);
}
if (wasmRan) {
  writeFileSync(join(dir, "results.json"), JSON.stringify({ results: results.filter((r) => r.variant !== "webgpu"), nativeSpeed }, null, 2));
  console.log(`\nresults: ${join(dir, "results.json")}`);
}
if (gpuRan) {
  writeFileSync(join(dir, "report-webgpu.json"), JSON.stringify({ results: results.filter((r) => r.variant === "webgpu"), ...gpuReport, nativeSpeed }, null, 2));
  console.log(`\nreport: ${join(dir, "report-webgpu.json")}`);
}
const gates = [...new Set(variants.map((v) => v.minSnr ?? MIN_SNR_DB))].join("/");
console.log(failed ? "FAILED" : `PASSED (all cases >= ${gates} dB SNR)`);
process.exit(failed ? 1 : 0);
