// Harness for test/run.mjs: decodes /test-data/<name>.pico in the browser and
// compares it with the native reference /test-data/<name>.ref.wav.
import { PicotoneDecoder, readPicoHeader } from "./picotone/picotone.js";

function readWavFloat(buffer) {
  const view = new DataView(buffer);
  let at = 12;
  let channels = 0;
  let rate = 0;
  let format = 0;
  let bits = 0;
  while (at + 8 <= view.byteLength) {
    const id = String.fromCharCode(...new Uint8Array(buffer, at, 4));
    const size = view.getUint32(at + 4, true);
    if (id === "fmt ") {
      format = view.getUint16(at + 8, true);
      channels = view.getUint16(at + 10, true);
      rate = view.getUint32(at + 12, true);
      bits = view.getUint16(at + 22, true);
      if (format === 0xfffe) format = view.getUint16(at + 32, true);
    } else if (id === "data") {
      if (format !== 3 || bits !== 32) throw new Error(`reference must be float32 WAV (format ${format}, ${bits} bits)`);
      const frames = size / 4 / channels;
      const out = Array.from({ length: channels }, () => new Float32Array(frames));
      for (let t = 0; t < frames; t++) {
        for (let c = 0; c < channels; c++) out[c][t] = view.getFloat32(at + 8 + (t * channels + c) * 4, true);
      }
      return { rate, channels: out };
    }
    at += 8 + size + (size & 1);
  }
  throw new Error("no data chunk");
}

function compare(ref, got) {
  let signal = 0;
  let noise = 0;
  let maxDiff = 0;
  let exact = 0;
  let total = 0;
  for (let c = 0; c < ref.length; c++) {
    const a = ref[c];
    const b = got[c];
    if (a.length !== b.length) throw new Error(`length mismatch ${a.length} vs ${b.length}`);
    for (let t = 0; t < a.length; t++) {
      // The CLI's WAV writer hard-limits to +-0.99 (as Meta's does); the decoder returns raw samples.
      const d = a[t] - Math.max(-0.99, Math.min(0.99, b[t]));
      signal += a[t] * a[t];
      noise += d * d;
      maxDiff = Math.max(maxDiff, Math.abs(d));
      if (d === 0) exact++;
      total++;
    }
  }
  return {
    snrDb: noise === 0 ? Infinity : 10 * Math.log10(signal / noise),
    maxAbsDiff: maxDiff,
    exactFraction: exact / total,
  };
}

/** Jump across the loop seam [start, end) relative to the typical sample-to-sample step. */
function seam(channels, start = 0, end = channels[0].length) {
  const steps = [];
  let jump = 0;
  for (const x of channels) {
    for (let t = start + 1; t < end; t++) steps.push(Math.abs(x[t] - x[t - 1]));
    jump = Math.max(jump, Math.abs(x[start] - x[end - 1]));
  }
  steps.sort((p, q) => p - q);
  const median = steps[Math.floor(steps.length / 2)] ?? 0;
  const p999 = steps[Math.floor(steps.length * 0.999)] ?? 0;
  return { jump, medianStep: median, p999Step: p999 };
}

let decoder = null;
const loaded = new Map();

/**
 * The decoder workers' messages, as the protocol carries them: every worker this page starts records the
 * requests posted to it and the replies it posts, with their times, while `tap.on` is set.
 */
const tap = { on: null, ackCancels: false };
const NativeWorker = window.Worker;
window.Worker = class TappedWorker extends NativeWorker {
  constructor(url, options) {
    super(url, options);
    // The worker's name: `picotone` (WebAssembly) or `picotone-gpu`.
    const name = options?.name ?? "";
    this.tapName = name;
    // Registered before the client's listener: the test-only `cancelHandled` replies stop here.
    this.addEventListener("message", (event) => {
      tap.on?.("reply", event.data, performance.now(), name);
      if (event.data?.type === "cancelHandled") event.stopImmediatePropagation();
    });
  }

  postMessage(message, transfer) {
    // With `ackCancels`, each cancel asks the worker to say when it has handled it (a test-only field).
    if (tap.ackCancels && message?.type === "cancel") message = { ...message, debugAck: true };
    tap.on?.("request", message, performance.now(), this.tapName);
    return super.postMessage(message, transfer);
  }

  terminate() {
    tap.on?.("terminate", { type: "terminate" }, performance.now(), this.tapName);
    return super.terminate();
  }
};

/** The builds `onBackendChange` reported for the current decoder, and a hook the failover tests set. */
let backendChanges = [];
const hooks = { onBackendChange: null };

window.picotoneTest = {
  async init(build, threads = 0, relaxedSimd = true, backend = "wasm", fault = null) {
    decoder?.dispose();
    loaded.clear();
    backendChanges = [];
    decoder = await PicotoneDecoder.create({
      baseUrl: "./picotone/",
      modelsUrl: "./models/",
      build,
      threads,
      relaxedSimd,
      backend,
      cacheName: null,
      ...(fault === null ? {} : { fault }),
      onBackendChange: (b) => {
        backendChanges.push(b);
        hooks.onBackendChange?.(b);
      },
    });
    return { build: decoder.build, isSecureContext: self.isSecureContext, crossOriginIsolated: self.crossOriginIsolated, hardwareConcurrency: navigator.hardwareConcurrency };
  },

  async runCase(name, { stream = true, chunkSegments = undefined, firstChunkSegments = undefined, seamCheck = false, loopRegion = null, startSample = 0 } = {}) {
    const bytes = new Uint8Array(await (await fetch(`/test-data/${name}.pico`)).arrayBuffer());
    const info = readPicoHeader(bytes);
    const key = info.model;
    if (!loaded.has(key)) loaded.set(key, await decoder.loadModel(info.model));
    const ref = readWavFloat(await (await fetch(`/test-data/${name}.ref.wav`)).arrayBuffer());
    let result;
    let startedMs = null;
    let underruns = 0;
    const chunkSizes = [];
    if (stream) {
      const context = new AudioContext({ sampleRate: 48000 });
      await context.resume();
      const silent = context.createGain();
      silent.gain.value = 0;
      silent.connect(context.destination);
      const playback = decoder.play(context, bytes, {
        destination: silent,
        chunkSegments,
        firstChunkSegments,
        startSample,
        onChunk: (chunk) => chunkSizes.push(chunk.length),
      });
      result = await playback.decoded;
      startedMs = await playback.started;
      underruns = playback.underruns;
      playback.stop();
      await context.close();
    } else {
      result = await decoder.decode(bytes, { chunkSegments, firstChunkSegments, startSample, onChunk: (chunk) => chunkSizes.push(chunk.length) });
    }
    return {
      name,
      model: info.model,
      seconds: info.durationSeconds,
      stats: result.stats,
      startedMs,
      underruns,
      chunks: chunkSizes.length,
      network: loaded.get(key).network,
      modelLoadMs: loaded.get(key).loadMs,
      startSample,
      parity: compare(ref.channels.map((c) => c.subarray(startSample)), result.channels),
      seam: seamCheck
        ? { decoded: loopRegion ? seam(result.channels, loopRegion[0], loopRegion[1]) : seam(result.channels), reference: loopRegion ? seam(ref.channels, loopRegion[0], loopRegion[1]) : seam(ref.channels) }
        : null,
    };
  },
};
/**
 * Decodes one file in `workers` single-threaded decoders at once (one Web Worker each), as a
 * player that decodes each coded channel in its own worker would: the wall time of all, and
 * each decode's own stats.
 */
window.picotoneConcurrent = async (name, workers) => {
  const bytes = new Uint8Array(await (await fetch(`/test-data/${name}.pico`)).arrayBuffer());
  const info = readPicoHeader(bytes);
  const decoders = await Promise.all(
    Array.from({ length: workers }, () =>
      PicotoneDecoder.create({ baseUrl: "./picotone/", modelsUrl: "./models/", build: "single", relaxedSimd: true, cacheName: null }),
    ),
  );
  try {
    await Promise.all(decoders.map((d) => d.loadModel(info.model)));
    const t0 = performance.now();
    const results = await Promise.all(decoders.map((d) => d.decode(bytes.slice())));
    return { wallMs: performance.now() - t0, seconds: info.durationSeconds, stats: results.map((r) => r.stats) };
  } finally {
    for (const d of decoders) d.dispose();
  }
};
/**
 * Memory of one network in a fresh worker (wasm memory never shrinks, so every figure is the
 * peak up to that point): the load's phases, then after the first chunk and after the decode.
 */
window.picotoneMemory = async (name, { build = "auto", threads = 0, relaxedSimd = true, chunkSegments = undefined } = {}) => {
  const bytes = new Uint8Array(await (await fetch(`/test-data/${name}.pico`)).arrayBuffer());
  const info = readPicoHeader(bytes);
  const fresh = await PicotoneDecoder.create({ baseUrl: "./picotone/", modelsUrl: "./models/", build, threads, relaxedSimd, cacheName: null });
  try {
    const model = await fresh.loadModel(info.model);
    const result = await fresh.decode(bytes, { chunkSegments });
    return { build: fresh.build, model, stats: result.stats, seconds: info.durationSeconds };
  } finally {
    fresh.dispose();
  }
};
window.picotoneInfo = (buffer) => readPicoHeader(buffer).audioLength;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function loadCase(name) {
  const bytes = new Uint8Array(await (await fetch(`/test-data/${name}.pico`)).arrayBuffer());
  const info = readPicoHeader(bytes);
  if (!loaded.has(info.model)) loaded.set(info.model, await decoder.loadModel(info.model));
  const ref = readWavFloat(await (await fetch(`/test-data/${name}.ref.wav`)).arrayBuffer());
  return { bytes, info, ref };
}

/**
 * Cancel test: `play()`, `stop()` after `stopMs`, then at once `decode()` from a later sample, `rounds` times
 * over `names` in turn. Each result is compared with the reference. `late` counts chunks that reached the
 * stopped playback's `onChunk` after `stop()`; `postedAfterCancel` counts the chunk messages the worker posted
 * for the stopped decode after it had handled the cancel (they arrive after its test-only `cancelHandled`
 * reply, as a worker's messages keep their order); `lateMessages` counts those that arrived after the cancel
 * was sent, including ones the worker posted before it saw the cancel (printed only);
 * `nextFirstChunkMs` is the time from the next decode's request to its first chunk message.
 */
window.picotoneCancel = async (names, rounds = 20, stopMs = 200) => {
  const files = [];
  for (const name of names) files.push({ name, ...(await loadCase(name)) });
  const out = [];
  for (let i = 0; i < rounds; i++) {
    const { name, bytes, info, ref } = files[i % files.length];
    // Request ids in order: the play's decode, then the next decode.
    const ids = [];
    const sentAt = new Map();
    let cancelledId = null;
    let cancelAt = null;
    let lateMessages = 0;
    let cancelHandled = false;
    let postedAfterCancel = 0;
    let nextFirstChunkMs = null;
    tap.ackCancels = true;
    tap.on = (kind, message, at) => {
      if (kind === "request" && message.type === "decode") {
        ids.push(message.id);
        sentAt.set(message.id, at);
      } else if (kind === "request" && message.type === "cancel") {
        cancelledId = message.id;
        cancelAt = at;
      } else if (kind === "reply" && message.type === "cancelHandled") {
        if (message.id === cancelledId) cancelHandled = true;
      } else if (kind === "reply" && message.type === "chunk") {
        if (message.id === cancelledId && cancelAt !== null && at >= cancelAt) lateMessages++;
        if (message.id === cancelledId && cancelHandled) postedAfterCancel++;
        if (ids.length > 1 && message.id === ids[1] && nextFirstChunkMs === null) nextFirstChunkMs = at - sentAt.get(message.id);
      }
    };
    const context = new AudioContext({ sampleRate: 48000 });
    await context.resume();
    const silent = context.createGain();
    silent.gain.value = 0;
    silent.connect(context.destination);
    let stopped = false;
    let late = 0;
    let chunksBeforeStop = 0;
    const playback = decoder.play(context, bytes, {
      destination: silent,
      onChunk: () => {
        if (stopped) late++;
        else chunksBeforeStop++;
      },
    });
    let playError = null;
    playback.decoded.catch((e) => {
      playError = String(e?.message ?? e);
    });
    await sleep(stopMs);
    stopped = true;
    playback.stop();
    const startSample = Math.floor((((0.13 + 0.37 * i) % 0.9) * info.audioLength));
    let result;
    try {
      result = await decoder.decode(bytes, { startSample });
      await sleep(20);
    } finally {
      tap.on = null;
      tap.ackCancels = false;
      await context.close();
    }
    out.push({
      name,
      startSample,
      chunksBeforeStop,
      late,
      lateMessages,
      postedAfterCancel,
      // False when the play had finished before stop() (no cancel was sent).
      cancelSent: cancelAt !== null,
      // Whether the worker's `cancelHandled` reply came (it must, for every cancel sent).
      cancelHandled,
      nextFirstChunkMs,
      playError,
      parity: compare(ref.channels.map((c) => c.subarray(startSample)), result.channels),
    });
  }
  return out;
};

/**
 * Two decodes at once on one worker: `decode()` of `nameA` from the start, then, once its first chunk has
 * arrived, `decode()` of `nameB`. `aChunksBeforeB` counts A's chunk messages between B's request and B's
 * first chunk message (the windows B waited for); both results are compared with their references.
 */
window.picotoneOverlap = async (nameA, nameB) => {
  const a = await loadCase(nameA);
  const b = await loadCase(nameB);
  const ids = [];
  const times = new Map();
  let bSentAt = null;
  let bFirstAt = null;
  let aChunksBeforeB = 0;
  tap.on = (kind, message, at) => {
    if (kind === "request" && message.type === "decode") {
      ids.push(message.id);
      if (ids.length === 2) bSentAt = at;
    } else if (kind === "reply" && message.type === "chunk") {
      if (!times.has(message.id)) times.set(message.id, []);
      times.get(message.id).push(at);
      if (message.id === ids[1] && bFirstAt === null) bFirstAt = at;
      if (message.id === ids[0] && bSentAt !== null && bFirstAt === null) aChunksBeforeB++;
    }
  };
  try {
    let firstA;
    const aStarted = new Promise((resolve) => (firstA = resolve));
    const aDone = decoder.decode(a.bytes, { onChunk: () => firstA() });
    await aStarted;
    const t0 = performance.now();
    const bDone = decoder.decode(b.bytes);
    const [ra, rb] = await Promise.all([aDone, bDone]);
    const aTimes = times.get(ids[0]) ?? [];
    const gaps = aTimes.slice(1).map((t, i) => t - aTimes[i]).sort((x, y) => x - y);
    return {
      bFirstChunkMs: bFirstAt === null ? null : bFirstAt - bSentAt,
      bWallMs: performance.now() - t0,
      aChunksBeforeB,
      aChunks: aTimes.length,
      aMedianChunkGapMs: gaps.length > 0 ? gaps[Math.floor(gaps.length / 2)] : null,
      // B finished before A: the decodes interleaved rather than ran one after the other.
      bFinishedFirst: (times.get(ids[1]) ?? []).at(-1) < aTimes.at(-1),
      parityA: compare(a.ref.channels, ra.channels),
      parityB: compare(b.ref.channels, rb.channels),
    };
  } finally {
    tap.on = null;
  }
};

/**
 * Main-thread long tasks (over 50 ms, `PerformanceObserver` `longtask`) while `play()` streams a whole file
 * from the worker: their count and the longest, from the call to the end of the decode.
 */
window.picotoneLongTasks = async (name) => {
  const { bytes } = await loadCase(name);
  const supported = PerformanceObserver.supportedEntryTypes?.includes("longtask") === true;
  const entries = [];
  const observer = supported ? new PerformanceObserver((list) => entries.push(...list.getEntries())) : null;
  observer?.observe({ type: "longtask" });
  const context = new AudioContext({ sampleRate: 48000 });
  await context.resume();
  const silent = context.createGain();
  silent.gain.value = 0;
  silent.connect(context.destination);
  const t0 = performance.now();
  const playback = decoder.play(context, bytes, { destination: silent });
  const result = await playback.decoded;
  const t1 = performance.now();
  // Entries are delivered after the task ends; give the observer a turn.
  await sleep(100);
  observer?.disconnect();
  playback.stop();
  await context.close();
  const during = entries.filter((e) => e.startTime + e.duration >= t0 && e.startTime <= t1);
  return {
    supported,
    decodeMs: t1 - t0,
    speed: result.stats.speed,
    count: during.length,
    maxMs: during.reduce((m, e) => Math.max(m, e.duration), 0),
  };
};
/** Gaps and repeats in chunk spans `[{offset, length}]` (in arrival order) over `[start, end)`, in samples. */
function contiguity(spans, start, end) {
  let at = start;
  let gaps = 0;
  let repeats = 0;
  let breaks = 0;
  for (const { offset, length } of spans) {
    if (offset > at) gaps += offset - at;
    if (offset < at) repeats += Math.min(at, offset + length) - offset;
    if (offset !== at) breaks++;
    at = Math.max(at, offset + length);
  }
  if (at < end) gaps += end - at;
  return { gaps, repeats, breaks, covered: at - start, contiguous: gaps === 0 && repeats === 0 && at === end };
}

/** Records the protocol traffic per worker name while `run` runs. */
async function traced(run) {
  const log = [];
  tap.on = (kind, message, at, worker) =>
    log.push({
      kind,
      type: message.type,
      id: message.id,
      startSample: message.startSample,
      // A decode request's model, from its file (read before the buffer is transferred).
      model: kind === "request" && message.type === "decode" ? readPicoHeader(new Uint8Array(message.bytes)).model : message.model,
      code: message.code,
      worker,
    });
  try {
    return { value: await run(), log };
  } finally {
    tap.on = null;
  }
}

/** One decode's chunk spans, its result against the reference, and the samples around the switch. */
function lossReport(name, ref, result, spans, log, model, startSample = 0) {
  const wasmDecodes = log.filter((e) => e.kind === "request" && e.type === "decode" && e.worker === "picotone" && e.model === model);
  const switchAt = wasmDecodes[0]?.startSample ?? null;
  const audioLength = ref.channels[0].length;
  const refFrom = ref.channels.map((c) => c.subarray(startSample));
  // ±0.1 s around the first continued sample.
  const half = Math.round(0.1 * ref.rate);
  const around =
    switchAt === null
      ? null
      : (() => {
          const a = Math.max(startSample, switchAt - half);
          const b = Math.min(audioLength, switchAt + half);
          return { from: a, to: b, ...compare(ref.channels.map((c) => c.subarray(a, b)), result.channels.map((c) => c.subarray(a - startSample, b - startSample))) };
        })();
  return {
    name,
    switchAt,
    chunks: spans.length,
    contiguity: contiguity(spans, startSample, audioLength),
    parity: compare(refFrom, result.channels),
    around,
    statsBackend: result.stats.backend,
  };
}

/**
 * `auto` with the GPU device destroyed after `afterChunks` chunk messages: `play()` streams `name` through the
 * switch to WebAssembly. Reports the chunks' contiguity, the result against native (whole and around the
 * switch), the backend after, `onBackendChange` calls, and whether the GPU worker was ended. `fraction` seeks
 * (`startSample` at that fraction of the file), `layer` plays with the file's `.picol`, `loop` passes `loop: true`.
 */
window.picotoneFailover = async (name, afterChunks = 3, { fraction = 0, layer = false, loop = false } = {}) => {
  const env = await window.picotoneTest.init("auto", 0, true, "auto", { kind: "lose-device", afterChunks });
  const { bytes, info, ref } = await loadCase(name);
  const layerBytes = layer ? new Uint8Array(await (await fetch(`/test-data/${name}.picol`)).arrayBuffer()) : null;
  const startSample = Math.floor(fraction * info.audioLength);
  const spans = [];
  const context = new AudioContext({ sampleRate: 48000 });
  await context.resume();
  const silent = context.createGain();
  silent.gain.value = 0;
  silent.connect(context.destination);
  let started = null;
  const { value: result, log } = await traced(async () => {
    const playback = decoder.play(context, bytes, {
      destination: silent,
      startSample,
      loop,
      ...(layerBytes === null ? {} : { layer: layerBytes }),
      onChunk: (c) => spans.push({ offset: c.offset, length: c.length }),
    });
    const audio = await playback.decoded;
    started = await playback.started;
    playback.stop();
    return audio;
  });
  await context.close();
  return {
    ...lossReport(name, ref, result, spans, log, info.model, startSample),
    startSample,
    layered: result.stats.layered,
    playStartedMs: started,
    initialBackend: env.build.backend,
    backendAfter: decoder.build.backend,
    reasonAfter: decoder.build.reason,
    backendChanges: backendChanges.length,
    gpuTerminated: log.some((e) => e.kind === "terminate" && e.worker === "picotone-gpu"),
    wasmLoads: log.filter((e) => e.kind === "request" && e.type === "load" && e.worker === "picotone").map((e) => e.model),
  };
};

/** Two decodes running at the loss (B starts after A's first chunk); both must continue on WebAssembly. */
window.picotoneFailoverPair = async (nameA, nameB, afterChunks = 3) => {
  await window.picotoneTest.init("auto", 0, true, "auto", { kind: "lose-device", afterChunks });
  const a = await loadCase(nameA);
  const b = await loadCase(nameB);
  const spansA = [];
  const spansB = [];
  const { value, log } = await traced(async () => {
    let firstA;
    const aStarted = new Promise((resolve) => (firstA = resolve));
    const aDone = decoder.decode(a.bytes, {
      onChunk: (c) => {
        spansA.push({ offset: c.offset, length: c.length });
        firstA();
      },
    });
    await aStarted;
    const bDone = decoder.decode(b.bytes, { onChunk: (c) => spansB.push({ offset: c.offset, length: c.length }) });
    return Promise.all([aDone, bDone]);
  });
  const wasmDecodes = log.filter((e) => e.kind === "request" && e.type === "decode" && e.worker === "picotone");
  // The two files use different models, so each continuation is matched to its decode by model.
  return {
    a: lossReport(nameA, a.ref, value[0], spansA, log, a.info.model),
    b: lossReport(nameB, b.ref, value[1], spansB, log, b.info.model),
    continuations: wasmDecodes.map((e) => `${e.model}@${e.startSample}`),
    backendAfter: decoder.build.backend,
    backendChanges: backendChanges.length,
    loadedBefore: [...loaded.keys()],
    wasmLoads: log.filter((e) => e.kind === "request" && e.type === "load" && e.worker === "picotone").map((e) => e.model),
    gpuTerminated: log.some((e) => e.kind === "terminate" && e.worker === "picotone-gpu"),
  };
};

/**
 * A loss at a decode's last chunk: that decode has every sample and ends normally; the next decode finds the
 * device lost and continues (from its start) on WebAssembly.
 */
window.picotoneLossAtEnd = async (name, afterChunks) => {
  await window.picotoneTest.init("auto", 0, true, "auto", { kind: "lose-device", afterChunks });
  const { bytes, ref } = await loadCase(name);
  let chunks = 0;
  const first = await decoder.decode(bytes, { onChunk: () => chunks++ });
  const second = await decoder.decode(bytes);
  return {
    chunks,
    first: { backend: first.stats.backend, parity: compare(ref.channels, first.channels) },
    second: { backend: second.stats.backend, parity: compare(ref.channels, second.channels) },
    backendChanges: backendChanges.length,
    backendAfter: decoder.build.backend,
  };
};

/**
 * The loss lands after a decode's last chunk and before its `done` (fault `lose-before-done`): the decode
 * resolves at once with the client's stats (NaN where not measured, the layer as the chunks reported it), and
 * the next decode runs on WebAssembly.
 */
window.picotoneLossBeforeDone = async (name, layer = false) => {
  await window.picotoneTest.init("auto", 0, true, "auto", { kind: "lose-before-done" });
  const { bytes, info, ref } = await loadCase(name);
  const layerBytes = layer ? new Uint8Array(await (await fetch(`/test-data/${name}.picol`)).arrayBuffer()) : null;
  const spans = [];
  const first = await decoder.decode(bytes, {
    ...(layerBytes === null ? {} : { layer: layerBytes }),
    onChunk: (c) => spans.push({ offset: c.offset, length: c.length }),
  });
  const second = await decoder.decode(bytes, layerBytes === null ? {} : { layer: layerBytes.slice() });
  const s = first.stats;
  return {
    chunks: spans.length,
    contiguity: contiguity(spans, 0, info.audioLength),
    first: {
      backend: s.backend,
      layered: s.layered,
      layerError: s.layerError,
      unmeasured: ["cx2Ms", "networkMs", "firstChunkMemoryBytes", "memoryBytes"].filter((k) => Number.isNaN(s[k])),
      decodeMs: s.decodeMs,
      firstChunkMs: s.firstChunkMs,
      parity: compare(ref.channels, first.channels),
    },
    second: { backend: second.stats.backend, layered: second.stats.layered, parity: compare(ref.channels, second.channels) },
    backendChanges: backendChanges.length,
  };
};

/** Init that never answers (fault `no-init-reply`): `auto` falls back after the timeout, `webgpu` rejects. */
window.picotoneInitTimeout = async (backend) => {
  const t0 = performance.now();
  try {
    const env = await window.picotoneTest.init("auto", 0, true, backend, { kind: "no-init-reply" });
    return { ok: true, ms: performance.now() - t0, backend: env.build.backend, reason: env.build.reason };
  } catch (e) {
    decoder = null;
    return { ok: false, ms: performance.now() - t0, code: e?.code ?? null, message: String(e?.message ?? e) };
  }
};

/**
 * dispose() with decodes pending: `during: "switch"` disposes while `auto` starts the WebAssembly worker after a
 * loss (a decode waits for the switch); `during: "decode"` disposes a plain decode after its first chunk. Each
 * pending decode must reject with `disposed`, at once.
 */
window.picotoneDispose = async (name, during) => {
  await window.picotoneTest.init("auto", 0, true, "auto", during === "switch" ? { kind: "lose-device", afterChunks: 3 } : null);
  const { bytes } = await loadCase(name);
  let disposedAt = null;
  const settle = (p) => p.then(() => ({ code: "resolved", at: performance.now() }), (e) => ({ code: e?.code ?? String(e), at: performance.now() }));
  const { value } = await traced(async () => {
    const d = decoder;
    let firstChunk;
    const gotChunk = new Promise((resolve) => (firstChunk = resolve));
    const running = settle(d.decode(bytes, { onChunk: () => firstChunk() }));
    if (during === "switch") {
      tap.on = ((inner) => (kind, message, at, worker) => {
        inner(kind, message, at, worker);
        // The switch has started the WebAssembly worker: dispose now.
        if (kind === "request" && message.type === "init" && worker === "picotone" && disposedAt === null) {
          disposedAt = performance.now();
          d.dispose();
        }
      })(tap.on);
    } else {
      await gotChunk;
      disposedAt = performance.now();
      d.dispose();
    }
    const timeout = new Promise((resolve) => setTimeout(() => resolve({ code: "hung", at: performance.now() }), 5000));
    const r = await Promise.race([running, timeout]);
    const late = settle(d.decode(bytes));
    return { decode: r, after: await Promise.race([late, timeout]) };
  });
  decoder = null;
  return {
    disposed: disposedAt !== null,
    code: value.decode.code,
    rejectMs: disposedAt === null ? null : value.decode.at - disposedAt,
    afterDispose: value.after.code,
  };
};

/** `webgpu` (no fallback) with the same fault: the decode must reject with `device-lost`. */
window.picotoneLossWebgpu = async (name, afterChunks = 3) => {
  await window.picotoneTest.init("auto", 0, true, "webgpu", { kind: "lose-device", afterChunks });
  const { bytes } = await loadCase(name);
  let chunks = 0;
  try {
    await decoder.decode(bytes, { onChunk: () => chunks++ });
    return { rejected: false, code: null, message: null, chunks, backendAfter: decoder.build.backend };
  } catch (e) {
    return { rejected: true, code: e?.code ?? null, message: String(e?.message ?? e), chunks, backendAfter: decoder.build.backend };
  }
};

/**
 * A cancel during the switch: the decode is aborted from `onBackendChange` (the WebAssembly worker is up and
 * holds the models, the continuation not yet sent). It must reject with `cancelled` and send no continuation;
 * a decode after it must work on WebAssembly.
 */
window.picotoneCancelSwitch = async (name, afterChunks = 3) => {
  await window.picotoneTest.init("auto", 0, true, "auto", { kind: "lose-device", afterChunks });
  const { bytes, ref } = await loadCase(name);
  const controller = new AbortController();
  hooks.onBackendChange = () => controller.abort();
  let code = null;
  const { log } = await traced(async () => {
    try {
      await decoder.decode(bytes, { signal: controller.signal });
    } catch (e) {
      code = e?.code ?? String(e);
    }
    await sleep(300);
  });
  hooks.onBackendChange = null;
  const after = await decoder.decode(bytes);
  return {
    code,
    backendChanges: backendChanges.length,
    continuationsSent: log.filter((e) => e.kind === "request" && e.type === "decode" && e.worker === "picotone").length,
    afterBackend: after.stats.backend,
    afterParity: compare(ref.channels, after.channels),
  };
};
/**
 * The HQ helper workers on (the defaults) and off (`hqWorkers: { cx2: 0, render: 0 }`), each in its own
 * `webgpu` decoder: every case decoded whole and from each start must give the same samples, bit for bit.
 * A start under 1 is a fraction of the file. Both decoders stay until {@link picotoneHqHelpersDispose}, so the
 * runner can count their workers.
 */
let helperPair = [];

/** A `webgpu` decoder with `hqWorkers` (null: the defaults) and an optional test fault. */
const makeGpu = (hqWorkers, fault) =>
  PicotoneDecoder.create({
    baseUrl: "./picotone/",
    modelsUrl: "./models/",
    backend: "webgpu",
    cacheName: null,
    ...(hqWorkers ? { hqWorkers } : {}),
    ...(fault ? { fault } : {}),
  });

/** Whether two planar outputs are the same, bit for bit (the first `n` samples of each channel, if given). */
const sameBits = (a, b, n) =>
  a.length === b.length &&
  a.every((x, c) => {
    const y = b[c];
    const len = n ?? x.length;
    if (n === undefined ? x.length !== y.length : x.length < n || y.length < n) return false;
    const p = new Uint32Array(x.buffer, x.byteOffset, len);
    const q = new Uint32Array(y.buffer, y.byteOffset, len);
    for (let i = 0; i < len; i++) if (p[i] !== q[i]) return false;
    return true;
  });

/** The default helper count of each kind here. */
const defaultHelpers = () => Math.min(2, Math.max(0, navigator.hardwareConcurrency - 2));

/** Resolves once `test(decoder.build)` holds (polled every 5 ms), with the ms waited; rejects after `ms`. */
async function untilBuild(decoder, test, ms = 15000) {
  const t0 = performance.now();
  while (!test(decoder.build)) {
    if (performance.now() - t0 > ms) throw new Error(`build not reached within ${ms} ms: ${decoder.build.reason}`);
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
  return performance.now() - t0;
}
const helpersUp = (want) => (b) => b.hqWorkers.cx2 === want.cx2 && b.hqWorkers.render === want.render;

/** Decodes and keeps every chunk, also when the decode fails: `{ channels, error }`. */
async function decodeKeeping(decoder, bytes, opts = {}) {
  const chunks = [];
  let error = null;
  try {
    await decoder.decode(bytes, { ...opts, onChunk: (c) => chunks.push(c.channels.map((x) => x.slice())) });
  } catch (e) {
    error = e instanceof Error ? e.message : String(e);
  }
  const C = chunks[0]?.length ?? 0;
  const channels = Array.from({ length: C }, (_, c) => {
    const out = new Float32Array(chunks.reduce((n, ch) => n + ch[c].length, 0));
    let at = 0;
    for (const ch of chunks) {
      out.set(ch[c], at);
      at += ch[c].length;
    }
    return out;
  });
  return { channels, error };
}

window.picotoneHqHelpers = async (cases, starts) => {
  const on = await makeGpu(null);
  const off = await makeGpu({ cx2: 0, render: 0 });
  helperPair = [on, off];
  const same = (a, b) => sameBits(a, b);
  try {
    await on.loadModel("dac44");
    await off.loadModel("dac44");
    // The helpers start in the background; this check wants them up.
    const want = defaultHelpers();
    await untilBuild(on, helpersUp({ cx2: want, render: want }));
    const rows = [];
    for (const { name, layer } of cases) {
      const bytes = new Uint8Array(await (await fetch(`/test-data/${name}.pico`)).arrayBuffer());
      const layerBytes = layer ? new Uint8Array(await (await fetch(`/test-data/${name}.picol`)).arrayBuffer()) : undefined;
      const n = readPicoHeader(bytes).audioLength;
      for (const s of starts) {
        const startSample = Math.min(n - 1, s < 1 ? Math.floor(s * n) : s);
        const opts = { startSample, ...(layerBytes ? { layer: layerBytes } : {}) };
        const a = await on.decode(bytes, opts);
        const b = await off.decode(bytes, opts);
        rows.push({
          name,
          startSample,
          same: same(a.channels, b.channels),
          samples: a.channels[0]?.length ?? 0,
          layered: [a.stats.layered, b.stats.layered],
          helperMemoryBytes: a.stats.helperMemoryBytes,
        });
      }
    }
    return { on: on.build, off: off.build, hardwareConcurrency: navigator.hardwareConcurrency, rows };
  } catch (e) {
    window.picotoneHqHelpersDispose();
    throw e;
  }
};
window.picotoneHqHelpersDispose = () => {
  for (const d of helperPair) d.dispose();
  helperPair = [];
};

/**
 * Startup with and without the HQ helpers, alternating, `runs` times each: ms from `create()` to `ready`, the
 * first chunk of a decode of `name` started right after `loadModel` (with the helpers in use at that moment),
 * and the ms from `create()` until each kind is in use (render: started; cx2: started and holding the tables).
 */
window.picotoneHqStartup = async (name, runs, variants = [null, { cx2: 0, render: 0 }]) => {
  const bytes = new Uint8Array(await (await fetch(`/test-data/${name}.pico`)).arrayBuffer());
  const rows = [];
  const V = variants.length;
  for (let r = 0; r < V * (runs + 1); r++) {
    // Warm-up first (one of each), then in turn.
    const variant = r % V;
    const counts = variants[variant];
    const want = { cx2: counts?.cx2 ?? defaultHelpers(), render: counts?.render ?? defaultHelpers() };
    const helpers = want.cx2 + want.render > 0;
    const t0 = performance.now();
    const d = await makeGpu(counts);
    const readyMs = performance.now() - t0;
    const seen = { render: null, cx2: null };
    let watching = helpers;
    const watch = (async () => {
      while (watching && (seen.render === null || seen.cx2 === null)) {
        if (seen.render === null && want.render > 0 && d.build.hqWorkers.render === want.render) seen.render = performance.now() - t0;
        if (seen.cx2 === null && want.cx2 > 0 && d.build.hqWorkers.cx2 === want.cx2) seen.cx2 = performance.now() - t0;
        if ((want.render === 0 || seen.render !== null) && (want.cx2 === 0 || seen.cx2 !== null)) break;
        if (performance.now() - t0 > 15000) break;
        await new Promise((resolve) => setTimeout(resolve, 2));
      }
    })();
    await d.loadModel("dac44");
    const loadedMs = performance.now() - t0;
    const atDecode = { ...d.build.hqWorkers };
    const t1 = performance.now();
    let first = -1;
    const res = await d.decode(bytes, { onChunk: () => { if (first < 0) first = performance.now() - t1; } });
    await watch;
    watching = false;
    if (r >= V) {
      rows.push({
        variant,
        helpers,
        readyMs,
        loadedMs,
        atDecode,
        firstChunkMs: res.stats.firstChunkMs,
        firstChunkWallMs: first,
        speed: res.stats.speed,
        renderUpMs: seen.render,
        cx2UpMs: seen.cx2,
      });
    }
    d.dispose();
  }
  return { want: defaultHelpers(), rows };
};

/**
 * A copy of `/test-data/<name>.pico` with one payload byte of the Ogg page at fraction `at` of its pages
 * flipped: the page fails its CRC, so the decode fails when it reaches that page.
 */
async function damagedCopy(name, at) {
  const bytes = new Uint8Array(await (await fetch(`/test-data/${name}.pico`)).arrayBuffer());
  const pages = [];
  for (let i = 0; i + 4 <= bytes.length; i++) {
    if (bytes[i] === 0x4f && bytes[i + 1] === 0x67 && bytes[i + 2] === 0x67 && bytes[i + 3] === 0x53) pages.push(i);
  }
  const page = pages[Math.floor(pages.length * at)];
  const copy = bytes.slice();
  copy[page + 27 + copy[page + 26] + 5] ^= 0x5a;
  return { bytes, copy, pages: pages.length, page: Math.floor(pages.length * at) };
}

/**
 * A damaged page near the end of each file in `names`: helpers on and off must deliver the same samples (the
 * prefix of the undamaged file's decode, bit for bit) and fail with the same error.
 */
window.picotoneHqDamaged = async (names, at) => {
  const want = defaultHelpers();
  const on = await makeGpu(null);
  const off = await makeGpu({ cx2: 0, render: 0 });
  try {
    await on.loadModel("dac44");
    await off.loadModel("dac44");
    await untilBuild(on, helpersUp({ cx2: want, render: want }));
    const rows = [];
    for (const name of names) {
      const { bytes, copy, pages, page } = await damagedCopy(name, at);
      const whole = await off.decode(bytes);
      const a = await decodeKeeping(on, copy);
      const b = await decodeKeeping(off, copy);
      const n = a.channels[0]?.length ?? 0;
      rows.push({
        name,
        pages,
        page,
        samplesOn: n,
        samplesOff: b.channels[0]?.length ?? 0,
        audioLength: whole.channels[0].length,
        errorOn: a.error,
        errorOff: b.error,
        same: sameBits(a.channels, b.channels),
        // Nothing before the error (the first window holds the page) counts as the undamaged prefix.
        prefix: n === 0 || sameBits(a.channels, whole.channels, n),
      });
    }
    return { build: on.build, rows };
  } finally {
    on.dispose();
    off.dispose();
  }
};

/**
 * The helper test faults. `no-start`: a kind whose workers never answer init leaves create() as fast and
 * decodes right away, and after the helpers' timeout that kind is off (the build says so) and decodes still
 * equal those without helpers. `crash`: with `counts` helpers, two decodes run at once while the first worker
 * of a kind crashes: one fails, the other equals the decode without helpers, the build shows the worker gone,
 * and a later decode is right again.
 */
window.picotoneHqFaults = async (a, b) => {
  const want = defaultHelpers();
  const off = await makeGpu({ cx2: 0, render: 0 });
  await off.loadModel("dac44");
  const fetchBytes = async (n) => new Uint8Array(await (await fetch(`/test-data/${n}.pico`)).arrayBuffer());
  const bytesA = await fetchBytes(a);
  const bytesB = await fetchBytes(b);
  const refA = await off.decode(bytesA);
  const refB = await off.decode(bytesB);
  const out = { want, noStart: [], crash: [], counts: null };
  try {
    // A bad count turns only its own kind off.
    {
      const d = await makeGpu({ cx2: 1.5, render: 1 });
      try {
        await d.loadModel("dac44");
        await untilBuild(d, helpersUp({ cx2: 0, render: 1 }));
        out.counts = { build: d.build, same: sameBits((await d.decode(bytesA)).channels, refA.channels) };
      } finally {
        d.dispose();
      }
    }
    for (const helper of ["cx2", "render"]) {
      const t0 = performance.now();
      const d = await makeGpu(null, { kind: "helper-no-start", helper });
      const readyMs = performance.now() - t0;
      try {
        await d.loadModel("dac44");
        const early = await d.decode(bytesA);
        const other = helper === "cx2" ? "render" : "cx2";
        await untilBuild(d, (x) => x.reason.includes(`the ${helper} workers did not start`) && x.hqWorkers[other] === want);
        // From create(): the helpers' start timeout.
        const offAfterMs = performance.now() - t0;
        const late = await d.decode(bytesA);
        out.noStart.push({
          helper,
          readyMs,
          offAfterMs,
          build: d.build,
          earlySame: sameBits(early.channels, refA.channels),
          lateSame: sameBits(late.channels, refA.channels),
        });
      } finally {
        d.dispose();
      }
    }
    for (const helper of ["cx2", "render"]) {
      for (const n of [want, 1]) {
        if (n < 1) continue;
        const counts = { cx2: n, render: n };
        const d = await makeGpu(counts, { kind: "helper-crash", helper, after: 3 });
        try {
          await d.loadModel("dac44");
          await untilBuild(d, helpersUp(counts));
          const [ra, rb] = await Promise.allSettled([d.decode(bytesA), d.decode(bytesB)]);
          const results = [
            { name: a, r: ra, ref: refA },
            { name: b, r: rb, ref: refB },
          ].map(({ name, r, ref }) => ({
            name,
            ok: r.status === "fulfilled",
            error: r.status === "rejected" ? String(r.reason?.message ?? r.reason) : null,
            same: r.status === "fulfilled" ? sameBits(r.value.channels, ref.channels) : null,
          }));
          const left = { ...counts, [helper]: n - 1 };
          await untilBuild(d, helpersUp(left), 3000);
          const after = await d.decode(bytesA);
          out.crash.push({
            helper,
            counts,
            results,
            build: d.build,
            afterSame: sameBits(after.channels, refA.channels),
          });
        } finally {
          d.dispose();
        }
      }
    }
    // A cx2 worker that crashes while the tables load: the others go on without it.
    {
      const counts = { cx2: 2, render: 1 };
      const d = await makeGpu(counts, { kind: "helper-crash", helper: "cx2", after: -1 });
      try {
        await d.loadModel("dac44");
        await untilBuild(d, helpersUp({ cx2: 1, render: 1 }));
        out.tablesCrash = { build: d.build, same: sameBits((await d.decode(bytesA)).channels, refA.channels) };
      } finally {
        d.dispose();
      }
    }
    // A failed table load: cx2 waits (and runs here) until the next dac44 load, which tries again.
    {
      const d = await makeGpu(null, { kind: "helper-tables-fail", times: 1 });
      try {
        await d.loadModel("dac44");
        await untilBuild(d, (x) => x.reason.includes("could not load the tables") && x.hqWorkers.render === want);
        const failed = d.build;
        const early = await d.decode(bytesA);
        await d.loadModel("dac44");
        await untilBuild(d, helpersUp({ cx2: want, render: want }));
        const late = await d.decode(bytesA);
        out.tablesFail = {
          failed,
          build: d.build,
          earlySame: sameBits(early.channels, refA.channels),
          lateSame: sameBits(late.channels, refA.channels),
        };
      } finally {
        d.dispose();
      }
    }
    return out;
  } finally {
    off.dispose();
  }
};
window.picotoneReady = true;
