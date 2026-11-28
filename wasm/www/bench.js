// Page of test/bench.mjs: A/B of GPU worker variants. window.bench.init(variants), then
// window.bench.run(label, name, startSample).
import { PicotoneDecoder } from "./picotone/picotone.js";

const decoders = new Map();
const files = new Map();

/** FNV-1a over the samples' bits: equal hashes mean (almost surely) identical output. */
function fnv(channels) {
  let h = 0x811c9dc5;
  for (const ch of channels) {
    const u = new Uint32Array(ch.buffer, ch.byteOffset, ch.length);
    for (let i = 0; i < u.length; i++) h = Math.imul(h ^ u[i], 0x01000193) >>> 0;
  }
  return h.toString(16);
}

async function bytesOf(url) {
  let bytes = files.get(url);
  if (!bytes) {
    bytes = new Uint8Array(await (await fetch(url)).arrayBuffer());
    files.set(url, bytes);
  }
  return bytes;
}

window.bench = {
  /** `variants`: `[label, worker script, hqWorkers or null]`. */
  async init(variants) {
    const builds = {};
    for (const [label, worker, hqWorkers] of variants) {
      const d = await PicotoneDecoder.create({
        baseUrl: "./picotone/",
        modelsUrl: "./models/",
        backend: "webgpu",
        cacheName: null,
        gpuWorkerUrl: `./picotone/${worker}`,
        ...(hqWorkers ? { hqWorkers } : {}),
      });
      await d.loadModel("dac44");
      await d.loadModel("encodec_48khz");
      await d.loadModel("encodec_24khz");
      decoders.set(label, d);
      builds[label] = d.build.hqWorkers ?? null;
    }
    return builds;
  },
  /** Decodes `/test-data/<name>.pico` (with its `.picol` when the name says `layered`) from `start` (under 1: a fraction). */
  async run(label, name, start = 0) {
    const bytes = await bytesOf(`/test-data/${name}.pico`);
    const layer = name.includes("layered") ? await bytesOf(`/test-data/${name}.picol`) : undefined;
    const { readPicoHeader } = await import("./picotone/pico-header.js");
    const length = readPicoHeader(bytes).audioLength;
    const startSample = start < 1 ? Math.floor(start * length) : Math.min(start, length - 1);
    const r = await decoders.get(label).decode(bytes, { startSample, ...(layer ? { layer } : {}) });
    const s = r.stats;
    return { label, name, startSample, speed: s.speed, firstChunkMs: s.firstChunkMs, cx2Ms: s.cx2Ms, helperMemoryBytes: s.helperMemoryBytes ?? [], hash: fnv(r.channels) };
  },
  dispose() {
    for (const d of decoders.values()) d.dispose();
    decoders.clear();
  },
};
