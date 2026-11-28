// A/B bench of the WebGPU backend: decoders that differ in their GPU worker script or HQ helper workers, run
// alternately on the same files (from test/run.mjs's test folder), whole and from a seek to 37%.
//
//   node test/bench.mjs [--variants on=gpu-worker.js,off=gpu-worker.js:0:0] [--runs 4]
//                       [--cases stereo_music_75s,hq_stereo_q9_30s,hq_stereo_q5_30s] [--out file.json] [--timeout-min 20]
//
// A variant is `label=<worker script in www/picotone>[:<cx2>:<render>]`; the counts set `hqWorkers` (unset:
// the defaults). Run it under web/tools/lock.mjs after test/run.mjs has made the files. Prints each decode,
// then per case and variant the median [min-max] speed, first chunk and first chunk after the seek, the
// helpers' peak WebAssembly memory and whether every decode of a case gave the same samples in all variants.

import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import puppeteer from "puppeteer-core";

const here = dirname(fileURLToPath(import.meta.url));
const wasmDir = resolve(here, "..");
const arg = (name, fallback) => {
  const i = process.argv.indexOf(name);
  return i >= 0 ? process.argv[i + 1] : fallback;
};
const variants = arg("--variants", "on=gpu-worker.js,off=gpu-worker.js:0:0")
  .split(",")
  .map((v) => {
    const [label, spec] = [v.slice(0, v.indexOf("=")), v.slice(v.indexOf("=") + 1)];
    const [worker, cx2, render] = spec.split(":");
    return [label, worker, cx2 === undefined ? null : { cx2: Number(cx2), render: Number(render ?? cx2) }];
  });
const runs = Number(arg("--runs", "4"));
const cases = arg("--cases", "stereo_music_75s,hq_stereo_q9_30s,hq_stereo_q5_30s").split(",");
const out = arg("--out", null);
const SEEK = 0.37;
const dir = process.env.PICOTONE_TEST_DIR ?? join(tmpdir(), "picotone-wasm-test");
const killer = setTimeout(
  () => {
    console.log("bench: overall timeout");
    process.exit(3);
  },
  Number(arg("--timeout-min", process.env.PICOTONE_TIMEOUT_MIN ?? "20")) * 60_000,
);

const server = await new Promise((ok, bad) => {
  const child = spawn(process.execPath, [join(wasmDir, "serve.mjs"), "--port", "0", "--extra", dir], { stdio: ["ignore", "pipe", "inherit"] });
  child.stdout.on("data", (d) => {
    const m = /http:\/\/[^ ]+:(\d+)\//.exec(String(d));
    if (m) ok({ child, url: `http://127.0.0.1:${m[1]}/` });
  });
  child.on("exit", (code) => bad(new Error(`server exited ${code}`)));
});
const browser = await puppeteer.launch({
  executablePath: process.env.CHROME_PATH ?? "C:/Program Files/Google/Chrome/Application/chrome.exe",
  headless: true,
  args: ["--no-first-run", "--mute-audio", "--enable-unsafe-webgpu", "--enable-features=Vulkan", "--disable-gpu-sandbox", "--ignore-gpu-blocklist"],
  protocolTimeout: 300_000,
});
const all = [];
try {
  const page = await browser.newPage();
  page.on("console", (m) => {
    if (m.type() === "error") console.log("[page]", m.text());
  });
  page.on("pageerror", (e) => console.log("[page error]", e.message));
  await page.goto(`${server.url}bench.html`);
  await page.waitForFunction(() => window.bench !== undefined);
  const builds = await page.evaluate((v) => window.bench.init(v), variants);
  for (const [label, worker] of variants) {
    const h = builds[label];
    console.log(`${label}: ${worker}, HQ helpers ${h === null ? "unknown (no build.hqWorkers)" : `${h.cx2} cx2 + ${h.render} render`}`);
  }
  // Warm-up: one decode of each case per variant.
  for (const c of cases) for (const [label] of variants) await page.evaluate((l, n) => window.bench.run(l, n), label, c);
  for (let r = 0; r < runs; r++) {
    // Alternating: the variants' order flips every run.
    const order = r % 2 === 0 ? variants : [...variants].reverse();
    for (const c of cases) {
      for (const [label] of order) {
        for (const start of [0, SEEK]) {
          const res = await page.evaluate((l, n, s) => window.bench.run(l, n, s), label, c, start);
          all.push({ run: r, seek: start !== 0, ...res });
          console.log(
            `${r} ${label.padEnd(8)} ${c.padEnd(18)} ${start === 0 ? "whole" : `seek ${res.startSample}`.padEnd(5)} ` +
              `speed ${res.speed.toFixed(1).padStart(5)}x first ${res.firstChunkMs.toFixed(0).padStart(4)} ms hash ${res.hash}`,
          );
        }
      }
    }
  }
  await page.evaluate(() => window.bench.dispose());
} finally {
  await browser.close().catch(() => {});
  server.child.kill();
  clearTimeout(killer);
}
const med = (a) => {
  const s = [...a].sort((x, y) => x - y);
  const n = s.length;
  return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
};
const span = (a, digits) => `${med(a).toFixed(digits)} [${Math.min(...a).toFixed(digits)}-${Math.max(...a).toFixed(digits)}]`;
console.log("\nsummary: median [min-max]");
for (const c of cases) {
  const same = [false, true].every((seek) => new Set(all.filter((x) => x.name === c && x.seek === seek).map((x) => x.hash)).size === 1);
  for (const [label] of variants) {
    const whole = all.filter((x) => x.name === c && x.label === label && !x.seek);
    const seek = all.filter((x) => x.name === c && x.label === label && x.seek);
    const memory = whole[0]?.helperMemoryBytes.map((_, k) => Math.max(...[...whole, ...seek].map((x) => x.helperMemoryBytes[k] ?? 0)) / 1048576) ?? [];
    console.log(
      `${c.padEnd(18)} ${label.padEnd(8)} speed ${span(whole.map((x) => x.speed), 1)}x  first ${span(whole.map((x) => x.firstChunkMs), 0)} ms  ` +
        `seek first ${span(seek.map((x) => x.firstChunkMs), 0)} ms  helper memory ${memory.length ? memory.map((m) => m.toFixed(1)).join("/") + " MiB" : "-"}  ` +
        `${same ? "same output" : "OUTPUT DIFFERS"}`,
    );
  }
}
if (out) writeFileSync(out, JSON.stringify(all));
