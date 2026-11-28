// Runs the HQ network (web/src/hq/network.ts) in headless Chrome against `picotone dev hq-head` dumps.
//
// Usage: node tools/test-hq-kernels.mjs [--dir <dir>] [--exe <picotone.exe>] [--chrome <path>] [--headful]
//                                       [--only a,b] [--no-build] [--force-refs] [--timeout-min 15]
//                                       [--case-timeout-s 120] [--allow-software]
// Builds the bundles (tools/build.mjs) and the references (tools/make-hq-kernel-refs.mjs, skipped when up to
// date) first. Takes the lock (tools/lock.mjs).
// Fails (exit 1) when a head or gain output is under 100 dB, when the GPU runs the post-filter where the
// reference has no gains or the reverse, on a validation or out-of-memory error, when a repeated window
// differs from its first run, when the 722-row stereo window takes over 150 ms (median of 5), when the
// shaders' choice of builtin or ported exp/pow disagrees with the accuracy probe, or on a software adapter.

import { spawnSync } from 'node:child_process';
import { writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import puppeteer from 'puppeteer-core';
import { startServer } from './serve.mjs';
import { withLock } from './lock.mjs';
import { CaseTimeout, closePage, optionNumber, startGuard, timeoutMin } from './run-guard.mjs';
import { DEFAULT_KERNEL_DIR, makeHqKernelRefs } from './make-hq-kernel-refs.mjs';

const args = process.argv.slice(2);
const opt = (name, dflt) => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : dflt;
};
const webRoot = resolve(import.meta.dirname, '..');
const dir = resolve(opt('--dir', DEFAULT_KERNEL_DIR));
const chrome = opt('--chrome', process.env.CHROME_PATH ?? 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe');
const only = opt('--only', '').split(',').filter(Boolean);
const GATE_DB = 100;
const PROBE_LIMIT = 1e-6;
const TIME_GATE_MS = 150;

let failed = false;
const fail = (msg) => {
  console.error(`FAIL ${msg}`);
  failed = true;
};

let guard;
await withLock(async () => {
  guard = startGuard({ timeoutMin: timeoutMin(15), caseTimeoutS: optionNumber('--case-timeout-s', 120) });
  if (!args.includes('--no-build')) {
    const b = spawnSync(process.execPath, [join(webRoot, 'tools', 'build.mjs')], { stdio: 'inherit', cwd: webRoot });
    if (b.status !== 0) throw new Error('build failed');
  }
  const exe = opt('--exe', undefined);
  let cases = await makeHqKernelRefs({ dir, ...(exe ? { exe: resolve(exe) } : {}), force: args.includes('--force-refs') });
  if (only.length) cases = cases.filter((c) => only.some((o) => c.name.includes(o)));

  const port = 8000 + Math.floor(Math.random() * 1000);
  const server = await startServer({ port, dataDir: dir });
  guard.onAbort(() => server.close());
  const browser = await puppeteer.launch({
    executablePath: chrome,
    headless: !args.includes('--headful'),
    args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--disable-gpu-sandbox', '--ignore-gpu-blocklist', '--no-first-run'],
    protocolTimeout: 30 * 60 * 1000,
  });
  guard.onAbort(() => browser.close());
  const openPage = async () => {
    const page = await browser.newPage();
    page.on('console', (m) => console.log(`[page] ${m.text()}`));
    page.on('pageerror', (e) => console.log(`[page error] ${e.message}`));
    await page.goto(`http://127.0.0.1:${port}/test/hq-kernels.html`);
    await page.waitForFunction(() => typeof window.runHqKernelCase === 'function', { timeout: 30000 });
    return page;
  };
  const report = { adapter: null, probe: null, results: [] };
  try {
    let page = await openPage();
    const adapter = await page.evaluate(async () => {
      const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (!a) return null;
      const i = a.info;
      return { description: `${i.vendor} ${i.architecture} ${i.description}`.trim(), isFallbackAdapter: typeof i.isFallbackAdapter === 'boolean' ? i.isFallbackAdapter : null };
    });
    report.adapter = adapter;
    console.log(`adapter: ${adapter?.description} (isFallbackAdapter: ${adapter?.isFallbackAdapter})`);
    if (adapter?.isFallbackAdapter !== false) {
      if (!args.includes('--allow-software')) {
        fail('the adapter is not a confirmed hardware adapter; use --allow-software to run anyway');
        return;
      }
      console.warn('warning: not a confirmed hardware adapter (--allow-software)');
    }

    const probe = await guard.withCaseTimeout(page.evaluate(() => window.runHqProbe()), 'probe');
    report.probe = probe;
    const fmt = (v) => v.toExponential(2);
    console.log(
      `builtin probe (${probe.n} values, max relative error): exp ${fmt(probe.expBuiltin)} (ported ${fmt(probe.expPorted)}), ` +
        `pow(x, -0.7) ${fmt(probe.powBuiltin)} (ported ${fmt(probe.powPorted)}), sqrt ${fmt(probe.sqrtBuiltin)}`,
    );
    const needPort = probe.expBuiltin > PROBE_LIMIT || probe.powBuiltin > PROBE_LIMIT;
    console.log(`PF_FEAT: ${probe.portedInUse ? 'ported exp_parts and exp(-0.7 log x)' : 'builtin exp and pow'}; the probe ${needPort ? 'requires the ported functions' : 'allows the builtins'}`);
    if (needPort !== probe.portedInUse) fail(`PF_FEAT_PORTED is ${probe.portedInUse}, but the probe says ${needPort}`);
    if (probe.sqrtBuiltin > PROBE_LIMIT) fail(`sqrt's error ${fmt(probe.sqrtBuiltin)} is over ${PROBE_LIMIT}`);
    // Reported, not gated: exp(-0.7 log x) inherits the builtin log's error.
    if (needPort && (probe.expPorted > PROBE_LIMIT || probe.powPorted > PROBE_LIMIT)) console.log(`note: a ported function is over ${PROBE_LIMIT} too`);

    const rows = [];
    for (const c of cases) {
      let r;
      try {
        r = await guard.withCaseTimeout(page.evaluate((cc) => window.runHqKernelCase(cc), c), c.name);
      } catch (e) {
        fail(`${c.name}: ${e.message}`);
        if (e instanceof CaseTimeout) {
          await closePage(page, browser);
          page = await openPage();
        }
        continue;
      }
      report.results.push(r);
      if (r.error) {
        fail(`${c.name}: ${r.error}`);
        continue;
      }
      r.channels.forEach((ch, i) => {
        rows.push({
          case: c.name + (c.again ? ' (again)' : ''),
          ch: i,
          q: c.items[i].codebooks,
          frames: r.frames,
          'head dB': ch.headDb.toFixed(1),
          'head max': ch.headMaxAbs.toExponential(1),
          'gains dB': ch.gainsDb === null ? '-' : ch.gainsDb.toFixed(1),
          'gains max': ch.gainsMaxAbs === null ? '-' : ch.gainsMaxAbs.toExponential(1),
          'vs prev': r.vsPreviousMaxAbs === undefined ? '' : r.vsPreviousMaxAbs.toExponential(1),
          'median ms': r.medianMs === undefined ? '' : r.medianMs.toFixed(1),
        });
        if (!(ch.headDb >= GATE_DB)) fail(`${c.name} ch ${i}: head ${ch.headDb.toFixed(1)} dB < ${GATE_DB}`);
        if (ch.gainsOut !== ch.gainsRef) fail(`${c.name} ch ${i}: gains ${ch.gainsOut ? 'computed' : 'absent'} on the GPU, ${ch.gainsRef ? 'present' : 'absent'} in the reference`);
        if (ch.gainsOut && ch.gainsRef && !(ch.gainsDb >= GATE_DB)) fail(`${c.name} ch ${i}: gains ${ch.gainsDb?.toFixed(1)} dB < ${GATE_DB}`);
      });
      if (c.again && r.vsPreviousMaxAbs !== 0) fail(`${c.name}: the repeated window differs from its first run by ${r.vsPreviousMaxAbs}`);
      if (r.medianMs !== undefined) {
        console.log(`${c.name}: ${r.timesMs.map((t) => t.toFixed(1)).join(', ')} ms (median ${r.medianMs.toFixed(1)}), GPU ${r.gpuMB.toFixed(1)} MB`);
        if (!(r.medianMs <= TIME_GATE_MS)) fail(`${c.name}: median ${r.medianMs.toFixed(1)} ms > ${TIME_GATE_MS} ms`);
      }
    }
    console.table(rows);
    writeFileSync(join(dir, 'hq-kernels-report.json'), JSON.stringify(report, null, 1));
    console.log(failed ? 'hq kernels: FAILED' : `hq kernels: all ${rows.length} channel outputs >= ${GATE_DB} dB`);
  } finally {
    await Promise.race([browser.close(), new Promise((ok) => setTimeout(ok, 15000))]).catch(() => {});
    try {
      browser.process()?.kill();
    } catch {
      /* gone */
    }
    server.close();
  }
}, { timeoutMin: timeoutMin(15) });
guard?.stop();
process.exit(failed ? 1 : 0);
