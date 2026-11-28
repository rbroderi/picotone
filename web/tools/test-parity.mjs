// Runs the WebGPU decoder in headless Chrome against the Rust reference decodes.
//
// Usage: node tools/test-parity.mjs [--dir <test dir>] [--chrome <path>] [--headful] [--only a,b]
//                                   [--timeout-min 30] [--case-timeout-s 300] [--allow-software] [--samples]
//                                   [--hq-workers <cx2>,<render>]
// Needs the outputs of tools/make-refs.mjs and a build (npm run build). `--only` keeps the cases whose name
// contains any of the comma-separated words. `--samples` is for cases from the samples folder (make-refs
// must have been run with it too: cases.json holds what it made). `--hq-workers` sets the HQ helper workers
// (cx2 page workers, render workers; default as in the GPU worker, `0,0` for none).
// Takes the lock (tools/lock.mjs). One page.evaluate per case and weight type; a case that takes longer than
// --case-timeout-s closes its page and fails. The whole run is stopped after --timeout-min (exit 3).
// Fails (exit 1) when an f32 case, raw reference, seek or window is under its gate, or when the adapter is a
// software one (override with --allow-software).

import { readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import puppeteer from 'puppeteer-core';
import { startServer } from './serve.mjs';
import { DEFAULT_TEST_DIR as DEFAULT_DIR } from './paths.mjs';
import { withLock } from './lock.mjs';
import { CaseTimeout, closePage, optionNumber, startGuard, timeoutMin } from './run-guard.mjs';

const args = process.argv.slice(2);
const opt = (name, dflt) => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : dflt;
};
const dir = resolve(opt('--dir', DEFAULT_DIR));
const chrome = opt('--chrome', process.env.CHROME_PATH ?? 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe');
const only = opt('--only', '')
  .split(',')
  .filter(Boolean);
const allowSoftware = args.includes('--allow-software');
const hqWorkersArg = opt('--hq-workers', null);
const hqWorkers = hqWorkersArg === null ? null : (([cx2, render]) => ({ cx2, render }))(hqWorkersArg.split(',').map(Number));
if (hqWorkers !== null && ![hqWorkers.cx2, hqWorkers.render].every((n) => Number.isInteger(n) && n >= 0)) {
  console.error(`--hq-workers takes <cx2>,<render>, not ${hqWorkersArg}`);
  process.exit(2);
}
/** f32 gate for EnCodec whole decodes: every baseline f32 case measured >= 118.8 dB, so the plan's 96 dB applies. */
const THRESHOLD_DB = 96;
/** Gate for HQ, raw references, seeks against a reference and windows. */
const HQ_THRESHOLD_DB = 96;
const DTYPES = ['f32', 'f16'];
/** Seeks returning fewer samples than this are gated on identity with the whole decode, not on SNR. */
const SHORT_SEEK = 4096;
/**
 * SNR floor vs native of a sensitive window (the case file's `sensitive: true`). The shipping wasm decoder is at
 * 73.0 dB on the one there is (ravel_bolero_fast_q3 at 0.81 N); the GPU must stay above 80 dB there. The
 * bit-identity check against the GPU's own decode from 0 is kept as well, but it says nothing about parity.
 */
const SENSITIVE_DB = 80;

let cases = JSON.parse(readFileSync(join(dir, 'cases.json'), 'utf8'));
if (only.length) cases = cases.filter((c) => only.some((o) => c.name.includes(o)));
if (cases.length === 0) {
  console.error('no cases selected');
  process.exit(2);
}

let guard;
let failed = false;
const skipped = [];
/** f32 checks under the SNR gate that passed by the short-seek or sensitive-window rule. */
const underRule = { short: 0, sensitive: 0 };
/** Checks inside a case that could not run (each says why). */
const checksSkipped = [];
const rows = [];
const allResults = [];
const loads = [];
let adapter = null;

await withLock(async () => {
  // The clock starts once the lock is held.
  guard = startGuard({ timeoutMin: timeoutMin(30), caseTimeoutS: optionNumber('--case-timeout-s', 300) });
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

  async function openPage() {
    const page = await browser.newPage();
    page.on('console', (m) => console.log(`[page] ${m.text()}`));
    page.on('pageerror', (e) => console.log(`[page error] ${e.message}`));
    await page.goto(`http://127.0.0.1:${port}/test/parity.html`);
    await page.waitForFunction(() => typeof window.runCase === 'function', { timeout: 30000 });
    const helpers = await page.evaluate((c) => window.useHqWorkers(c), hqWorkers);
    console.log(helpers.summary);
    if (hqWorkers !== null && (helpers.cx2 !== hqWorkers.cx2 || helpers.render !== hqWorkers.render)) {
      throw new Error(`asked for ${hqWorkers.cx2} cx2 and ${hqWorkers.render} render workers, got ${helpers.cx2} and ${helpers.render}`);
    }
    return page;
  }

  try {
    let page = await openPage();
    adapter = await page.evaluate(() => window.adapterInfo());
    console.log(`adapter: ${adapter.description} (isFallbackAdapter: ${adapter.isFallbackAdapter}); features: ${adapter.features.join(' ')}`);
    if (adapter.isFallbackAdapter !== false) {
      const msg = `the adapter is not a confirmed hardware adapter (isFallbackAdapter = ${adapter.isFallbackAdapter})`;
      if (!allowSoftware) {
        console.error(`FAIL: ${msg}; speed figures would be false. Use --allow-software to run anyway.`);
        failed = true;
        return;
      }
      console.warn(`warning: ${msg}; continuing (--allow-software)`);
    }

    for (const c of cases) {
      for (const dtype of DTYPES) {
        let rep;
        try {
          rep = await guard.withCaseTimeout(page.evaluate((cc, d) => window.runCase(cc, [d]), c, dtype), `${c.name} ${dtype}`);
        } catch (e) {
          console.error(`FAIL ${c.name} ${dtype}: ${e.message}`);
          // Only the f16 SNR is ungated: an f16 case that throws or times out fails the run too.
          failed = true;
          if (e instanceof CaseTimeout) {
            // The page may hold a hung GPU map: close it and start a fresh one.
            await closePage(page, browser);
            page = await openPage();
          }
          continue;
        }
        if (rep.skipped) {
          if (dtype === DTYPES[0]) skipped.push(`${c.name}: ${rep.skipped}`);
          break;
        }
        loads.push(...rep.loads);
        for (const l of rep.loads) console.log(`load ${l.model} ${l.dtype}: ${l.ms.toFixed(0)} ms, GPU ${l.gpuMB.toFixed(1)} MB`);
        for (const r of rep.results) {
          allResults.push(r);
          rows.push({
            case: r.name,
            w: r.dtype,
            nq: r.codebooks,
            's': r.seconds,
            'SNR dB': r.snrDb.toFixed(1),
            'max err': r.maxAbsErr.toExponential(1),
            'cold ms': r.coldMs.toFixed(0),
            'warm ms': r.warmMs.toFixed(0),
            'x RT': r.realtime.toFixed(1),
            '1st audio cold': r.firstAudioColdMs.toFixed(0),
            '1st audio warm': r.firstAudioWarmMs.toFixed(0),
            // Smallest margin by which a later chunk beat its playback deadline (null: one chunk).
            'min lead ms': r.minLeadMs === null ? '1 chunk' : r.minLeadMs.toFixed(0),
          });
          const isHq = r.model === 'dac44';
          // A sensitive window is gated by its extra entry below, not by this SNR.
          const sensitive = r.extra.some((x) => x.sensitive);
          const gate = isHq ? HQ_THRESHOLD_DB : THRESHOLD_DB;
          if (r.dtype === 'f32' && !sensitive && !(r.snrDb >= gate)) {
            console.error(`FAIL ${r.name}: ${r.snrDb.toFixed(1)} dB < ${gate} dB`);
            failed = true;
          }
          for (const x of r.extra) {
            if (x.skipped !== undefined) {
              // A check that could not run (an HQ abort check on a one-window file): counted, never silent.
              console.log(`  ${r.name} ${r.dtype} ${x.kind} ${x.label}: SKIPPED (${x.skipped})`);
              if (r.dtype === 'f32') checksSkipped.push(`${r.name} ${x.label}: ${x.skipped}`);
              continue;
            }
            console.log(`  ${r.name} ${r.dtype} ${x.kind} ${x.label}: ${x.snrDb.toFixed(1)} dB` + (x.vsWholeDb === undefined ? '' : `, vs whole decode ${x.vsWholeDb.toFixed(1)} dB (max diff ${x.vsWholeMaxAbs.toExponential(2)})`) + (x.firstChunkMs === undefined ? '' : `, first chunk ${x.firstChunkMs.toFixed(0)} ms`));
            // A seek shorter than SHORT_SEEK samples (one sample at N - 1, say) has an ill-conditioned SNR. It is
            // gated instead on being bit-identical to this page's whole decode and on its largest error to the
            // native reference being no larger than the whole decode's; its SNR is printed only.
            // HQ raw seeks are gated the same way, against the raw whole decode's largest error (`wholeMaxAbs`).
            const short = (x.kind === 'seek' || x.kind === 'raw') && x.samples !== undefined && x.samples < SHORT_SEEK;
            const wholeMax = x.wholeMaxAbs ?? r.maxAbsErr;
            // A sensitive window (a spot where native, wasm and GPU disagree; the case file says where) passes when
            // it is bit-identical to the GPU decode from sample 0 over the same window and >= SENSITIVE_DB.
            const bad = x.sensitive
              ? !(x.vsWholeMaxAbs === 0 && x.snrDb >= SENSITIVE_DB)
              : short
                ? !(x.vsWholeMaxAbs === 0 && x.maxAbs <= wholeMax)
                : !(x.snrDb >= (isHq ? HQ_THRESHOLD_DB : THRESHOLD_DB)) || (x.vsWholeDb !== undefined && !(x.vsWholeDb >= HQ_THRESHOLD_DB));
            if (r.dtype === 'f32' && !bad && !(x.snrDb >= (isHq ? HQ_THRESHOLD_DB : THRESHOLD_DB))) {
              if (x.sensitive) underRule.sensitive++;
              else if (short) underRule.short++;
            }
            if (short) console.log(`    short seek (${x.samples} samples): gated on max diff 0 and max error ${x.maxAbs.toExponential(2)} <= whole ${wholeMax.toExponential(2)}`);
            if (x.sensitive) console.log(`    sensitive window: gated on max diff 0 to the decode from 0 and >= ${SENSITIVE_DB} dB`);
            if (r.dtype === 'f32' && bad) {
              console.error(`FAIL ${r.name} ${x.kind} ${x.label}`);
              failed = true;
            }
          }
        }
      }
    }
    for (const s of skipped) console.log(`skipped ${s}`);
    console.table(rows);
    writeFileSync(join(dir, 'parity-report.json'), JSON.stringify({ adapter, loads, results: allResults, skipped }, null, 1));
    // console.table numbers its rows from 0: the last index is one less than the result count.
    const ruled = `${underRule.short} short seeks and ${underRule.sensitive} sensitive windows under ${HQ_THRESHOLD_DB} dB passed by their rule instead`;
    for (const s of checksSkipped) console.log(`check skipped: ${s}`);
    const counts = `${allResults.length} results (table rows 0-${allResults.length - 1}), ${skipped.length} cases skipped, ${checksSkipped.length} checks skipped`;
    console.log(failed ? `parity: FAILED (${ruled}; ${counts})` : `parity: every other f32 case and check >= ${THRESHOLD_DB} dB; ${ruled}; ${counts}`);
  } finally {
    await Promise.race([browser.close(), new Promise((ok) => setTimeout(ok, 15000))]).catch(() => {});
    try {
      browser.process()?.kill();
    } catch {
      /* gone */
    }
    server.close();
  }
}, { timeoutMin: timeoutMin(30) });
guard.stop();
process.exit(failed ? 1 : 0);
