// Prints per-kernel GPU time for one test file (debug aid).
// Usage: node tools/profile.mjs <case name> [--dir <test dir>] [--timeout-min 30]
// Takes the lock (tools/lock.mjs); the run is stopped after --timeout-min, a case after 300 s.
import { resolve } from 'node:path';
import puppeteer from 'puppeteer-core';
import { startServer } from './serve.mjs';
import { DEFAULT_TEST_DIR } from './paths.mjs';
import { withLock } from './lock.mjs';
import { closePage, startGuard, timeoutMin } from './run-guard.mjs';

const args = process.argv.slice(2);
const i = args.indexOf('--dir');
const dir = resolve(i >= 0 ? args[i + 1] : DEFAULT_TEST_DIR);
const valueOf = new Set(['--dir', '--timeout-min']);
const name = args.find((a, k) => !a.startsWith('--') && !valueOf.has(args[k - 1])) ?? 'stereo48_3.5s_3k';
let guard;

await withLock(async () => {
  guard = startGuard({ timeoutMin: timeoutMin(30) }); // the clock starts once the lock is held
  const port = 9000 + Math.floor(Math.random() * 1000);
  const server = await startServer({ port, dataDir: dir });
  guard.onAbort(() => server.close());
  const browser = await puppeteer.launch({
    executablePath: process.env.CHROME_PATH ?? 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    headless: true,
    args: ['--enable-unsafe-webgpu', '--enable-dawn-features=allow_unsafe_apis', '--ignore-gpu-blocklist'],
    protocolTimeout: 10 * 60 * 1000,
  });
  guard.onAbort(() => browser.close());
  const page = await browser.newPage();
  try {
    page.on('pageerror', (e) => console.log(`[page error] ${e.message}`));
    await page.goto(`http://127.0.0.1:${port}/test/parity.html`);
    await page.waitForFunction(() => typeof window.runProfile === 'function');
    const rows = await guard.withCaseTimeout(page.evaluate((u) => window.runProfile(u), `/test-data/${name}.pico`), name);
    const total = rows.reduce((a, r) => a + r[1], 0);
    console.log(`${name}: ${total.toFixed(1)} ms GPU total`);
    for (const [label, ms] of rows.slice(0, 40)) console.log(`${ms.toFixed(2).padStart(9)} ms ${((100 * ms) / total).toFixed(1).padStart(5)}%  ${label}`);
  } finally {
    await closePage(page, browser);
    await browser.close().catch(() => {});
    server.close();
  }
}, { timeoutMin: timeoutMin(30) });
guard.stop();
