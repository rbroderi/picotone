// Time limits shared by the browser test runners (web/tools and wasm/test).
//
//   const guard = startGuard({ timeoutMin: optionNumber('--timeout-min', 30) });
//   guard.onAbort(() => browser.close());        // run first when the watchdog fires
//   await guard.withCaseTimeout(page.evaluate(...), 'case name');   // CASE_TIMEOUT_S, default 300
//
// The overall watchdog prints what ran out, runs the abort hooks, and exits with code 3 (which releases
// the lock through lock.mjs's exit hook). A per-case timeout rejects with CaseTimeout; the caller closes
// the page, so a hung `mapAsync` cannot hold the run.

export const CASE_TIMEOUT_S = 300;

export class CaseTimeout extends Error {}

/** Reads `--name <number>` from argv. */
export function optionNumber(name, dflt, argv = process.argv.slice(2)) {
  const i = argv.indexOf(name);
  if (i < 0) return dflt;
  const v = Number(argv[i + 1]);
  if (!(v > 0)) throw new Error(`${name} needs a positive number`);
  return v;
}

/**
 * The overall limit in minutes: `--timeout-min`, else the limit of the enclosing `lock.mjs` command
 * (PICOTONE_TIMEOUT_MIN), else `dflt`.
 */
export function timeoutMin(dflt = 30, argv = process.argv.slice(2)) {
  const fromEnv = Number(process.env.PICOTONE_TIMEOUT_MIN);
  return optionNumber('--timeout-min', fromEnv > 0 ? fromEnv : dflt, argv);
}

/** Start it once the lock is held, so the time spent waiting for the lock is not counted. */
export function startGuard({ timeoutMin = 30, caseTimeoutS = CASE_TIMEOUT_S } = {}) {
  const hooks = [];
  const started = Date.now();
  const timer = setTimeout(async () => {
    console.error(`\nwatchdog: the run exceeded ${timeoutMin} min; stopping it`);
    for (const h of hooks.reverse()) {
      try {
        await Promise.race([h(), new Promise((ok) => setTimeout(ok, 5000))]);
      } catch {
        /* keep going */
      }
    }
    process.exit(3);
  }, timeoutMin * 60_000);
  return {
    caseTimeoutS,
    elapsedS: () => (Date.now() - started) / 1000,
    /** Registers a cleanup run (newest first) when the watchdog fires. */
    onAbort: (fn) => void hooks.push(fn),
    /** Rejects with CaseTimeout when `promise` takes longer than the per-case limit. */
    withCaseTimeout(promise, label, seconds = caseTimeoutS) {
      let t;
      const limit = new Promise((_, reject) => {
        t = setTimeout(() => reject(new CaseTimeout(`${label}: no result after ${seconds} s`)), seconds * 1000);
      });
      return Promise.race([promise, limit]).finally(() => clearTimeout(t));
    },
    stop: () => clearTimeout(timer),
  };
}

/** Closes a page without waiting for it forever; kills the browser if it will not close. */
export async function closePage(page, browser) {
  try {
    await Promise.race([page.close(), new Promise((_, no) => setTimeout(() => no(new Error('close timeout')), 15_000))]);
  } catch {
    try {
      browser.process()?.kill();
    } catch {
      /* gone */
    }
  }
}
