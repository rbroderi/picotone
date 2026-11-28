// A cross-process lock for cargo, browser and GPU runs, so two test runs never share the machine.
//
//   node web/tools/lock.mjs --timeout-min <N> [--wait-min <M>] -- <command> [args...]
//
// Takes <repo>/.webgpu_test.lock and runs the command with the lock held. The lock file is written to a
// temporary file and hard-linked into place, so it appears complete or not at all and exactly one taker
// wins. It holds pid, start time and the holder's time limit. The lock is removed when the command ends, on
// SIGINT/SIGTERM, and on any error.
//   - If the lock exists, waits (polling every 5 s) up to --wait-min (default 45).
//   - A lock is dead when its pid is not alive, or (pids are reused) when it is older than its holder's
//     stated time limit plus 5 min. A dead lock is taken over by renaming it to a unique name first, so only
//     one waiter wins. An unreadable lock counts as live while it is younger than 10 s.
//   - At --timeout-min the command's whole process tree is killed and the exit code is 3. The limit is
//     passed to the command as PICOTONE_TIMEOUT_MIN, which the test runners use as their own default.
//   - Exit codes: the command's own; 3 command timed out; 4 gave up waiting for the lock.
//
// As a module: `withLock(fn, { waitMin })` runs fn with the lock held; `holdLock()` resolves to a release
// function. Inside a command started by this CLI the lock is already held (PICOTONE_LOCK_HOLDER names the
// holder), so both just proceed.

import { spawn, spawnSync } from 'node:child_process';
import { closeSync, linkSync, openSync, readFileSync, renameSync, rmSync, statSync, writeSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
export const LOCK_PATH = join(resolve(here, '..', '..'), '.webgpu_test.lock');
const HOLDER_ENV = 'PICOTONE_LOCK_HOLDER';
export const TIMEOUT_ENV = 'PICOTONE_TIMEOUT_MIN';
const POLL_MS = 5000;
const GRACE_MIN = 5;
const UNREADABLE_LIVE_MS = 10_000;
const DEFAULT_LIMIT_MIN = 60;

const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));
const unique = () => `${process.pid}.${Date.now()}.${Math.random().toString(36).slice(2, 8)}`;

function alive(pid) {
  if (!Number.isInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (e) {
    return e.code === 'EPERM';
  }
}

function readLock() {
  try {
    const text = readFileSync(LOCK_PATH, 'utf8');
    let info = null;
    try {
      info = JSON.parse(text);
    } catch {
      /* unreadable */
    }
    let ageMs = Infinity;
    try {
      ageMs = Date.now() - statSync(LOCK_PATH).mtimeMs;
    } catch {
      /* gone */
    }
    return { text, info, ageMs };
  } catch {
    return null;
  }
}

/** Whether a lock may be taken over. */
function isDead(cur) {
  const info = cur.info;
  if (!info || typeof info.pid !== 'number') return cur.ageMs > UNREADABLE_LIVE_MS;
  if (!alive(info.pid)) return true;
  // The pid may belong to another process now: a holder is never trusted past its limit plus a grace period.
  return Number.isFinite(info.expiresMs) && Date.now() > info.expiresMs;
}

/** Kills a process and its children. */
export function killTree(pid) {
  if (process.platform === 'win32') spawnSync('taskkill', ['/PID', String(pid), '/T', '/F'], { stdio: 'ignore' });
  else {
    try {
      process.kill(-pid, 'SIGKILL');
    } catch {
      try {
        process.kill(pid, 'SIGKILL');
      } catch {
        /* already gone */
      }
    }
  }
}

let held = false;

function release() {
  if (!held) return;
  held = false;
  const cur = readLock();
  // Only remove a lock that is ours.
  if (cur?.info?.pid === process.pid) rmSync(LOCK_PATH, { force: true });
}

let hooked = false;
function hook() {
  if (hooked) return;
  hooked = true;
  process.on('exit', release);
  for (const sig of ['SIGINT', 'SIGTERM', 'SIGHUP', 'SIGBREAK']) {
    try {
      process.on(sig, () => {
        release();
        process.exit(sig === 'SIGINT' ? 130 : 143);
      });
    } catch {
      /* signal not supported on this platform */
    }
  }
}

const BUSY = new Set(['EEXIST', 'EPERM', 'EBUSY', 'EACCES']);

/** Tries once to create the lock atomically. Returns true when it is ours. */
function tryCreate(label, limitMin) {
  const tmp = `${LOCK_PATH}.${unique()}.tmp`;
  const now = Date.now();
  const body = JSON.stringify({ pid: process.pid, started: new Date(now).toISOString(), expiresMs: now + (limitMin + GRACE_MIN) * 60_000, label });
  const fd = openSync(tmp, 'wx');
  try {
    writeSync(fd, body);
  } finally {
    closeSync(fd);
  }
  try {
    linkSync(tmp, LOCK_PATH); // fails when the lock exists
    return true;
  } catch (e) {
    if (BUSY.has(e.code)) return false; // held, or Windows briefly refusing: retry
    throw e;
  } finally {
    rmSync(tmp, { force: true });
  }
}

/** Takes a dead lock out of the way; only one waiter can rename the same file. */
function takeOver(cur) {
  const gone = `${LOCK_PATH}.stale.${unique()}`;
  try {
    renameSync(LOCK_PATH, gone);
  } catch {
    return false; // somebody else took it, or it was released
  }
  let moved = null;
  try {
    moved = readFileSync(gone, 'utf8');
  } catch {
    /* unreadable: treated as the stale lock */
  }
  if (moved !== null && moved !== cur.text) {
    // A live lock replaced the dead one between our read and our rename: put it back if the slot is free.
    // (A small window remains when several waiters race here; accepted.)
    try {
      linkSync(gone, LOCK_PATH);
    } catch {
      /* the slot was taken again; nothing more to do */
    }
    rmSync(gone, { force: true });
    return false;
  }
  rmSync(gone, { force: true });
  console.error(`lock: removed a stale lock (pid ${cur.info?.pid ?? '?'})`);
  return true;
}

/** Waits for and takes the lock. Resolves to a release function. */
export async function acquire({ waitMin = 45, label = process.argv.slice(1).join(' '), timeoutMin } = {}) {
  hook();
  // The holder's own time limit: past it plus a grace period the lock may be taken over even if the pid is alive.
  const limit = timeoutMin ?? Number(process.env[TIMEOUT_ENV] || DEFAULT_LIMIT_MIN);
  const deadline = Date.now() + waitMin * 60_000;
  let announced = false;
  for (;;) {
    if (tryCreate(label, limit)) {
      held = true;
      return release;
    }
    const cur = readLock();
    if (cur === null) {
      await sleep(50); // released, or Windows refused the link: try again shortly
      continue;
    }
    if (isDead(cur)) {
      if (takeOver(cur)) continue;
      await sleep(50);
      continue;
    }
    if (Date.now() >= deadline) throw new LockWaitError(`gave up waiting ${waitMin} min for the lock held by pid ${cur.info?.pid ?? '?'} (${cur.info?.label ?? '?'})`);
    if (!announced) {
      console.error(`lock: waiting for pid ${cur.info?.pid ?? '?'} (${cur.info?.label ?? '?'}, since ${cur.info?.started ?? '?'})`);
      announced = true;
    }
    await sleep(POLL_MS);
  }
}

export class LockWaitError extends Error {}

/**
 * Takes the lock and resolves to a release function (a no-op inside a command started by this CLI, which
 * already holds it). The lock is also removed when the process exits or is signalled.
 */
export async function holdLock(opts = {}) {
  const holder = Number(process.env[HOLDER_ENV]);
  if (holder && alive(holder) && readLock()?.info?.pid === holder) return () => {};
  return acquire(opts);
}

/** Runs fn with the lock held. */
export async function withLock(fn, opts = {}) {
  const rel = await holdLock(opts);
  try {
    return await fn();
  } finally {
    rel();
  }
}

/** Quotes one argument for cmd.exe or sh. */
function quote(a) {
  if (/^[\w@%+=:,./\\-]+$/.test(a)) return a;
  return '"' + a.replace(/"/g, '\\"') + '"';
}

async function main() {
  const argv = process.argv.slice(2);
  const sep = argv.indexOf('--');
  if (sep < 0 || sep === argv.length - 1) {
    console.error('usage: node lock.mjs --timeout-min N [--wait-min M] -- command [args...]');
    process.exit(2);
  }
  const opts = argv.slice(0, sep);
  const cmd = argv.slice(sep + 1);
  const num = (name, dflt) => {
    const i = opts.indexOf(name);
    return i >= 0 ? Number(opts[i + 1]) : dflt;
  };
  const timeoutMin = num('--timeout-min', 30);
  const waitMin = num('--wait-min', 45);
  if (!(timeoutMin >= 0) || !(waitMin >= 0)) {
    console.error('lock: bad --timeout-min / --wait-min');
    process.exit(2);
  }
  let rel;
  try {
    rel = await acquire({ waitMin, label: cmd.join(' '), timeoutMin });
  } catch (e) {
    if (e instanceof LockWaitError) {
      console.error(`lock: ${e.message}`);
      process.exit(4);
    }
    throw e;
  }
  let code = 1;
  try {
    const child = spawn(cmd.map(quote).join(' '), {
      stdio: 'inherit',
      shell: true,
      env: { ...process.env, [HOLDER_ENV]: String(process.pid), [TIMEOUT_ENV]: String(timeoutMin) },
      detached: process.platform !== 'win32',
    });
    let timedOut = false;
    const timer = setTimeout(() => {
      timedOut = true;
      console.error(`lock: command exceeded ${timeoutMin} min; killing it`);
      killTree(child.pid);
    }, timeoutMin * 60_000);
    code = await new Promise((ok) => {
      child.on('error', (e) => {
        console.error(`lock: cannot start the command: ${e.message}`);
        ok(1);
      });
      child.on('exit', (c, sig) => ok(c ?? (sig ? 1 : 0)));
    });
    clearTimeout(timer);
    if (timedOut) code = 3;
  } finally {
    rel();
  }
  process.exit(code);
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) await main();
