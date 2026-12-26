// Runs every teacher of round 3, one child process each, up to N at a time.
// Each child is independent and deterministic from the seed + its teacher id,
// so order never changes a number and a stranger's CI can shard it any way.
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { TEACHERS } from './round3.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const CONC = Number(process.env.CONC || 12);
const only = process.argv.includes('--only') ? process.argv[process.argv.indexOf('--only') + 1].split(',') : null;
const list = (only || TEACHERS).filter((t) => process.argv.includes('--force') || !fs.existsSync(path.join(here, '..', 'out', t + '.json')));

fs.mkdirSync(path.join(here, '..', 'out'), { recursive: true });
console.log(`round 3 · ${list.length} teachers to run · ${CONC} at a time · started ${new Date().toISOString()}`);
if (!list.length) { console.log('nothing to do (all out/*.json present; --force to redo)'); process.exit(0); }

let i = 0, running = 0, done = 0, failed = [];
const t0 = Date.now();
const next = () => {
  while (running < CONC && i < list.length) {
    const id = list[i++]; running++;
    const p = spawn(process.execPath, [path.join(here, 'round3.mjs'), '--teacher', id], { stdio: ['ignore', 'pipe', 'pipe'] });
    let out = '', err = '';
    p.stdout.on('data', (d) => { out += d; });
    p.stderr.on('data', (d) => { err += d; });
    p.on('close', (code) => {
      running--; done++;
      const mins = ((Date.now() - t0) / 60000).toFixed(1);
      if (code === 0) console.log(`[${done}/${list.length} · ${mins}m] ${out.trim()}`);
      else { failed.push(id); console.log(`[${done}/${list.length} · ${mins}m] ${id} FAILED (${code})\n${err.slice(-600)}`); }
      if (done === list.length) {
        console.log(`\nall teachers done in ${((Date.now() - t0) / 60000).toFixed(1)} minutes` + (failed.length ? ` · FAILED: ${failed.join(',')}` : ''));
        process.exit(failed.length ? 1 : 0);
      }
      next();
    });
  }
};
next();
