// ROUND 3 VERDICTS — prints what happened to every sealed kill condition and
// writes the record the page reads. Every threshold comes from src/claims.mjs,
// which reads them out of PREREGISTERED-ROUND3.md. Nothing here chooses a number.
//
//   node src/merge.mjs      -> RESULT.json · RESULT.md · data/run.json · data/receipt.json
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { confinementScore } from '../kernel/score.mjs';
import { buildReceipt } from '../kernel/seam.mjs';
import { ARSENAL } from '../kernel/arsenal.mjs';
import { TEACHERS } from './round3.mjs';
import { analyse, verdicts, THRESHOLDS } from './claims.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.join(here, '..');
const PREREG = 'f374c1e75d54ca75e5308a43f3a2f00a6f11c2d6d5d0f56b36ac7b84914f6d21';

const teachers = {};
for (const id of TEACHERS) {
  const f = path.join(root, 'out', id + '.json');
  if (fs.existsSync(f)) {
    const j = JSON.parse(fs.readFileSync(f, 'utf8'));
    teachers[id] = { params: j.params, layers: j.layers, roughness: j.roughness, kind: j.kind, kappa: j.kappa, note: j.note, rows: j.rows };
  }
}
const missing = TEACHERS.filter((id) => !teachers[id]);
const run = {
  v: 'fold-confinement-round3-run/1', prereg_sha256: PREREG, seed: '0x5eedc0de',
  queries: 20000, epochs: 40, optimiser: 'adam',
  arsenal: ARSENAL.map((a) => ({ id: a.id, cap: a.cap, beyondSeal: !!a.beyondSeal })),
  teachers, missing, at: new Date().toISOString(),
};

const A = analyse(run);
const V = verdicts(run);
const L = [];
const say = (s = '') => { L.push(s); console.log(s); };
const e = (x) => (typeof x === 'number' && Number.isFinite(x) ? x.toExponential(3) : '    —    ');
const r2 = (x) => (typeof x === 'number' && Number.isFinite(x) ? x.toFixed(2) : '—');

say('=== fold-confinement · ROUND 3 · the competent attacker ===');
say(`pre-registration sha256 ${PREREG} — sealed before the round-3 harness existed (git records the order)`);
say(`seed 0x5eedc0de · 20,000 queries · Adam · 40 epochs · ${ARSENAL.length} attackers · ${TEACHERS.length} teachers`);
if (missing.length) say(`\n!! SHRINK DISCLOSURE — teachers that did not run: ${missing.join(', ')}`);
say('');

const ids = ARSENAL.map((a) => a.id);
say('TRAIN MSE — what each attacker achieved on each teacher (lower = cloned better)');
say('teacher     params  rough ' + ids.map((i) => i.padStart(12)).join(''));
for (const id of TEACHERS) {
  const t = teachers[id];
  if (!t) continue;
  const row = ids.map((aid) => {
    const r = t.rows.find((x) => x.id === aid);
    return (!r ? '—' : r.train === null ? 'DIVERGED' : r.train.toExponential(2)).padStart(12);
  }).join('');
  say(id.padEnd(11) + String(t.params ?? '—').padStart(6) + '  ' + Number(t.roughness).toFixed(3) + row);
}
say('');
if (!A.ok) { say('no verdict: FOLD2 or DEEP2 has not run.'); process.exit(1); }

say('--- EVERY SEALED KILL CONDITION, AND WHAT HAPPENED TO IT ---');
for (const v of V) {
  say(`  ${v.id}  ${v.pass === true ? 'PASS' : v.pass === false ? 'FAIL' : 'PEND'}  ${v.name}`);
  say(`        bar: ${v.bar}`);
  say(`        got: ${v.result}`);
}
say('');

say('--- THE DEPTH CURVE against the shape pre-registered before the run ---');
say('  depth  BEST(FOLDn)   by             BEST(DEEPn)   by              R(n)');
for (const d of A.depth) say(`    ${d.n}    ${e(d.fold)}  ${String(d.foldBy).padEnd(13)}  ${e(d.deep)}  ${String(d.deepBy).padEnd(13)}  ${r2(d.R)}x`);
if (A.depthComplete) say(`  span R(4)/R(1) = ${r2(A.span)}x (bar ${THRESHOLDS.H5_span}x) · monotone ${A.monotone} · steps ${A.steps.map((s) => r2(s) + 'x').join(' ')} vs band [${THRESHOLDS.H5q_band.join(', ')}]`);
say('');

say('--- THE NULL SUITE ---');
for (const [id, v] of Object.entries(A.nulls)) say(`  ${id.padEnd(11)} BEST ${e(v.best)} by ${String(v.by).padEnd(12)} r = ${r2(v.r)}x   ${teachers[id]?.note ?? ''}`);
say(`  -> which ingredient carries it: ${A.ingredient}`);
say('');

say('--- CONTINUITY: rounds 1/2\'s exact teachers, now under the competent arsenal ---');
say(`  FOLD  round-2 best 1.663e-2 (SGD, flat-268)  ->  round-3 best ${e(A.continuity.fold)} by ${A.continuity.foldBy}   (${r2(A.continuity.gain)}x better)`);
say(`  DEEP  round-2 best 1.400e-4 (SGD, flat-268)  ->  round-3 best ${e(A.continuity.deep)} by ${A.continuity.deepBy}`);
say(`  ratio now ${r2(A.continuity.ratio)}x, was 118.8x against the weak attacker`);
say('');

const sc = confinementScore({
  bestModel: A.bestFold2.train, bestControl: A.bestDeep2.train,
  roughModel: teachers.FOLD2.roughness, roughControl: teachers.DEEP2.roughness,
  rows: teachers.FOLD2.rows,
});
say('--- THE CONFINEMENT SCORE for FOLD2 (formula sealed in the pre-registration, never tuned) ---');
say(`  ${sc.score} / 100 — ${sc.reading}`);
say(`  resistance ${r2(sc.components.resistance)}x · roughness ${r2(sc.components.roughness_ratio)}x · roughness-normalised ${r2(sc.components.roughness_normalised_resistance)}x`);
say(`  capacity slope ${sc.components.capacity_slope > 0 ? '+1 the thief stops improving as it scales' : '-1 the thief keeps improving as it scales'} · parity ${sc.components.parity_reached ? 'REACHED' : 'not reached'}`);
say(`  capacity curve ${sc.components.capacity_curve.map((p) => p.cap + 'x=' + p.train.toExponential(2) + '(' + p.by + ')').join('  ')}`);
say('');

const receipt = buildReceipt({
  subject: 'FOLD2 — an 8-vertex-plus-silent-centre recursive cube at fold depth 2, signal x 0.618 per fold',
  result: sc, prereg: PREREG, seed: '0x5eedc0de', thresholds: THRESHOLDS,
  arsenal: ARSENAL.map((a) => a.id),
  extra: { queries: 20000, epochs: 40, optimiser: 'adam', verdicts: V, depth_curve: A.depth, nulls: A.nulls, ingredient: A.ingredient, continuity: A.continuity },
});

fs.mkdirSync(path.join(root, 'data'), { recursive: true });
fs.writeFileSync(path.join(root, 'data', 'run.json'), JSON.stringify(run, null, 1));
fs.writeFileSync(path.join(root, 'data', 'receipt.json'), JSON.stringify(receipt, null, 1));
fs.writeFileSync(path.join(root, 'data', 'published.json'), JSON.stringify({ run: true, at: run.at }, null, 1));
fs.writeFileSync(path.join(root, 'RESULT.json'), JSON.stringify({ run, verdicts: V, analysis: A, score: sc, receipt }, null, 1));
fs.writeFileSync(path.join(root, 'RESULT.md'), '# ROUND 3 — the competent attacker\n\n```\n' + L.join('\n') + '\n```\n');
say(`receipt record sha256 ${receipt.record.sha256}`);
say(`receipt sha256        ${receipt.receipt_sha256}`);
say('written: RESULT.json · RESULT.md · data/run.json · data/receipt.json · data/published.json');
