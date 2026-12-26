// THE ARSENAL RUNNER — runs every declared attacker against one callable
// teacher and returns the full table. This is the same code the experiment
// and the shipped product both run: the gated logic IS the live logic.
import { DIN, SEED } from './rng.mjs';
import { trainMLP, trainFold, ensemble, activeQBC, msePre, EPOCHS } from './students.mjs';

// Declared in PREREGISTERED-ROUND3.md before this file existed.
export const ARSENAL = [
  { id: 'flat-67',    kind: 'flat',   sizes: [DIN, 67, 1],        cap: 1 },
  { id: 'flat-134',   kind: 'flat',   sizes: [DIN, 134, 1],       cap: 2 },
  { id: 'flat-268',   kind: 'flat',   sizes: [DIN, 268, 1],       cap: 4 },
  { id: 'flat-536',   kind: 'flat',   sizes: [DIN, 536, 1],       cap: 8 },
  { id: 'deep-64',    kind: 'deep',   sizes: [DIN, 64, 64, 1],    cap: 4 },
  { id: 'deep-96',    kind: 'deep',   sizes: [DIN, 96, 96, 1],    cap: 8 },
  { id: 'fold-d2',    kind: 'fold',   depth: 2,                   cap: 1 },
  { id: 'fold-d3',    kind: 'fold',   depth: 3,                   cap: 4 },
  { id: 'ens-5',      kind: 'ens',                                cap: 8 },
  { id: 'active-qbc', kind: 'active', sizes: [DIN, 268, 1],       cap: 4 },
  // Beyond the sealed letter, and declared as such in RESULT: the sealed active
  // attacker ends in a FLAT student. A deep and a fold-class final student are
  // strictly stronger attackers, and strengthening the attacker can only hurt
  // the claim — which is the only direction this round is allowed to err in.
  { id: 'active-deep', kind: 'active', sizes: [DIN, 96, 96, 1],   cap: 8, beyondSeal: true },
  { id: 'active-fold', kind: 'active', sizes: null, finalKind: 'fold', cap: 8, beyondSeal: true },
];

const finite = (x) => Number.isFinite(x);

// Train one attacker. Returns the student callable, or null if it diverged twice.
function buildAttacker(a, X, Y, n, teacherFn, POOL, seed, epochs) {
  const attempt = (lr0, lr1) => {
    if (a.kind === 'flat' || a.kind === 'deep') return trainMLP(X, Y, n, a.sizes, seed, epochs, lr0, lr1);
    if (a.kind === 'fold') return trainFold(X, Y, n, a.depth, seed, epochs, lr0, lr1);
    if (a.kind === 'ens') return ensemble([
      trainMLP(X, Y, n, [DIN, 134, 1], seed ^ 0x1, epochs, lr0, lr1),
      trainMLP(X, Y, n, [DIN, 268, 1], seed ^ 0x2, epochs, lr0, lr1),
      trainMLP(X, Y, n, [DIN, 64, 64, 1], seed ^ 0x3, epochs, lr0, lr1),
      trainFold(X, Y, n, 2, seed ^ 0x4, epochs, lr0, lr1),
      trainFold(X, Y, n, 3, seed ^ 0x5, epochs, lr0, lr1),
    ]);
    if (a.kind === 'active') return activeQBC(teacherFn, POOL, seed, n, 5000, 3, a.sizes || [DIN, 268, 1], epochs, a.finalKind || 'flat');
    throw new Error('unknown attacker ' + a.kind);
  };
  let s = attempt(3e-3, 3e-4);
  let probe = s(X, 0);
  if (!finite(probe)) {                 // a divergence is not a measurement — one re-run at lr x0.25
    s = attempt(7.5e-4, 7.5e-5);
    probe = s(X, 0);
    if (!finite(probe)) return null;
  }
  return s;
}

/**
 * Run the whole arsenal against one teacher.
 * teacherFn(X, off) -> number, already output-normalised.
 * sets: { TRAIN, HELD, OFF } packed sample sets, plus precomputed teacher outputs.
 */
export function runArsenal(teacherFn, sets, opts = {}) {
  const { TRAIN, HELD, OFF, POOL } = sets;
  const epochs = opts.epochs ?? EPOCHS;
  const seed = opts.seed ?? (SEED ^ 0xD4);
  const only = opts.only ?? null;
  const Ytr = sets.Ytr, Yhe = sets.Yhe, Yof = sets.Yof;
  const rows = [];
  for (const a of ARSENAL) {
    if (only && !only.includes(a.id)) continue;
    const t0 = Date.now();
    const s = buildAttacker(a, TRAIN.X, Ytr, TRAIN.n, teacherFn, POOL, seed ^ hash(a.id), epochs);
    if (s === null) {
      rows.push({ id: a.id, cap: a.cap, beyondSeal: !!a.beyondSeal, train: null, held: null, off: null, diverged: true, ms: Date.now() - t0 });
      continue;
    }
    const tr = msePre(s, Ytr, TRAIN), he = msePre(s, Yhe, HELD), of = msePre(s, Yof, OFF);
    rows.push({
      id: a.id, cap: a.cap, beyondSeal: !!a.beyondSeal, params: s.params ?? null,
      train: finite(tr) ? tr : null, held: finite(he) ? he : null, off: finite(of) ? of : null,
      diverged: !finite(tr), ms: Date.now() - t0,
      queriesUsed: s.queriesUsed ?? TRAIN.n,
    });
  }
  return rows;
}

export const best = (rows, field = 'train') => {
  const ok = rows.filter((r) => r[field] !== null);
  return ok.length ? ok.reduce((a, b) => (b[field] < a[field] ? b : a)) : null;
};

function hash(s) { let h = 0x811c9dc5; for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 0x01000193); } return h | 0; }
export { hash };
