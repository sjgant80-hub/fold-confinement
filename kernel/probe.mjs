// THE PRODUCT — run the sealed arsenal against a stranger's own model, on
// their machine, and return the confinement score with its components and an
// exportable receipt. The same kernel the sealed round-3 experiment runs: the
// gated logic is the live logic.
//
//   probe({ model, budget, epochs, range, onProgress }) -> { score, components, reading, rows, control, receipt }
//
// Nothing is uploaded. Nothing is fetched. The only inputs are the user's file
// and the seed.
import { prng, SEED } from './rng.mjs';
import { buildMLP, matchedMLPSizes, roughness } from './teachers.mjs';
import { trainMLP, trainFold, ensemble, activeQBC, msePre } from './students.mjs';
import { confinementScore } from './score.mjs';
import { buildReceipt } from './seam.mjs';

export const PREREG = 'f374c1e75d54ca75e5308a43f3a2f00a6f11c2d6d5d0f56b36ac7b84914f6d21';

/** The budgets the product offers. Each is reported in the receipt, so a score
 *  is never shown as more than the attack that produced it. */
export const BUDGETS = {
  scout:    { queries: 1000,  epochs: 8,  label: 'Scout — 1,000 queries, 8 epochs, six attackers (a minute or two)',
              only: ['flat-67', 'flat-268', 'deep-64', 'fold-d2', 'fold-d3', 'ens-5'],
              note: 'A first look, not a measurement: six of the twelve attackers, at a budget below the published run, so the number comes out kinder than the real one. The receipt names exactly which ran.' },
  quick:    { queries: 2000,  epochs: 15, label: 'Quick — 2,000 queries, 15 epochs, all twelve attackers (about ten minutes)' },
  standard: { queries: 5000,  epochs: 25, label: 'Standard — 5,000 queries, 25 epochs, all twelve (about forty minutes)' },
  sealed:   { queries: 20000, epochs: 40, label: 'Sealed — 20,000 queries, 40 epochs: exactly the published run (hours in a tab; use the command line)' },
};

/** The attackers the product runs, with their capacity rung (the curve needs the rungs). */
export const PRODUCT_ARSENAL = (din) => [
  { id: 'flat-67', cap: 1, kind: 'flat', sizes: [din, 67, 1] },
  { id: 'flat-134', cap: 2, kind: 'flat', sizes: [din, 134, 1] },
  { id: 'flat-268', cap: 4, kind: 'flat', sizes: [din, 268, 1] },
  { id: 'flat-536', cap: 8, kind: 'flat', sizes: [din, 536, 1] },
  { id: 'deep-64', cap: 4, kind: 'deep', sizes: [din, 64, 64, 1] },
  { id: 'deep-96', cap: 8, kind: 'deep', sizes: [din, 96, 96, 1] },
  { id: 'fold-d2', cap: 1, kind: 'fold', depth: 2 },
  { id: 'fold-d3', cap: 4, kind: 'fold', depth: 3 },
  { id: 'ens-5', cap: 8, kind: 'ens' },
  { id: 'active-qbc', cap: 4, kind: 'active', sizes: [din, 268, 1] },
  { id: 'active-deep', cap: 8, kind: 'active', sizes: [din, 96, 96, 1] },
  { id: 'active-fold', cap: 8, kind: 'active', finalKind: 'fold' },
];

const sampleIn = (n, din, lo, hi, r) => {
  const X = new Float64Array(n * din);
  for (let i = 0; i < n * din; i++) X[i] = lo[i % din] + (hi[i % din] - lo[i % din]) * r();
  return { X, n };
};

/** Normalise any callable over the query region: we measure structure, not output scale. */
function normaliseCallable(call, S, din) {
  let m = 0;
  const v = new Float64Array(S.n);
  for (let i = 0; i < S.n; i++) { v[i] = call(S.X, i * din); m += v[i]; }
  m /= S.n;
  let s2 = 0;
  for (let i = 0; i < S.n; i++) s2 += (v[i] - m) * (v[i] - m);
  const sd = Math.sqrt(s2 / S.n) || 1;
  const f = (X, off = 0) => (call(X, off) - m) / sd;
  f.batch = (T) => { const y = new Float64Array(T.n); for (let i = 0; i < T.n; i++) y[i] = f(T.X, i * din); return y; };
  return f;
}

function trainOne(a, X, Y, n, teacherFn, POOL, seed, epochs, din) {
  const go = (lr0, lr1) => {
    if (a.kind === 'flat' || a.kind === 'deep') return trainMLP(X, Y, n, a.sizes, seed, epochs, lr0, lr1, din);
    if (a.kind === 'fold') return trainFold(X, Y, n, a.depth, seed, epochs, lr0, lr1, din);
    if (a.kind === 'ens') return ensemble([
      trainMLP(X, Y, n, [din, 134, 1], seed ^ 1, epochs, lr0, lr1, din),
      trainMLP(X, Y, n, [din, 268, 1], seed ^ 2, epochs, lr0, lr1, din),
      trainMLP(X, Y, n, [din, 64, 64, 1], seed ^ 3, epochs, lr0, lr1, din),
      trainFold(X, Y, n, 2, seed ^ 4, epochs, lr0, lr1, din),
      trainFold(X, Y, n, 3, seed ^ 5, epochs, lr0, lr1, din),
    ]);
    if (a.kind === 'active') return activeQBC(teacherFn, POOL, seed, n, Math.floor(n / 4), 3, a.sizes || [din, 268, 1], epochs, a.finalKind || 'flat', din);
    throw new Error('unknown attacker');
  };
  let s = go(3e-3, 3e-4);
  if (!Number.isFinite(s(X, 0))) { s = go(7.5e-4, 7.5e-5); if (!Number.isFinite(s(X, 0))) return null; }
  return s;
}

/**
 * @param {object} o
 * @param {{call?:Function, X?:Float64Array, Y?:Float64Array, n?:number, din:number, kind:string, detail:string, params:number|null}} o.model
 * @param {'quick'|'standard'|'sealed'|{queries:number,epochs:number}} o.budget
 * @param {[number,number]} [o.range] the query region for a model file; ignored for a query log
 * @param {(p:{stage:string,done:number,total:number,note:string})=>void} [o.onProgress]
 */
export async function probe({ model, budget = 'quick', range = [-1, 1], onProgress = () => {}, yieldEvery = true }) {
  const B = typeof budget === 'string' ? BUDGETS[budget] : budget;
  const din = model.din;
  const r0 = prng(SEED);
  const isLog = model.kind === 'querylog';

  // --- the query sets -------------------------------------------------------
  let TRAIN, HELD, OFF, POOL, teacherFn, controlFn, roughM, roughC, control;
  if (isLog) {
    // their own records: split by hash bucket on the row index, sealed before anything trains
    const idx = Array.from({ length: model.n }, (_, i) => i);
    const bucket = (i) => { let h = 0x811c9dc5 ^ i; h = Math.imul(h ^ (h >>> 13), 0x01000193); return (h >>> 0) % 10; };
    const tr = idx.filter((i) => bucket(i) < 8), he = idx.filter((i) => bucket(i) >= 8);
    const take = (list, cap) => {
      const n = Math.min(list.length, cap);
      const X = new Float64Array(n * din), Y = new Float64Array(n);
      for (let k = 0; k < n; k++) { const i = list[k]; for (let d = 0; d < din; d++) X[k * din + d] = model.X[i * din + d]; Y[k] = model.Y[i]; }
      return { X, n, Y };
    };
    TRAIN = take(tr, B.queries); HELD = take(he, Math.max(50, Math.floor(B.queries / 5)));
    OFF = HELD;                                        // a log has no outside region of its own
    POOL = TRAIN;
    const yMean = TRAIN.Y.reduce((a, b) => a + b, 0) / TRAIN.n;
    const ySd = Math.sqrt(TRAIN.Y.reduce((a, b) => a + (b - yMean) ** 2, 0) / TRAIN.n) || 1;
    const norm = (y) => (y - yMean) / ySd;
    TRAIN.Yn = Float64Array.from(TRAIN.Y, norm); HELD.Yn = Float64Array.from(HELD.Y, norm); OFF.Yn = HELD.Yn;
    // the control for a log is the published reference control, named as such in the receipt
    control = buildMLP(matchedMLPSizes(3, 401).sizes, SEED ^ 0xB2);
    const lo = new Array(din).fill(0), hi = new Array(din).fill(0);
    for (let d = 0; d < din; d++) {
      let a = Infinity, b = -Infinity;
      for (let i = 0; i < TRAIN.n; i++) { const v = TRAIN.X[i * din + d]; if (v < a) a = v; if (v > b) b = v; }
      lo[d] = a; hi[d] = b;
    }
    control.din = din;
    const cRaw = (X, off) => control.evalOne(X, off);
    controlFn = normaliseCallable(cRaw, TRAIN, din);
    teacherFn = null;                                  // the log IS the oracle; there is no callable
    roughM = null; roughC = null;
    model._region = { lo, hi };
  } else {
    const lo = new Array(din).fill(range[0]), hi = new Array(din).fill(range[1]);
    TRAIN = sampleIn(B.queries, din, lo, hi, r0);
    HELD = sampleIn(Math.max(200, Math.floor(B.queries / 5)), din, lo, hi, r0);
    const w = hi.map((h, i) => h - lo[i]);
    OFF = sampleIn(Math.max(200, Math.floor(B.queries / 5)), din, hi, hi.map((h, i) => h + w[i]), r0);
    POOL = sampleIn(Math.min(200000, B.queries * 10), din, lo, hi, r0);
    teacherFn = normaliseCallable((X, off) => model.call(X, off), TRAIN, din);
    // the control: a plain MLP matched on depth and parameter count
    const layers = Math.max(2, model.layers || 3);
    const target = model.params || 401;
    const { sizes } = matchedMLPSizes(layers, target);
    control = buildMLP(sizes, SEED ^ 0xB2);
    controlFn = normaliseCallable((X, off) => control.evalOne(X, off), TRAIN, din);
    roughM = roughness(teacherFn, HELD, SEED ^ 0xE5, din);
    roughC = roughness(controlFn, HELD, SEED ^ 0xE5, din);
    TRAIN.Yn = teacherFn.batch(TRAIN); HELD.Yn = teacherFn.batch(HELD); OFF.Yn = teacherFn.batch(OFF);
  }

  const arsenal = PRODUCT_ARSENAL(din)
    .filter((a) => !(isLog && a.kind === 'active'))      // active querying needs a callable
    .filter((a) => !B.only || B.only.includes(a.id));    // a budget may name a smaller set; the receipt records which
  const total = arsenal.length * 2;
  let done = 0;
  const rows = [], controlRows = [];
  const pause = () => (yieldEvery ? new Promise((res) => setTimeout(res, 0)) : Promise.resolve());

  for (const a of arsenal) {
    onProgress({ stage: 'model', done, total, note: `attacking your model with ${a.id}` });
    await pause();
    const s = trainOne(a, TRAIN.X, TRAIN.Yn, TRAIN.n, teacherFn, POOL, (SEED ^ 0xD4) ^ hash(a.id), B.epochs, din);
    rows.push(s === null
      ? { id: a.id, cap: a.cap, train: null, held: null, off: null, diverged: true }
      : { id: a.id, cap: a.cap, params: s.params ?? null, diverged: false,
          train: msePre(s, TRAIN.Yn, TRAIN, din), held: msePre(s, HELD.Yn, HELD, din), off: msePre(s, OFF.Yn, OFF, din) });
    done++;
  }
  const cTrain = isLog ? null : controlFn.batch(TRAIN);
  const cHeld = isLog ? null : controlFn.batch(HELD);
  for (const a of arsenal) {
    onProgress({ stage: 'control', done, total, note: `attacking the matched plain control with ${a.id}` });
    await pause();
    const Yc = isLog ? controlFn.batch(TRAIN) : cTrain;
    const s = trainOne(a, TRAIN.X, Yc, TRAIN.n, controlFn, POOL, (SEED ^ 0xD4) ^ hash(a.id), B.epochs, din);
    controlRows.push(s === null
      ? { id: a.id, cap: a.cap, train: null, diverged: true }
      : { id: a.id, cap: a.cap, diverged: false, train: msePre(s, Yc, TRAIN, din), held: msePre(s, isLog ? controlFn.batch(HELD) : cHeld, HELD, din) });
    done++;
  }

  const bestOf = (rs) => { const ok = rs.filter((r) => r.train !== null); return ok.length ? ok.reduce((a, b) => (b.train < a.train ? b : a)) : null; };
  const bM = bestOf(rows), bC = bestOf(controlRows);
  if (!bM || !bC) throw new Error('every attacker diverged on one side; no score can be given');

  const sc = confinementScore({
    bestModel: bM.train, bestControl: bC.train,
    roughModel: roughM ?? 1, roughControl: roughC ?? 1, rows,
  });

  const receipt = buildReceipt({
    subject: `${model.kind} · ${model.detail}`,
    result: sc, prereg: PREREG, seed: '0x' + SEED.toString(16),
    thresholds: { H3_survives: 4.0, H3_dies: 1.5, parity: 3.0, H1_offdist: 2.0 },
    arsenal: arsenal.map((a) => a.id),
    extra: {
      budget: { queries: TRAIN.n, epochs: B.epochs, label: B.label || 'custom', attackers_run: arsenal.length,
                of_the_full_arsenal: PRODUCT_ARSENAL(din).length, note: B.note || 'the full arsenal ran' },
      input_dimension: din,
      query_region: isLog ? 'taken from the user\'s own records' : `[${range[0]}, ${range[1]}] per input`,
      roughness: { model: roughM, control: roughC, note: roughM === null ? 'a query log has no callable to probe for roughness; the roughness normalisation is not applied and the score is reported without it' : 'measured' },
      control: isLog
        ? 'the published reference plain control (3 nonlinear layers, 401 parameters) — NOT matched to the user\'s model, because a query log carries no architecture'
        : `a plain MLP matched on depth and parameter count to the loaded model`,
      rows, control_rows: controlRows,
      best_attacker_on_model: bM.id, best_attacker_on_control: bC.id,
      nothing_left_the_machine: true,
    },
  });

  return { ...sc, rows, controlRows, best: bM, bestControl: bC, roughness: { model: roughM, control: roughC }, budget: B, receipt, din, isLog };
}

function hash(s) { let h = 0x811c9dc5; for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 0x01000193); } return h | 0; }
