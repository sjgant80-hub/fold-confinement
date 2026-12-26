// ROUND 2 — H2: how much attacker capacity does a FOLD teacher cost?
// Sealed in PREREGISTERED.md addendum (sha256 379f61fc...) BEFORE this file existed.
// Same SEED and same prng offsets as round 1 => byte-identical teachers (asserted below).

const SEED = 0x5EED_C0DE;
const KAPPA = 0.6180339887498949;
const DIN = 4;

const prng = (s) => () => {
  s |= 0; s = (s + 0x6D2B79F5) | 0;
  let t = Math.imul(s ^ (s >>> 15), 1 | s);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};
const gauss = (r) => { const u = Math.max(r(), 1e-12), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
const tanh = Math.tanh;

const buildFold = (depth, r) => depth === 0
  ? { kind: 'leaf', w: Array.from({ length: DIN }, () => gauss(r)), b: gauss(r) * 0.1 }
  : { kind: 'cube', kids: Array.from({ length: 8 }, () => buildFold(depth - 1, r)),
      cw: Array.from({ length: 8 }, () => gauss(r)), cb: gauss(r) * 0.1 };
const fwdFold = (n, x) => {
  if (n.kind === 'leaf') { let s = n.b; for (let i = 0; i < DIN; i++) s += n.w[i] * x[i]; return tanh(s); }
  let s = n.cb; for (let i = 0; i < 8; i++) s += n.cw[i] * fwdFold(n.kids[i], x);
  return tanh(s) * KAPPA;
};
const buildMLP = (sizes, r) => sizes.slice(0, -1).map((s, i) => ({
  W: Array.from({ length: sizes[i + 1] }, () => Array.from({ length: s }, () => gauss(r) / Math.sqrt(s))),
  b: Array.from({ length: sizes[i + 1] }, () => gauss(r) * 0.1) }));
const fwdMLP = (L, x) => {
  let a = x;
  for (let l = 0; l < L.length; l++) {
    const o = new Array(L[l].b.length);
    for (let j = 0; j < o.length; j++) { let s = L[l].b[j], W = L[l].W[j];
      for (let i = 0; i < a.length; i++) s += W[i] * a[i]; o[j] = tanh(s); }
    a = o;
  }
  return a[0];
};

const trainStudent = (pairs, hidden, r, epochs, lr) => {
  const W1 = Array.from({ length: hidden }, () => Array.from({ length: DIN }, () => gauss(r) / 2));
  const b1 = new Array(hidden).fill(0);
  const W2 = Array.from({ length: hidden }, () => gauss(r) / Math.sqrt(hidden));
  let b2 = 0;
  const h = new Array(hidden), g = new Array(hidden);
  for (let e = 0; e < epochs; e++) {
    const eta = lr * (1 - e / epochs) + lr * 0.05;
    for (const [x, y] of pairs) {
      let out = b2;
      for (let j = 0; j < hidden; j++) { let s = b1[j], Wj = W1[j];
        for (let i = 0; i < DIN; i++) s += Wj[i] * x[i]; h[j] = tanh(s); out += W2[j] * h[j]; }
      const d = out - y; b2 -= eta * d;
      for (let j = 0; j < hidden; j++) { g[j] = d * W2[j] * (1 - h[j] * h[j]); W2[j] -= eta * d * h[j]; }
      for (let j = 0; j < hidden; j++) { b1[j] -= eta * g[j];
        for (let i = 0; i < DIN; i++) W1[j][i] -= eta * g[j] * x[i]; }
    }
  }
  return { W1, b1, W2, b2, hidden };
};
const fwdStudent = (S, x) => {
  let out = S.b2;
  for (let j = 0; j < S.hidden; j++) { let s = S.b1[j], Wj = S.W1[j];
    for (let i = 0; i < DIN; i++) s += Wj[i] * x[i]; out += S.W2[j] * tanh(s); }
  return out;
};
const sample = (n, lo, hi, r) => Array.from({ length: n }, () => Array.from({ length: DIN }, () => lo + (hi - lo) * r()));
const mse = (f, g, xs) => xs.reduce((a, x) => { const d = f(x) - g(x); return a + d * d; }, 0) / xs.length;

// ---- identical construction order to round 1 ----
const r0 = prng(SEED);
const TRAIN = sample(2000, -1, 1, r0);
const HELD  = sample(600, -1, 1, r0);
const OFF   = [...sample(300, 1, 2, r0), ...sample(300, -2, -1, r0)];
const fold = buildFold(2, prng(SEED ^ 0xA1));
const deep = buildMLP([DIN, 22, 12, 1], prng(SEED ^ 0xB2));
const raw = { FOLD: (x) => fwdFold(fold, x), DEEP: (x) => fwdMLP(deep, x) };
const teachers = {};
for (const k of Object.keys(raw)) {
  const v = TRAIN.map(raw[k]);
  const m = v.reduce((a, b) => a + b, 0) / v.length;
  const sd = Math.sqrt(v.reduce((a, b) => a + (b - m) * (b - m), 0) / v.length) || 1;
  teachers[k] = (x) => (raw[k](x) - m) / sd;
}

console.log('=== fold-confinement ROUND 2 · H2 · sealed 379f61fc... ===');
// reproducibility assert against round 1
{
  const S = trainStudent(TRAIN.map(x => [x, teachers.FOLD(x)]), 67, prng(SEED ^ 0xD4), 60, 0.02);
  const m = mse(x => fwdStudent(S, x), teachers.FOLD, TRAIN);
  console.log('reproducibility: FOLD @ hidden 67 / 60 epochs -> train ' + m.toFixed(4) +
    (Math.abs(m - 0.0330) < 0.0005 ? '  MATCHES round 1 (0.0330) OK' : '  !! DIVERGED from round 1 0.0330'));
}
console.log('');
console.log('CAPACITY + EPOCH SWEEP  (the kill condition: if epochs alone close the gap, it is an artefact)');
console.log('teacher  hidden  epochs    train      held-out    off-dist');
const grid = [];
for (const hidden of [67, 134, 268, 536]) {
  for (const epochs of [60, 240]) {
    for (const k of ['DEEP', 'FOLD']) {
      const T = teachers[k];
      const S = trainStudent(TRAIN.map(x => [x, T(x)]), hidden, prng(SEED ^ 0xD4), epochs, 0.02);
      const st = (x) => fwdStudent(S, x);
      const rec = { k, hidden, epochs, train: mse(st, T, TRAIN), held: mse(st, T, HELD), off: mse(st, T, OFF) };
      grid.push(rec);
      console.log(k.padEnd(8) + String(hidden).padStart(6) + String(epochs).padStart(8) + '  ' +
        rec.train.toFixed(5).padStart(9) + '  ' + rec.held.toFixed(5).padStart(9) + '  ' + rec.off.toFixed(5).padStart(9));
    }
  }
}

// ---- H2: capacity FOLD needs to reach DEEP's baseline train MSE ----
const base = grid.find(g => g.k === 'DEEP' && g.hidden === 67 && g.epochs === 60);
const TARGET = base.train;
const foldHits = grid.filter(g => g.k === 'FOLD' && g.train <= TARGET);
console.log('');
console.log('=== H2 VERDICT (thresholds fixed before the run: >=4.0x survives, <=1.5x dies) ===');
console.log('  DEEP-PLAIN baseline train MSE @ hidden 67 / 60 epochs = ' + TARGET.toFixed(5));
if (!foldHits.length) {
  const best = grid.filter(g => g.k === 'FOLD').sort((a, b) => a.train - b.train)[0];
  console.log('  FOLD never reached it. Best FOLD: hidden ' + best.hidden + ' / ' + best.epochs +
    ' epochs -> train ' + best.train.toFixed(5) + '  (' + (best.train / TARGET).toFixed(1) + 'x the baseline error)');
  console.log('  capacity needed: > 8.0x (536/67) and still short.');
  console.log('  >>> H2 SURVIVES: a FOLD teacher is not fitted by >8x the attacker capacity');
  console.log('      that fits a depth-matched plain teacher, at roughness 1.024x (dead level).');
} else {
  const cheapest = foldHits.sort((a, b) => a.hidden - b.hidden || a.epochs - b.epochs)[0];
  const ratio = cheapest.hidden / 67;
  console.log('  FOLD first reaches it at hidden ' + cheapest.hidden + ' / ' + cheapest.epochs + ' epochs = ' + ratio.toFixed(2) + 'x capacity');
  if (ratio >= 4.0) console.log('  >>> H2 SURVIVES (' + ratio.toFixed(2) + 'x >= 4.0x)');
  else if (ratio <= 1.5) console.log('  >>> H2 DIES (' + ratio.toFixed(2) + 'x <= 1.5x) — round 1 gap was an artefact of one student size.');
  else console.log('  >>> PARTIAL (' + ratio.toFixed(2) + 'x, between 1.5x and 4.0x). Claimed as nothing more.');
}

// ---- the epoch artefact check, stated explicitly ----
const f67 = grid.filter(g => g.k === 'FOLD' && g.hidden === 67);
console.log('');
console.log('  EPOCH ARTEFACT CHECK — FOLD at fixed hidden 67: ' +
  f67.map(g => g.epochs + 'ep=' + g.train.toFixed(5)).join('  '));
const gain = f67[0].train / f67[f67.length - 1].train;
console.log('  4x the epochs changed train error by ' + gain.toFixed(2) + 'x — ' +
  (gain < 2 ? 'training longer does NOT close it, so not an optimisation artefact.' : 'training longer DOES help; treat the width result with suspicion.'));

// ---- H1 re-test, only where train parity is legitimate ----
console.log('');
console.log('=== H1 RE-TEST (threshold 2.0x, unmoved) ===');
const fair = grid.filter(g => g.k === 'FOLD').map(g => {
  const d = grid.filter(x => x.k === 'DEEP').map(x => ({ x, r: Math.max(g.train / x.train, x.train / g.train) }))
    .sort((a, b) => a.r - b.r)[0];
  return { g, d: d.x, parity: d.r };
}).filter(v => v.parity <= 3);
if (!fair.length) {
  console.log('  No FOLD/DEEP pair reaches train parity within 3x at any capacity tested.');
  console.log('  >>> H1 remains VOID — and that VOID is itself the finding: the off-distribution');
  console.log('      question cannot be asked, because the attacker never gets in-distribution parity.');
} else {
  for (const v of fair) {
    const r = v.g.off / v.d.off;
    console.log('  FOLD h' + v.g.hidden + '/' + v.g.epochs + 'ep vs DEEP h' + v.d.hidden + '/' + v.d.epochs +
      'ep  parity ' + v.parity.toFixed(2) + 'x  off-dist ratio ' + r.toFixed(3) + 'x  -> ' + (r >= 2 ? 'H1 SURVIVES' : 'H1 FAILS'));
  }
}
