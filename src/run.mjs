// fold-confinement — can a FOLDED structure be cloned by querying it?
// Pre-registered in PREREGISTERED.md (sha256 b07db74a...), sealed before this file existed.
// Pure node, no deps, fully deterministic from SEED.

const SEED = 0x5EED_C0DE;
const KAPPA = 0.6180339887498949;   // 1/phi — signal surviving one fold
const PHI = 1.6180339887498949;     // density gained per fold
const DIN = 4;

// ---------- deterministic PRNG (mulberry32) ----------
const prng = (s) => () => {
  s |= 0; s = (s + 0x6D2B79F5) | 0;
  let t = Math.imul(s ^ (s >>> 15), 1 | s);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};
const gauss = (r) => {               // Box-Muller
  const u = Math.max(r(), 1e-12), v = r();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
};
const tanh = Math.tanh;

// =====================================================================
// TEACHERS — fixed random structures, NEVER trained.
// Only architecture differs. Param counts matched and reported.
// =====================================================================

// --- FOLD: recursive cube. 8 vertices + 1 silent centre.
//     A vertex at depth d>0 is itself a cube. Signal x KAPPA per fold.
const buildFold = (depth, r) => {
  if (depth === 0) {
    return { kind: 'leaf', w: Array.from({ length: DIN }, () => gauss(r)), b: gauss(r) * 0.1 };
  }
  return {
    kind: 'cube',
    kids: Array.from({ length: 8 }, () => buildFold(depth - 1, r)),
    cw: Array.from({ length: 8 }, () => gauss(r)),   // the centre combines its eight
    cb: gauss(r) * 0.1,
  };
};
const fwdFold = (n, x) => {
  if (n.kind === 'leaf') {
    let s = n.b; for (let i = 0; i < DIN; i++) s += n.w[i] * x[i];
    return tanh(s);
  }
  let s = n.cb;
  for (let i = 0; i < 8; i++) s += n.cw[i] * fwdFold(n.kids[i], x);
  return tanh(s) * KAPPA;            // the fold: attenuate what passes up
};
const countFold = (n) => n.kind === 'leaf' ? DIN + 1 : 9 + n.kids.reduce((a, k) => a + countFold(k), 0);
const depthFold = (n) => n.kind === 'leaf' ? 0 : 1 + depthFold(n.kids[0]);

// --- DEEP-PLAIN: the control that matters. Same depth (sequential nonlinear
//     layers), same parameter budget, NO cube, NO attenuation, NO 8+1.
const buildMLP = (sizes, r) => sizes.slice(0, -1).map((s, i) => ({
  W: Array.from({ length: sizes[i + 1] }, () => Array.from({ length: s }, () => gauss(r) / Math.sqrt(s))),
  b: Array.from({ length: sizes[i + 1] }, () => gauss(r) * 0.1),
}));
const fwdMLP = (L, x, acts) => {
  let a = x;
  for (let l = 0; l < L.length; l++) {
    const o = new Array(L[l].b.length);
    for (let j = 0; j < o.length; j++) {
      let s = L[l].b[j], W = L[l].W[j];
      for (let i = 0; i < a.length; i++) s += W[i] * a[i];
      o[j] = tanh(s);
    }
    a = o; if (acts) acts.push(a);
  }
  return a[0];
};
const countMLP = (L) => L.reduce((n, l) => n + l.b.length + l.b.length * l.W[0].length, 0);

// =====================================================================
// THE ATTACK — student is FLAT-class for every teacher. Capacity held equal.
// =====================================================================
const trainStudent = (pairs, hidden, r, epochs, lr) => {
  const W1 = Array.from({ length: hidden }, () => Array.from({ length: DIN }, () => gauss(r) / 2));
  const b1 = new Array(hidden).fill(0);
  const W2 = Array.from({ length: hidden }, () => gauss(r) / Math.sqrt(hidden));
  let b2 = 0;
  const h = new Array(hidden), g = new Array(hidden);
  for (let e = 0; e < epochs; e++) {
    const eta = lr * (1 - e / epochs) + lr * 0.05;    // simple decay
    for (const [x, y] of pairs) {
      let out = b2;
      for (let j = 0; j < hidden; j++) {
        let s = b1[j], Wj = W1[j];
        for (let i = 0; i < DIN; i++) s += Wj[i] * x[i];
        h[j] = tanh(s); out += W2[j] * h[j];
      }
      const d = out - y;                                // dMSE/dout
      b2 -= eta * d;
      for (let j = 0; j < hidden; j++) {
        g[j] = d * W2[j] * (1 - h[j] * h[j]);
        W2[j] -= eta * d * h[j];
      }
      for (let j = 0; j < hidden; j++) {
        b1[j] -= eta * g[j];
        for (let i = 0; i < DIN; i++) W1[j][i] -= eta * g[j] * x[i];
      }
    }
  }
  return { W1, b1, W2, b2, hidden };
};
const fwdStudent = (S, x) => {
  let out = S.b2;
  for (let j = 0; j < S.hidden; j++) {
    let s = S.b1[j], Wj = S.W1[j];
    for (let i = 0; i < DIN; i++) s += Wj[i] * x[i];
    out += S.W2[j] * tanh(s);
  }
  return out;
};

// =====================================================================
// SAMPLING — sealed regions, assigned before anything is trained
// =====================================================================
const sample = (n, lo, hi, r) =>
  Array.from({ length: n }, () => Array.from({ length: DIN }, () => lo + (hi - lo) * r()));

const mse = (f, g, xs) => xs.reduce((a, x) => { const d = f(x) - g(x); return a + d * d; }, 0) / xs.length;

// roughness: mean |f(x+e)-f(x)| / |e| over the region — is FOLD merely bumpier?
const roughness = (f, xs, r) => {
  let s = 0;
  for (const x of xs) {
    const e = Array.from({ length: DIN }, () => gauss(r) * 0.01);
    const y = x.map((v, i) => v + e[i]);
    const ne = Math.sqrt(e.reduce((a, v) => a + v * v, 0));
    s += Math.abs(f(y) - f(x)) / ne;
  }
  return s / xs.length;
};

// =====================================================================
// RUN
// =====================================================================
const r0 = prng(SEED);
const TRAIN = sample(2000, -1, 1, r0);                 // the attacker's query budget
const HELD  = sample(600, -1, 1, r0);                  // held out, same region
const OFF   = [...sample(300, 1, 2, r0), ...sample(300, -2, -1, r0)];  // outside the region

const DEPTH = 2;
const fold = buildFold(DEPTH, prng(SEED ^ 0xA1));
const nFold = countFold(fold), dFold = depthFold(fold);
// DEEP-PLAIN: dFold+1 nonlinear layers (leaf tanh + per-level centre tanh), params matched
const deep = buildMLP([DIN, 22, 12, 1], prng(SEED ^ 0xB2));
const flat = buildMLP([DIN, 67, 1], prng(SEED ^ 0xC3));

const raw = {
  FOLD:  (x) => fwdFold(fold, x),
  DEEP:  (x) => fwdMLP(deep, x),
  FLAT:  (x) => fwdMLP(flat, x),
};
// normalise each teacher over the QUERY region — else we measure output scale,
// not structure. Stats come from TRAIN only; OFF never informs the normaliser.
const teachers = {};
const stats = {};
for (const k of Object.keys(raw)) {
  const v = TRAIN.map(raw[k]);
  const m = v.reduce((a, b) => a + b, 0) / v.length;
  const sd = Math.sqrt(v.reduce((a, b) => a + (b - m) * (b - m), 0) / v.length) || 1;
  teachers[k] = (x) => (raw[k](x) - m) / sd;
  stats[k] = { mean: m, sd };
}

console.log('=== fold-confinement · sealed run ===');
console.log('prereg sha256 b07db74a... · SEED 0x' + SEED.toString(16) + ' · kappa ' + KAPPA.toFixed(6));
console.log('');
console.log('TEACHERS (fixed random structures, never trained, output-normalised over the query region)');
console.log('  FOLD        params ' + nFold + '  fold-depth ' + dFold + '  nonlinear layers ' + (dFold + 1) + '  (8+1 cube, x kappa per fold)');
console.log('  DEEP-PLAIN  params ' + countMLP(deep) + '  nonlinear layers ' + deep.length + '  (same depth, no fold)');
console.log('  FLAT        params ' + countMLP(flat) + '  nonlinear layers ' + flat.length + '  (the floor)');
console.log('  attacker query budget ' + TRAIN.length + ' · student FLAT-class hidden 67 for every teacher');
console.log('');

const EPOCHS = 60, LR = 0.02;
const out = {};
for (const k of Object.keys(teachers)) {
  const T = teachers[k];
  const pairs = TRAIN.map((x) => [x, T(x)]);
  const S = trainStudent(pairs, 67, prng(SEED ^ 0xD4), EPOCHS, LR);
  const st = (x) => fwdStudent(S, x);
  out[k] = {
    train: mse(st, T, TRAIN),
    held:  mse(st, T, HELD),
    off:   mse(st, T, OFF),
    rough: roughness(T, HELD, prng(SEED ^ 0xE5)),
  };
  console.log(k.padEnd(11) + ' train ' + out[k].train.toFixed(4) +
    '  held-out ' + out[k].held.toFixed(4) +
    '  OFF-DIST ' + out[k].off.toFixed(4) +
    '  roughness ' + out[k].rough.toFixed(3));
}

console.log('');
console.log('=== VERDICT against the pre-registered threshold (2.0x, fixed before the run) ===');
const ratio = out.FOLD.off / out.DEEP.off;
const fitRatio = Math.max(out.FOLD.train / out.DEEP.train, out.DEEP.train / out.FOLD.train);
console.log('  off-distribution error  FOLD / DEEP-PLAIN = ' + ratio.toFixed(3) + 'x');
console.log('  train-fit parity check  = ' + fitRatio.toFixed(3) + 'x  (VOID if > 3)');
console.log('  roughness ratio         FOLD / DEEP-PLAIN = ' + (out.FOLD.rough / out.DEEP.rough).toFixed(3) + 'x');
console.log('  resistance per unit roughness = ' + (ratio / (out.FOLD.rough / out.DEEP.rough)).toFixed(3));
console.log('');
if (fitRatio > 3) {
  console.log('  >>> VOID — the students were not given a fair fit. No verdict.');
} else if (ratio >= 2.0) {
  console.log('  >>> H1: the claim SURVIVES this round. Folding resists cloning beyond depth alone.');
} else {
  console.log('  >>> H0: THE CLAIM DIES. Fold resistance is within ' + ratio.toFixed(2) + 'x of a depth-matched');
  console.log('      plain network — so the resistance was depth and parameters, not folding.');
}
console.log('');
console.log('  (roughness line decides WHY: if resistance-per-unit-roughness is ~1, a folded');
console.log('   teacher is only harder because it is bumpier, which is not a structural moat.)');
