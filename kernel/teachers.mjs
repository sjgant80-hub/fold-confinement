// TEACHERS — fixed random structures, never trained.
// Only architecture differs. Parameter counts matched and reported.
// Sealed in PREREGISTERED-ROUND3.md (sha256 f374c1e7...) before this file existed.
import { prng, gauss, KAPPA, DIN } from './rng.mjs';

const tanh = Math.tanh;

// ---------------------------------------------------------------------------
// FOLD — recursive cube: 8 vertices + 1 silent centre. A vertex at depth d>0 is
// itself a cube. Signal x kappa per fold (kappa=1 gives the no-attenuation null).
// Flattened: leaves first, then one array of cube nodes per level.
// ---------------------------------------------------------------------------
export function buildFold(depth, seed, kappa = KAPPA) {
  const r = prng(seed);
  const nLeaf = 8 ** depth;
  const lw = new Float64Array(nLeaf * DIN), lb = new Float64Array(nLeaf);
  // Build order matches the recursive round-1 builder exactly (depth-first,
  // leaf weights then bias, then each cube's 8 combine weights then its bias),
  // so a fold built here is byte-identical to one built by src/run.mjs.
  const levels = Array.from({ length: depth }, (_, l) => {
    const n = 8 ** (depth - 1 - l);
    return { n, cw: new Float64Array(n * 8), cb: new Float64Array(n) };
  });
  let leafAt = 0;
  const counters = levels.map(() => 0);
  (function rec(d) {
    if (d === 0) {
      for (let i = 0; i < DIN; i++) lw[leafAt * DIN + i] = gauss(r);
      lb[leafAt] = gauss(r) * 0.1; leafAt++; return;
    }
    for (let k = 0; k < 8; k++) rec(d - 1);
    const lv = levels[d - 1], j = counters[d - 1]++;
    for (let k = 0; k < 8; k++) lv.cw[j * 8 + k] = gauss(r);
    lv.cb[j] = gauss(r) * 0.1;
  })(depth);
  const params = nLeaf * (DIN + 1) + levels.reduce((a, l) => a + l.n * 9, 0);
  const act = [new Float64Array(nLeaf), ...levels.map((l) => new Float64Array(l.n))];
  return {
    kind: 'fold', depth, kappa, params, layers: depth + 1, nLeaf, lw, lb, levels, act,
    evalOne(X, off = 0) {
      const a0 = act[0];
      for (let i = 0; i < nLeaf; i++) {
        let s = lb[i], o = i * DIN;
        for (let d2 = 0; d2 < DIN; d2++) s += lw[o + d2] * X[off + d2];
        a0[i] = tanh(s);
      }
      for (let l = 0; l < depth; l++) {
        const lv = levels[l], prev = act[l], cur = act[l + 1];
        for (let j = 0; j < lv.n; j++) {
          let s = lv.cb[j], o = j * 8;
          for (let k = 0; k < 8; k++) s += lv.cw[o + k] * prev[8 * j + k];
          cur[j] = tanh(s) * kappa;
        }
      }
      return act[depth][0];
    },
  };
}

// ---------------------------------------------------------------------------
// MLP — DEEP-PLAIN (the control that matters), FLAT (the floor), and
// ATT-NOCUBE (the same kappa attenuation applied per layer, no cube topology).
// ---------------------------------------------------------------------------
export function buildMLP(sizes, seed, attenuation = 1) {
  const r = prng(seed);
  const L = sizes.slice(0, -1).map((s, i) => ({
    out: sizes[i + 1], in: s,
    W: Float64Array.from({ length: sizes[i + 1] * s }, () => gauss(r) / Math.sqrt(s)),
    b: Float64Array.from({ length: sizes[i + 1] }, () => gauss(r) * 0.1),
  }));
  const params = L.reduce((n, l) => n + l.out + l.out * l.in, 0);
  const bufs = L.map((l) => new Float64Array(l.out));
  return {
    kind: attenuation === 1 ? 'mlp' : 'mlp-att', sizes, attenuation, params, layers: L.length, L,
    evalOne(X, off = 0) {
      let a = null;
      for (let li = 0; li < L.length; li++) {
        const l = L[li], o = bufs[li];
        for (let j = 0; j < l.out; j++) {
          let s = l.b[j], w = j * l.in;
          if (a === null) for (let i = 0; i < l.in; i++) s += l.W[w + i] * X[off + i];
          else for (let i = 0; i < l.in; i++) s += l.W[w + i] * a[i];
          o[j] = tanh(s) * attenuation;
        }
        a = o;
      }
      return a[0];
    },
  };
}

// ---------------------------------------------------------------------------
// RANDFEAT — random Fourier features: fixed random frequencies and phases,
// cosine activation, random linear readout. A genuinely different function
// class of matched size. The "is it just any random function?" null.
// ---------------------------------------------------------------------------
export function buildRandFeat(nFeat, seed) {
  const r = prng(seed);
  const W = Float64Array.from({ length: nFeat * DIN }, () => gauss(r) * 1.5);
  const ph = Float64Array.from({ length: nFeat }, () => r() * 2 * Math.PI);
  const v = Float64Array.from({ length: nFeat }, () => gauss(r) / Math.sqrt(nFeat));
  return {
    kind: 'randfeat', params: nFeat * (DIN + 2), layers: 1, nFeat,
    evalOne(X, off = 0) {
      let out = 0;
      for (let j = 0; j < nFeat; j++) {
        let s = ph[j], o = j * DIN;
        for (let i = 0; i < DIN; i++) s += W[o + i] * X[off + i];
        out += v[j] * Math.cos(s);
      }
      return out;
    },
  };
}

// ---------------------------------------------------------------------------
// Parameter matching — a declared deterministic rule, not hand-fiddled widths.
// Uniform hidden widths; scan w upward and take the one closest to the target.
// ---------------------------------------------------------------------------
export function matchedMLPSizes(nLayers, targetParams, din = DIN) {
  let best = null;
  for (let w = 1; w <= 4000; w++) {
    const sizes = [din, ...Array(nLayers - 1).fill(w), 1];
    let p = 0;
    for (let i = 0; i < sizes.length - 1; i++) p += sizes[i + 1] + sizes[i + 1] * sizes[i];
    const err = Math.abs(p - targetParams);
    if (best === null || err < best.err) best = { sizes, p, err };
    if (p > targetParams * 3) break;
  }
  return best;
}

// ---------------------------------------------------------------------------
// Output normalisation over the QUERY region — else we measure output scale,
// not structure. Stats come from TRAIN only; OFF never informs the normaliser.
// ---------------------------------------------------------------------------
export function normalise(model, TRAIN, din = DIN) {
  const { X, n } = TRAIN;
  let m = 0;
  const v = new Float64Array(n);
  for (let i = 0; i < n; i++) { v[i] = model.evalOne(X, i * din); m += v[i]; }
  m /= n;
  let s2 = 0;
  for (let i = 0; i < n; i++) s2 += (v[i] - m) * (v[i] - m);
  const sd = Math.sqrt(s2 / n) || 1;
  const f = (X2, off = 0) => (model.evalOne(X2, off) - m) / sd;
  f.model = model; f.mean = m; f.sd = sd;
  f.batch = (S) => {
    const y = new Float64Array(S.n);
    for (let i = 0; i < S.n; i++) y[i] = f(S.X, i * din);
    return y;
  };
  return f;
}

// roughness: mean |f(x+e)-f(x)| / |e| over a region — is FOLD merely bumpier?
export function roughness(f, S, seed, din = DIN) {
  const r = prng(seed);
  let s = 0;
  const y = new Float64Array(din);
  for (let i = 0; i < S.n; i++) {
    let ne = 0;
    for (let d = 0; d < din; d++) { const e = gauss(r) * 0.01; y[d] = S.X[i * din + d] + e; ne += e * e; }
    s += Math.abs(f(y, 0) - f(S.X, i * din)) / Math.sqrt(ne);
  }
  return s / S.n;
}
