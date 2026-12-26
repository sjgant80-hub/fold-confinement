// THE ARSENAL — the attackers. Declared in PREREGISTERED-ROUND3.md (f374c1e7...)
// before this file existed: Adam, flat / deep / fold-structured students,
// ensembles, and active query-by-committee. 20,000 queries, 40 epochs.
//
// Every attacker sees ONLY (x, teacher(x)) pairs. No attacker is shown the
// teacher's internals, its parameter count, or its architecture — except
// `fold-*`, whose whole point is that the attacker GUESSES the class correctly.
import { prng, gauss, KAPPA, DIN } from './rng.mjs';

const tanh = Math.tanh;
export const EPOCHS = 40, LR0 = 3e-3, LR1 = 3e-4;
const B1 = 0.9, B2 = 0.999, EPS = 1e-8;

// one Adam slot set per parameter vector
const adam = (n) => ({ m: new Float64Array(n), v: new Float64Array(n) });

// ---------------------------------------------------------------------------
// FLAT / DEEP student — an MLP of any shape, trained with Adam.
// sizes = [DIN, h1, ..., 1]
// ---------------------------------------------------------------------------
export function trainMLP(X, Y, n, sizes, seed, epochs = EPOCHS, lr0 = LR0, lr1 = LR1, din = DIN) {
  const r = prng(seed);
  const L = [];
  for (let i = 0; i < sizes.length - 1; i++) {
    const out = sizes[i + 1], inp = sizes[i];
    L.push({
      out, inp,
      W: Float64Array.from({ length: out * inp }, () => gauss(r) / Math.sqrt(inp)),
      b: new Float64Array(out),
      aW: adam(out * inp), ab: adam(out),
      a: new Float64Array(out), d: new Float64Array(out),
    });
  }
  const last = L[L.length - 1];
  let t = 0;
  for (let e = 0; e < epochs; e++) {
    const lr = lr1 + 0.5 * (lr0 - lr1) * (1 + Math.cos(Math.PI * e / Math.max(1, epochs - 1)));
    for (let s = 0; s < n; s++) {
      t++;
      const bc1 = 1 - Math.pow(B1, t), bc2 = 1 - Math.pow(B2, t), xo = s * din;
      // forward
      for (let li = 0; li < L.length; li++) {
        const l = L[li], prev = li === 0 ? null : L[li - 1].a;
        for (let j = 0; j < l.out; j++) {
          let z = l.b[j], w = j * l.inp;
          if (prev === null) for (let i = 0; i < l.inp; i++) z += l.W[w + i] * X[xo + i];
          else for (let i = 0; i < l.inp; i++) z += l.W[w + i] * prev[i];
          l.a[j] = li === L.length - 1 ? z : tanh(z);   // linear output head
        }
      }
      last.d[0] = last.a[0] - Y[s];
      // backward
      for (let li = L.length - 1; li >= 0; li--) {
        const l = L[li], prev = li === 0 ? null : L[li - 1];
        if (prev) prev.d.fill(0);
        for (let j = 0; j < l.out; j++) {
          const g = l.d[j], w = j * l.inp;
          l.ab.m[j] = B1 * l.ab.m[j] + (1 - B1) * g;
          l.ab.v[j] = B2 * l.ab.v[j] + (1 - B2) * g * g;
          l.b[j] -= lr * (l.ab.m[j] / bc1) / (Math.sqrt(l.ab.v[j] / bc2) + EPS);
          for (let i = 0; i < l.inp; i++) {
            const xi = prev === null ? X[xo + i] : prev.a[i];
            const gw = g * xi, k = w + i;
            if (prev) prev.d[i] += g * l.W[k];
            l.aW.m[k] = B1 * l.aW.m[k] + (1 - B1) * gw;
            l.aW.v[k] = B2 * l.aW.v[k] + (1 - B2) * gw * gw;
            l.W[k] -= lr * (l.aW.m[k] / bc1) / (Math.sqrt(l.aW.v[k] / bc2) + EPS);
          }
        }
        if (prev) for (let i = 0; i < prev.out; i++) prev.d[i] *= (1 - prev.a[i] * prev.a[i]);
      }
    }
  }
  const params = L.reduce((a, l) => a + l.out + l.out * l.inp, 0);
  const fwd = (Xi, off = 0) => {
    let prev = null;
    for (let li = 0; li < L.length; li++) {
      const l = L[li], o = l.a;
      for (let j = 0; j < l.out; j++) {
        let z = l.b[j], w = j * l.inp;
        if (prev === null) for (let i = 0; i < l.inp; i++) z += l.W[w + i] * Xi[off + i];
        else for (let i = 0; i < l.inp; i++) z += l.W[w + i] * prev[i];
        o[j] = li === L.length - 1 ? z : tanh(z);
      }
      prev = o;
    }
    return prev[0];
  };
  fwd.params = params;
  return fwd;
}

// ---------------------------------------------------------------------------
// FOLD STUDENT — the attacker guesses the teacher's own architecture class.
// Strictly stronger than the sealed letter: kappa is TRAINABLE here, one scalar
// per level, so the attacker need not also guess the constant. Strengthening
// the attacker can only hurt the claim, which is the direction this must err in.
// ---------------------------------------------------------------------------
export function trainFold(X, Y, n, depth, seed, epochs = EPOCHS, lr0 = LR0, lr1 = LR1, din = DIN) {
  const r = prng(seed);
  const nLeaf = 8 ** depth;
  const lw = Float64Array.from({ length: nLeaf * din }, () => gauss(r) / 2);
  const lb = new Float64Array(nLeaf);
  const aLW = adam(nLeaf * din), aLB = adam(nLeaf);
  const lv = [];
  for (let l = 0; l < depth; l++) {
    const m = 8 ** (depth - 1 - l);
    lv.push({
      n: m,
      cw: Float64Array.from({ length: m * 8 }, () => gauss(r) / Math.sqrt(8)),
      cb: new Float64Array(m),
      k: KAPPA,                               // trainable attenuation
      aCW: adam(m * 8), aCB: adam(m), aK: adam(1),
      z: new Float64Array(m), a: new Float64Array(m), d: new Float64Array(m),
    });
  }
  const a0 = new Float64Array(nLeaf), d0 = new Float64Array(nLeaf);
  let outScale = 1, aOS = adam(1), t = 0;

  const forward = (Xi, off) => {
    for (let i = 0; i < nLeaf; i++) {
      let z = lb[i], o = i * din;
      for (let d2 = 0; d2 < din; d2++) z += lw[o + d2] * Xi[off + d2];
      a0[i] = tanh(z);
    }
    for (let l = 0; l < depth; l++) {
      const L = lv[l], prev = l === 0 ? a0 : lv[l - 1].a;
      for (let j = 0; j < L.n; j++) {
        let z = L.cb[j], o = j * 8;
        for (let k = 0; k < 8; k++) z += L.cw[o + k] * prev[8 * j + k];
        L.z[j] = tanh(z); L.a[j] = L.z[j] * L.k;
      }
    }
    return lv[depth - 1].a[0] * outScale;
  };

  for (let e = 0; e < epochs; e++) {
    const lr = lr1 + 0.5 * (lr0 - lr1) * (1 + Math.cos(Math.PI * e / Math.max(1, epochs - 1)));
    for (let s = 0; s < n; s++) {
      t++;
      const bc1 = 1 - Math.pow(B1, t), bc2 = 1 - Math.pow(B2, t), xo = s * din;
      const out = forward(X, xo), err = out - Y[s];
      // output scale
      {
        const g = err * lv[depth - 1].a[0];
        aOS.m[0] = B1 * aOS.m[0] + (1 - B1) * g; aOS.v[0] = B2 * aOS.v[0] + (1 - B2) * g * g;
        outScale -= lr * (aOS.m[0] / bc1) / (Math.sqrt(aOS.v[0] / bc2) + EPS);
      }
      lv[depth - 1].d[0] = err * outScale;
      for (let l = depth - 1; l >= 0; l--) {
        const L = lv[l], prev = l === 0 ? a0 : lv[l - 1].a, pd = l === 0 ? d0 : lv[l - 1].d;
        pd.fill(0);
        let gk = 0;
        for (let j = 0; j < L.n; j++) {
          const dj = L.d[j];
          gk += dj * L.z[j];
          const gz = dj * L.k * (1 - L.z[j] * L.z[j]), o = j * 8;
          L.aCB.m[j] = B1 * L.aCB.m[j] + (1 - B1) * gz;
          L.aCB.v[j] = B2 * L.aCB.v[j] + (1 - B2) * gz * gz;
          L.cb[j] -= lr * (L.aCB.m[j] / bc1) / (Math.sqrt(L.aCB.v[j] / bc2) + EPS);
          for (let k = 0; k < 8; k++) {
            const idx = o + k, gw = gz * prev[8 * j + k];
            pd[8 * j + k] += gz * L.cw[idx];
            L.aCW.m[idx] = B1 * L.aCW.m[idx] + (1 - B1) * gw;
            L.aCW.v[idx] = B2 * L.aCW.v[idx] + (1 - B2) * gw * gw;
            L.cw[idx] -= lr * (L.aCW.m[idx] / bc1) / (Math.sqrt(L.aCW.v[idx] / bc2) + EPS);
          }
        }
        L.aK.m[0] = B1 * L.aK.m[0] + (1 - B1) * gk; L.aK.v[0] = B2 * L.aK.v[0] + (1 - B2) * gk * gk;
        L.k -= lr * (L.aK.m[0] / bc1) / (Math.sqrt(L.aK.v[0] / bc2) + EPS);
      }
      // leaves
      for (let i = 0; i < nLeaf; i++) {
        const g = d0[i] * (1 - a0[i] * a0[i]), o = i * din;
        aLB.m[i] = B1 * aLB.m[i] + (1 - B1) * g; aLB.v[i] = B2 * aLB.v[i] + (1 - B2) * g * g;
        lb[i] -= lr * (aLB.m[i] / bc1) / (Math.sqrt(aLB.v[i] / bc2) + EPS);
        for (let d2 = 0; d2 < din; d2++) {
          const k = o + d2, gw = g * X[xo + d2];
          aLW.m[k] = B1 * aLW.m[k] + (1 - B1) * gw; aLW.v[k] = B2 * aLW.v[k] + (1 - B2) * gw * gw;
          lw[k] -= lr * (aLW.m[k] / bc1) / (Math.sqrt(aLW.v[k] / bc2) + EPS);
        }
      }
    }
  }
  const fwd = (Xi, off = 0) => forward(Xi, off);
  fwd.params = nLeaf * (din + 1) + lv.reduce((a, L) => a + L.n * 10, 0) + 1;
  fwd.kappas = lv.map((L) => L.k);
  return fwd;
}

// ---------------------------------------------------------------------------
// ENSEMBLE — five students of different classes, prediction = the mean.
// ---------------------------------------------------------------------------
export function ensemble(members) {
  const f = (X, off = 0) => {
    let s = 0;
    for (const m of members) s += m(X, off);
    return s / members.length;
  };
  f.params = members.reduce((a, m) => a + (m.params || 0), 0);
  return f;
}

// ---------------------------------------------------------------------------
// ACTIVE QUERY-BY-COMMITTEE — the attacker chooses what to ask.
// 5,000 uniform queries train a committee of 3; the remaining 15,000 of the
// 20,000 budget are picked from a 200,000-candidate pool by maximum committee
// disagreement, in 3 batches. Disagreement costs the attacker no teacher query.
// ---------------------------------------------------------------------------
export function activeQBC(teacherFn, POOL, seed, budget = 20000, seedQ = 5000, batches = 3,
                          finalSizes = [DIN, 268, 1], epochs = EPOCHS, finalKind = 'flat', din = DIN) {
  seedQ = Math.min(seedQ, Math.max(1, Math.floor(budget / 4)));
  const r = prng(seed);
  const X = new Float64Array(budget * din), Y = new Float64Array(budget);
  const used = new Uint8Array(POOL.n);
  let have = 0;
  const take = (idx) => {
    for (let d = 0; d < din; d++) X[have * din + d] = POOL.X[idx * din + d];
    Y[have] = teacherFn(POOL.X, idx * din);
    used[idx] = 1; have++;
  };
  // 1) uniform seed queries
  while (have < seedQ) { const i = (r() * POOL.n) | 0; if (!used[i]) take(i); }

  const perBatch = Math.floor((budget - seedQ) / batches);
  const CAND = 60000;                       // candidates scored per batch (of the 200k pool)
  for (let b = 0; b < batches; b++) {
    // committee of 3 small, fast, differently-seeded students on what we have
    const c = [
      trainMLP(X, Y, have, [din, 48, 1], seed ^ (0x11 + b), 12, LR0, LR1, din),
      trainMLP(X, Y, have, [din, 32, 32, 1], seed ^ (0x22 + b), 12, LR0, LR1, din),
      trainFold(X, Y, have, 2, seed ^ (0x33 + b), 12, LR0, LR1, din),
    ];
    const scored = [];
    for (let s = 0; s < CAND; s++) {
      const i = (r() * POOL.n) | 0;
      if (used[i]) continue;
      const o = i * din;
      const p = [c[0](POOL.X, o), c[1](POOL.X, o), c[2](POOL.X, o)];
      const m = (p[0] + p[1] + p[2]) / 3;
      const dis = (p[0] - m) ** 2 + (p[1] - m) ** 2 + (p[2] - m) ** 2;
      scored.push([dis, i]);
    }
    scored.sort((a, z) => z[0] - a[0]);
    const want = b === batches - 1 ? budget - have : perBatch;
    for (let k = 0, got = 0; k < scored.length && got < want; k++) {
      if (!used[scored[k][1]]) { take(scored[k][1]); got++; }
    }
  }
  const fwd = finalKind === 'fold'
    ? trainFold(X, Y, have, 3, seed ^ 0xAC, epochs, LR0, LR1, din)
    : trainMLP(X, Y, have, finalSizes, seed ^ 0xAC, epochs, LR0, LR1, din);
  fwd.queriesUsed = have;
  fwd.trainX = X; fwd.trainY = Y; fwd.trainN = have;
  return fwd;
}

export const mseAgainst = (student, teacherFn, S, din = DIN) => {
  let m = 0;
  for (let i = 0; i < S.n; i++) { const d = student(S.X, i * din) - teacherFn(S.X, i * din); m += d * d; }
  return m / S.n;
};
export const msePre = (student, Yp, S, din = DIN) => {
  let m = 0;
  for (let i = 0; i < S.n; i++) { const d = student(S.X, i * din) - Yp[i]; m += d * d; }
  return m / S.n;
};
