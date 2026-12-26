// The round-3 kernel must rebuild rounds 1/2's teachers EXACTLY, or nothing
// carries over and every comparison with the sealed numbers is a lie.
// Pure node, no deps:  node test/identity.test.mjs
import { prng, gauss, SEED, KAPPA, DIN } from '../kernel/rng.mjs';
import { buildFold, buildMLP, buildRandFeat, matchedMLPSizes, normalise, roughness } from '../kernel/teachers.mjs';

let fails = 0;
const ok = (name, cond, detail = '') => {
  console.log((cond ? '  PASS  ' : '  FAIL  ') + name + (detail ? '  ' + detail : ''));
  if (!cond) fails++;
};

// --- round 1's recursive fold, copied verbatim from src/run.mjs -------------
const tanh = Math.tanh;
const buildFoldR1 = (depth, r) => {
  if (depth === 0) return { kind: 'leaf', w: Array.from({ length: DIN }, () => gauss(r)), b: gauss(r) * 0.1 };
  return { kind: 'cube', kids: Array.from({ length: 8 }, () => buildFoldR1(depth - 1, r)),
    cw: Array.from({ length: 8 }, () => gauss(r)), cb: gauss(r) * 0.1 };
};
const fwdFoldR1 = (n, x) => {
  if (n.kind === 'leaf') { let s = n.b; for (let i = 0; i < DIN; i++) s += n.w[i] * x[i]; return tanh(s); }
  let s = n.cb; for (let i = 0; i < 8; i++) s += n.cw[i] * fwdFoldR1(n.kids[i], x);
  return tanh(s) * KAPPA;
};
const buildMLPR1 = (sizes, r) => sizes.slice(0, -1).map((s, i) => ({
  W: Array.from({ length: sizes[i + 1] }, () => Array.from({ length: s }, () => gauss(r) / Math.sqrt(s))),
  b: Array.from({ length: sizes[i + 1] }, () => gauss(r) * 0.1) }));
const fwdMLPR1 = (L, x) => {
  let a = x;
  for (let l = 0; l < L.length; l++) {
    const o = new Array(L[l].b.length);
    for (let j = 0; j < o.length; j++) { let s = L[l].b[j], W = L[l].W[j];
      for (let i = 0; i < a.length; i++) s += W[i] * a[i]; o[j] = tanh(s); }
    a = o;
  }
  return a[0];
};

console.log('identity: the round-3 kernel vs the round-1 harness, same seeds');

for (const depth of [1, 2, 3]) {
  const r1 = buildFoldR1(depth, prng(SEED ^ 0xA1));
  const k = buildFold(depth, SEED ^ 0xA1, KAPPA);
  const rr = prng(0xBEEF + depth);
  let worst = 0;
  const xs = [];
  for (let t = 0; t < 400; t++) { const x = Array.from({ length: DIN }, () => rr() * 4 - 2); xs.push(x); }
  for (const x of xs) worst = Math.max(worst, Math.abs(fwdFoldR1(r1, x) - k.evalOne(Float64Array.from(x), 0)));
  ok(`FOLD depth ${depth} — flattened kernel == recursive round-1 builder`, worst < 1e-12, `max |diff| ${worst.toExponential(2)}`);
}

{
  const r1 = buildMLPR1([DIN, 22, 12, 1], prng(SEED ^ 0xB2));
  const k = buildMLP([DIN, 22, 12, 1], SEED ^ 0xB2);
  const rr = prng(0xCAFE);
  let worst = 0;
  for (let t = 0; t < 400; t++) {
    const x = Array.from({ length: DIN }, () => rr() * 4 - 2);
    worst = Math.max(worst, Math.abs(fwdMLPR1(r1, x) - k.evalOne(Float64Array.from(x), 0)));
  }
  ok('DEEP-PLAIN [4,22,12,1] — kernel == round-1 builder', worst < 1e-12, `max |diff| ${worst.toExponential(2)}`);
}

// --- parameter counts the pre-registration depends on ----------------------
const counts = [1, 2, 3, 4].map((d) => buildFold(d, SEED ^ 0xA1 ^ d, KAPPA).params);
ok('FOLD param counts 49 / 401 / 3217 / 25745', JSON.stringify(counts) === '[49,401,3217,25745]', counts.join(' '));

for (const d of [1, 2, 3, 4]) {
  const target = buildFold(d, SEED ^ 0xA1 ^ d, KAPPA).params;
  const { sizes, p } = matchedMLPSizes(d + 1, target);
  const within = Math.abs(p - target) / target;
  ok(`DEEP${d} matches FOLD${d} params within 10%`, within <= 0.10, `${sizes.join('-')} = ${p} vs ${target}  (${(within * 100).toFixed(1)}%)`);
}

// --- a fold with kappa=1 must NOT equal a fold with kappa=0.618 -------------
{
  const a = buildFold(2, SEED ^ 0xA1 ^ 2, KAPPA), b = buildFold(2, SEED ^ 0xA1 ^ 2, 1.0);
  const x = Float64Array.from([0.3, -0.4, 0.1, 0.8]);
  ok('CUBE-NOATT really differs from FOLD', Math.abs(a.evalOne(x) - b.evalOne(x)) > 1e-6,
    `${a.evalOne(x).toFixed(6)} vs ${b.evalOne(x).toFixed(6)}`);
}

// --- the parts the page and the product depend on, pinned ------------------
{
  const f = buildFold(2, SEED ^ 0xA1 ^ 2, KAPPA);
  ok('a fold reports depth + 1 nonlinear layers', f.layers === 3, `layers ${f.layers}`);
  ok('a fold reports its leaf count', f.nLeaf === 64, `nLeaf ${f.nLeaf}`);
  const m = buildMLP([DIN, 7, 1], SEED ^ 0x1);
  const a = buildMLP([DIN, 7, 1], SEED ^ 0x1, KAPPA);
  ok('an un-attenuated MLP is kind "mlp"', m.kind === 'mlp', m.kind);
  ok('an attenuated MLP is kind "mlp-att"', a.kind === 'mlp-att', a.kind);
  ok('attenuation per layer really changes the function',
    Math.abs(m.evalOne(Float64Array.from([0.2, -0.3, 0.5, 0.1])) - a.evalOne(Float64Array.from([0.2, -0.3, 0.5, 0.1]))) > 1e-6);
  ok('an MLP reports its layer count', m.layers === 2 && buildMLP([DIN, 5, 5, 1], SEED).layers === 3);
  ok('an MLP reports its parameter count', m.params === 7 * DIN + 7 + 7 + 1, `params ${m.params}`);
}

// --- the normaliser: it must centre and scale, and it must not be the identity
{
  const r = prng(0x9E3779B9);
  const S = { X: Float64Array.from({ length: 500 * DIN }, () => r() * 2 - 1), n: 500 };
  const raw = buildMLP([DIN, 9, 1], SEED ^ 0x77);
  // a model whose output is deliberately far from mean 0, spread 1
  const shifted = { evalOne: (X, off = 0) => raw.evalOne(X, off) * 37 + 11 };
  const f = normalise(shifted, S);
  const v = f.batch(S);
  let m = 0; for (let i = 0; i < S.n; i++) m += v[i]; m /= S.n;
  let s2 = 0; for (let i = 0; i < S.n; i++) s2 += (v[i] - m) ** 2;
  const sd = Math.sqrt(s2 / S.n);
  ok('the normaliser centres on the query region', Math.abs(m) < 1e-10, `mean ${m.toExponential(2)}`);
  ok('the normaliser scales to spread 1', Math.abs(sd - 1) < 1e-10, `sd ${sd.toFixed(12)}`);
  ok('the normaliser is not the identity', Math.abs(f.sd - 1) > 1 && Math.abs(f.mean) > 1, `mean ${f.mean.toFixed(3)} sd ${f.sd.toFixed(3)}`);
  ok('every normalised value is finite', v.every(Number.isFinite));
  ok('batch length equals the sample count', v.length === S.n);
  // the same structure at two output scales must normalise to the SAME function:
  // that is the whole reason the measurement is of structure and not output size
  const g = normalise({ evalOne: (X, off = 0) => raw.evalOne(X, off) * 1000 }, S);
  const h = normalise(raw, S);
  let worst = 0;
  for (let i = 0; i < 200; i++) worst = Math.max(worst, Math.abs(g(S.X, i * DIN) - h(S.X, i * DIN)));
  ok('output scale is divided out: x1000 normalises to the same function', worst < 1e-9, `max |diff| ${worst.toExponential(2)}`);
}

// --- roughness: a real number, and sensitive to how bumpy the function is ---
{
  const r = prng(0x1234);
  const S = { X: Float64Array.from({ length: 300 * DIN }, () => r() * 2 - 1), n: 300 };
  const smooth = (X, off = 0) => X[off] * 0.5 + X[off + 1] * 0.25;
  const bumpy = (X, off = 0) => Math.sin(40 * X[off]) + Math.sin(40 * X[off + 1]);
  const a = roughness(smooth, S, 0xE5), b = roughness(bumpy, S, 0xE5);
  ok('roughness is a finite positive number', Number.isFinite(a) && a > 0, String(a));
  ok('a bumpier function measures rougher', b > a * 5, `${a.toFixed(3)} vs ${b.toFixed(3)}`);
  // For a linear f the probe measures |g.u| with u uniform on the sphere in DIN
  // dimensions, whose mean is |g| * gamma(d/2)/(sqrt(pi)*gamma((d+1)/2)) = |g| * 0.42441 at d=4.
  const want = Math.sqrt(0.5 ** 2 + 0.25 ** 2) * 0.424413;
  ok('roughness of a linear function matches theory to 5%',
    Math.abs(a - want) / want < 0.05, `${a.toFixed(5)} vs ${want.toFixed(5)}`);
  ok('roughness is deterministic from its seed', roughness(bumpy, S, 0xE5) === b);
  ok('a different probe seed gives a different draw', roughness(bumpy, S, 0xE6) !== b);
}

// --- random Fourier features: a real function, not a constant ---------------
{
  const rf = buildRandFeat(67, SEED ^ 0xF6);
  ok('randfeat reports its parameter count', rf.params === 67 * (DIN + 2), `params ${rf.params}`);
  const r = prng(0x55);
  const vals = Array.from({ length: 50 }, () => {
    const x = Float64Array.from({ length: DIN }, () => r() * 2 - 1);
    return rf.evalOne(x, 0);
  });
  ok('every randfeat output is finite', vals.every(Number.isFinite), vals.slice(0, 3).map((v) => v.toFixed(4)).join(' '));
  ok('randfeat is not a constant', Math.max(...vals) - Math.min(...vals) > 0.1);
  const x = Float64Array.from([0.1, 0.2, 0.3, 0.4]);
  ok('randfeat is deterministic', rf.evalOne(x, 0) === rf.evalOne(x, 0));
  ok('randfeat reads every input', rf.evalOne(Float64Array.from([0.1, 0.2, 0.3, 0.4])) !== rf.evalOne(Float64Array.from([0.1, 0.2, 0.3, 0.9])));
}

// --- the matcher picks the closest width, and says what it picked -----------
{
  const a = matchedMLPSizes(3, 401);
  ok('matchedMLPSizes returns sizes and the count it reached', a.sizes.length === 4 && a.p > 0, `${a.sizes.join('-')} = ${a.p}`);
  ok('it is the closest uniform width, not merely a close one', (() => {
    for (let w = 1; w <= 200; w++) {
      const sz = [DIN, w, w, 1];
      let p = 0;
      for (let i = 0; i < sz.length - 1; i++) p += sz[i + 1] + sz[i + 1] * sz[i];
      if (Math.abs(p - 401) < Math.abs(a.p - 401)) return false;
    }
    return true;
  })(), `${a.sizes.join('-')} = ${a.p}`);
  ok('a 2-layer match of 49 parameters is 4-8-1', matchedMLPSizes(2, 49).sizes.join('-') === '4-8-1');
  ok('the matcher takes an input width of its own', matchedMLPSizes(2, 100, 10).sizes[0] === 10);
}

console.log(fails ? `\n${fails} FAILED` : '\nall identity checks pass');
process.exit(fails ? 1 : 0);
