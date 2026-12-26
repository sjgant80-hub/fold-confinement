// Deterministic PRNG — the same mulberry32 used by rounds 1/2/2b, so teachers
// built with the same seed are byte-identical across rounds.
export const prng = (s) => () => {
  s |= 0; s = (s + 0x6D2B79F5) | 0;
  let t = Math.imul(s ^ (s >>> 15), 1 | s);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};

export const gauss = (r) => {          // Box-Muller
  const u = Math.max(r(), 1e-12), v = r();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
};

export const SEED = 0x5EED_C0DE;
export const KAPPA = 0.6180339887498949;   // 1/phi — signal surviving one fold
export const PHI = 1.6180339887498949;     // density gained per fold
export const DIN = 4;

// A packed sample set: X is n*DIN doubles.
export const sample = (n, lo, hi, r) => {
  const X = new Float64Array(n * DIN);
  for (let i = 0; i < n * DIN; i++) X[i] = lo + (hi - lo) * r();
  return { X, n };
};
