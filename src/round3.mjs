// ROUND 3 — one teacher, the whole arsenal. Sealed in PREREGISTERED-ROUND3.md
// (sha256 f374c1e75d54ca75e5308a43f3a2f00a6f11c2d6d5d0f56b36ac7b84914f6d21)
// BEFORE this file existed; git records the order.
//
//   node src/round3.mjs --teacher FOLD2          -> out/FOLD2.json
//   node src/round3.mjs --list
//
// Deterministic from SEED 0x5EEDC0DE and the teacher id alone. Any order, any
// machine, same numbers.
import fs from 'node:fs';
import path from 'node:path';
import { prng, sample, SEED, KAPPA, DIN } from '../kernel/rng.mjs';
import { buildFold, buildMLP, buildRandFeat, matchedMLPSizes, normalise, roughness } from '../kernel/teachers.mjs';
import { runArsenal, ARSENAL, hash } from '../kernel/arsenal.mjs';

export const N_TRAIN = 20000, N_HELD = 4000, N_OFF = 4000, N_POOL = 200000;

// --- the sealed split, built once in a fixed order, never reshuffled ---------
export function buildSets() {
  const r0 = prng(SEED);
  const TRAIN = sample(N_TRAIN, -1, 1, r0);
  const HELD = sample(N_HELD, -1, 1, r0);
  const a = sample(N_OFF / 2, 1, 2, r0), b = sample(N_OFF / 2, -2, -1, r0);
  const OFF = { X: new Float64Array(N_OFF * DIN), n: N_OFF };
  OFF.X.set(a.X, 0); OFF.X.set(b.X, a.X.length);
  const POOL = sample(N_POOL, -1, 1, r0);
  return { TRAIN, HELD, OFF, POOL };
}

// --- the thirteen teachers, each built from the seed and its own offset ------
export function buildTeacher(id) {
  const foldDepth = { FOLD1: 1, FOLD2: 2, FOLD3: 3, FOLD4: 4 }[id];
  if (foldDepth) return { m: buildFold(foldDepth, SEED ^ 0xA1 ^ foldDepth, KAPPA), note: `recursive cube, fold-depth ${foldDepth}, x kappa per fold` };
  const deepN = { DEEP1: 1, DEEP2: 2, DEEP3: 3, DEEP4: 4 }[id];
  if (deepN) {
    const target = buildFold(deepN, SEED ^ 0xA1 ^ deepN, KAPPA).params;
    const { sizes, p } = matchedMLPSizes(deepN + 1, target);
    return { m: buildMLP(sizes, SEED ^ 0xB2 ^ deepN), note: `plain MLP ${sizes.join('-')}, ${deepN + 1} nonlinear layers, params ${p} vs FOLD${deepN} ${target}` };
  }
  if (id === 'DEEP2-R2') return { m: buildMLP([DIN, 22, 12, 1], SEED ^ 0xB2), note: 'the exact DEEP-PLAIN of rounds 1/2, carried forward for continuity' };
  if (id === 'FOLD2-R2') return { m: buildFold(2, SEED ^ 0xA1, KAPPA), note: 'the exact FOLD teacher of rounds 1/2 — the thing the weak attacker could not clone, now hit with the competent arsenal' };
  if (id === 'FLAT') return { m: buildMLP([DIN, 67, 1], SEED ^ 0xC3), note: 'one wide layer — the floor' };
  if (id === 'CUBE-NOATT') return { m: buildFold(2, SEED ^ 0xA1 ^ 2, 1.0), note: 'cube topology, NO attenuation (kappa = 1) — topology alone' };
  if (id === 'ATT-NOCUBE') {
    const target = buildFold(2, SEED ^ 0xA1 ^ 2, KAPPA).params;
    const { sizes, p } = matchedMLPSizes(3, target);
    return { m: buildMLP(sizes, SEED ^ 0xB2 ^ 2, KAPPA), note: `plain MLP ${sizes.join('-')} with kappa attenuation per layer, NO cube — attenuation alone (params ${p})` };
  }
  if (id === 'RANDFEAT') return { m: buildRandFeat(67, SEED ^ 0xF6), note: 'random Fourier features, fixed frequencies and phases, random readout' };
  throw new Error('unknown teacher ' + id);
}

export const TEACHERS = ['FOLD1', 'DEEP1', 'FOLD2', 'DEEP2', 'FOLD3', 'DEEP3', 'FOLD4', 'DEEP4',
  'FOLD2-R2', 'DEEP2-R2', 'FLAT', 'CUBE-NOATT', 'ATT-NOCUBE', 'RANDFEAT'];

export function runTeacher(id, sets) {
  const { m, note } = buildTeacher(id);
  const f = normalise(m, sets.TRAIN);
  const Ytr = f.batch(sets.TRAIN), Yhe = f.batch(sets.HELD), Yof = f.batch(sets.OFF);
  const rough = roughness(f, sets.HELD, SEED ^ 0xE5);
  const t0 = Date.now();
  const rows = runArsenal(f, { ...sets, Ytr, Yhe, Yof }, { seed: SEED ^ 0xD4 ^ hash(id) });
  return {
    v: 'fold-confinement-round3/1', teacher: id, note,
    kind: m.kind, params: m.params, layers: m.layers, kappa: m.kappa ?? m.attenuation ?? null,
    roughness: rough, norm: { mean: f.mean, sd: f.sd },
    queries: N_TRAIN, epochs: 40, optimiser: 'adam', seed: '0x' + SEED.toString(16),
    rows, totalMs: Date.now() - t0,
  };
}

if (import.meta.url === `file://${process.argv[1].replace(/\\/g, '/')}` || process.argv[1]?.endsWith('round3.mjs')) {
  const arg = (k) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : null; };
  if (process.argv.includes('--list')) { console.log(TEACHERS.join('\n')); process.exit(0); }
  const id = arg('--teacher');
  if (!id) { console.error('usage: node src/round3.mjs --teacher <id>   (--list for ids)'); process.exit(2); }
  const sets = buildSets();
  const res = runTeacher(id, sets);
  const dir = path.join(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')), '..', 'out');
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, id + '.json'), JSON.stringify(res, null, 1));
  const b = res.rows.filter((r) => r.train !== null).sort((a, z) => a.train - z.train)[0];
  console.log(`${id.padEnd(11)} params ${String(res.params).padStart(6)}  rough ${res.roughness.toFixed(3)}  best ${b ? b.id + ' ' + b.train.toExponential(3) : 'ALL DIVERGED'}  ${(res.totalMs / 1000).toFixed(0)}s`);
}
