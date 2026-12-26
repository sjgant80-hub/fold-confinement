// src/claims.mjs is the one place every sealed threshold lives, so this test
// pins every bar and every branch. A mutant that moves a threshold, flips a
// comparison or drops a verdict has to die here.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { CLAIMS, THRESHOLDS, verdicts, receipts, analyse } from '../src/claims.mjs';

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..');
const ARS = ['flat-67', 'flat-134', 'flat-268', 'flat-536', 'deep-64', 'deep-96', 'fold-d2', 'fold-d3', 'ens-5', 'active-qbc', 'active-deep', 'active-fold'];
const caps = { 'flat-67': 1, 'flat-134': 2, 'flat-268': 4, 'flat-536': 8, 'deep-64': 4, 'deep-96': 8, 'fold-d2': 1, 'fold-d3': 4, 'ens-5': 8, 'active-qbc': 4, 'active-deep': 8, 'active-fold': 8 };

/** a teacher whose attackers all reach `v`, with overrides per attacker id */
const T = (v, rough, over = {}) => ({
  params: 401, layers: 3, roughness: rough,
  rows: ARS.map((id) => ({ id, cap: caps[id], diverged: false, train: over[id] ?? v, held: (over[id] ?? v) * 1.2, off: (over[id] ?? v) * 4 })),
});
/** a whole run: depth arm, null suite and continuity, each at a chosen level */
const mkRun = (o = {}) => ({
  v: 'test', teachers: {
    FOLD1: T(o.f1 ?? 1.5e-5, 0.6), DEEP1: T(o.d1 ?? 1e-5, 0.65),
    FOLD2: T(o.f2 ?? 5e-4, o.rf2 ?? 0.94, o.f2over), DEEP2: T(o.d2 ?? 5e-5, o.rd2 ?? 0.78),
    FOLD3: T(o.f3 ?? 2e-3, 1.19), DEEP3: T(o.d3 ?? 3e-5, 0.69),
    FOLD4: T(o.f4 ?? 5e-3, 1.21), DEEP4: T(o.d4 ?? 1.3e-4, 0.78),
    'FOLD2-R2': T(2e-4, 0.65), 'DEEP2-R2': T(1.7e-5, 0.71),
    FLAT: T(2e-5, 0.69), 'CUBE-NOATT': T(o.cube ?? 7e-4, 0.92),
    'ATT-NOCUBE': T(o.att ?? 4e-5, 0.77), RANDFEAT: T(o.rand ?? 1.4e-3, 1.3),
  },
});
const by = (vs, id) => vs.find((v) => v.id === id);

test('with no run every claim is PENDING, never passed and never failed', () => {
  for (const r of [null, undefined, {}, { teachers: {} }, { teachers: { FOLD2: {} } }]) {
    const vs = verdicts(r);
    assert.equal(vs.length, CLAIMS.length);
    assert.ok(vs.every((v) => v.pass === null), 'a claim with no run behind it must be pending');
    assert.deepEqual(receipts(r), []);
  }
});

test('verdicts are total: a malformed run never throws', () => {
  for (const r of [{ teachers: { FOLD2: { rows: 'nope' }, DEEP2: { rows: [] } } },
                   { teachers: { FOLD2: { rows: [{ id: 'x', train: NaN }] }, DEEP2: { rows: [{ id: 'x', train: 1 }] } } },
                   { teachers: { FOLD2: { rows: [{ id: 'x', train: 1 }] }, DEEP2: { rows: [{ id: 'x', train: 0 }] } } }]) {
    assert.doesNotThrow(() => verdicts(r));
    assert.doesNotThrow(() => receipts(r));
  }
});

test('C1 — the competence gate is exactly 0.001 and it can fail', () => {
  assert.equal(THRESHOLDS.arsenal_competence, 0.001);
  assert.equal(by(verdicts(mkRun({ d2: 9e-4 })), 'C1').pass, true, 'just inside must pass');
  assert.equal(by(verdicts(mkRun({ d2: 0.001 })), 'C1').pass, true, 'exactly on the bar must pass');
  assert.equal(by(verdicts(mkRun({ d2: 0.0011 })), 'C1').pass, false, 'just outside must fail');
});

test('C2 — the primary bar is 4.0x and both sides of it bite', () => {
  assert.equal(THRESHOLDS.H3_survives, 4.0);
  assert.equal(THRESHOLDS.H3_dies, 1.5);
  assert.equal(by(verdicts(mkRun({ d2: 1e-4, f2: 4e-4 })), 'C2').pass, true, '4.0x exactly must pass');
  assert.equal(by(verdicts(mkRun({ d2: 1e-4, f2: 3.9e-4 })), 'C2').pass, false, 'below 4.0x must fail');
  const A = analyse(mkRun({ d2: 1e-4, f2: 1.1e-4 }));
  assert.ok(A.R2 < THRESHOLDS.H3_dies, 'a competent attacker that walks through must show as a dead claim');
});

test('C3 — parity is 3.0x, and the void closes either way', () => {
  assert.equal(THRESHOLDS.parity, 3.0);
  const noParity = analyse(mkRun({ d2: 1e-4, f2: 5e-4 }));
  assert.equal(noParity.parityReached, false);
  assert.equal(by(verdicts(mkRun({ d2: 1e-4, f2: 5e-4 })), 'C3').pass, true, 'no parity is still a closed void');
  const parity = analyse(mkRun({ d2: 1e-4, f2: 5e-4, f2over: { 'fold-d3': 2e-4 } }));
  assert.equal(parity.parityReached, true, '2e-4 is inside 3x of 1e-4');
  assert.equal(parity.h1.attacker, 'fold-d3');
  assert.ok(parity.h1.ratio !== null, 'once parity is reached H1 must be answered');
  assert.equal(THRESHOLDS.H1_offdist, 2.0, 'the round-1 off-distribution bar must not move');
});

test('C4 — the depth curve must be monotone AND span 2.0x', () => {
  assert.equal(THRESHOLDS.H5_span, 2.0);
  // climbing all the way: passes
  const up = mkRun({ f1: 1e-5, d1: 1e-5, f2: 4e-4, d2: 1e-4, f3: 2e-3, d3: 1e-4, f4: 1e-2, d4: 1e-4 });
  assert.equal(by(verdicts(up), 'C4').pass, true);
  // the real shape: climbs then falls at depth 4 -> fails, however big the span
  const fall = mkRun({ f1: 1e-5, d1: 1e-5, f2: 4e-4, d2: 1e-4, f3: 8e-3, d3: 1e-4, f4: 4e-3, d4: 1e-4 });
  const A = analyse(fall);
  assert.ok(A.span >= 2.0, 'the span alone is not enough');
  assert.equal(A.monotone, false);
  assert.equal(by(verdicts(fall), 'C4').pass, false, 'a fall at the end must kill it even with a big span');
  // a flat curve fails too
  const flat = mkRun({ f1: 1e-4, d1: 1e-5, f2: 1e-4, d2: 1e-5, f3: 1e-4, d3: 1e-5, f4: 1e-4, d4: 1e-5 });
  assert.equal(by(verdicts(flat), 'C4').pass, false);
});

test('C5 — the quantitative band is [1.31, 5.24] and a step outside rejects it', () => {
  assert.deepEqual(THRESHOLDS.H5q_band, [1.31, 5.24]);
  // every step x2.618 -> inside
  const r = 2.618;
  const inBand = mkRun({ d1: 1e-4, f1: 1e-4, d2: 1e-4, f2: 1e-4 * r, d3: 1e-4, f3: 1e-4 * r * r, d4: 1e-4, f4: 1e-4 * r * r * r });
  assert.equal(by(verdicts(inBand), 'C5').pass, true);
  const out = mkRun({ d1: 1e-4, f1: 1e-4, d2: 1e-4, f2: 1e-3, d3: 1e-4, f3: 1e-2, d4: 1e-4, f4: 1e-1 });
  assert.equal(by(verdicts(out), 'C5').pass, false, 'a 10x step is outside the band');
});

test('C6 — a random-feature control that resists as well kills the attribution', () => {
  assert.equal(THRESHOLDS.H6_ingredient, 0.7);
  const dead = mkRun({ d2: 5e-5, f2: 5e-4, rand: 1.4e-3 });
  assert.equal(by(verdicts(dead), 'C6').pass, false, 'random features resisting more must fail the claim');
  assert.match(analyse(dead).ingredient, /not folding/);
  const alive = mkRun({ d2: 5e-5, f2: 5e-4, rand: 6e-5, cube: 6e-5, att: 6e-5 });
  assert.equal(by(verdicts(alive), 'C6').pass, true);
  // attenuation alone is named when it carries it
  const attOnly = analyse(mkRun({ d2: 5e-5, f2: 5e-4, att: 4.5e-4, cube: 6e-5, rand: 6e-5 }));
  assert.match(attOnly.ingredient, /attenuation alone/);
  const cubeOnly = analyse(mkRun({ d2: 5e-5, f2: 5e-4, cube: 4.5e-4, att: 6e-5, rand: 6e-5 }));
  assert.match(cubeOnly.ingredient, /topology alone/);
});

test('C7 — a flat family that falls monotonically retracts round 2', () => {
  const falls = mkRun({ f2over: { 'flat-67': 1.5e-2, 'flat-134': 9e-3, 'flat-268': 8e-3, 'flat-536': 7e-3 } });
  assert.equal(analyse(falls).foldFallsWithCapacity, true);
  assert.equal(by(verdicts(falls), 'C7').pass, false);
  const holds = mkRun({ f2over: { 'flat-67': 1.5e-2, 'flat-134': 9e-3, 'flat-268': 8e-3, 'flat-536': 9e-3 } });
  assert.equal(analyse(holds).foldFallsWithCapacity, false);
  assert.equal(by(verdicts(holds), 'C7').pass, true);
});

test('C8 — the roughness level is 1.25x', () => {
  assert.equal(THRESHOLDS.roughness_level, 1.25);
  assert.equal(by(verdicts(mkRun({ rf2: 1.0, rd2: 0.8 })), 'C8').pass, true, '1.25x exactly must pass');
  assert.equal(by(verdicts(mkRun({ rf2: 1.1, rd2: 0.8 })), 'C8').pass, false, '1.375x must fail');
});

test('C9 — a divergence is reported, never dropped', () => {
  const r = mkRun();
  r.teachers.FOLD2.rows[0] = { id: 'flat-67', cap: 1, diverged: true, train: null, held: null, off: null };
  const A = analyse(r);
  assert.ok(A.diverged.includes('FOLD2/flat-67'));
  assert.match(by(verdicts(r), 'C9').result, /diverged and are shown/);
  assert.match(by(verdicts(mkRun()), 'C9').result, /no attacker diverged/);
});

test('C10 — the continuity arm reports whatever it finds', () => {
  const A = analyse(mkRun());
  assert.equal(A.continuity.round2Fold, 0.01663, "round 2's own number must not be edited");
  assert.ok(A.continuity.gain > 1, 'a better attacker must show as a gain, not be hidden');
  assert.equal(by(verdicts(mkRun()), 'C10').pass, true);
});

test('receipts carry a source-able figure and never invent one', () => {
  const rc = receipts(mkRun());
  assert.ok(rc.length >= 3);
  for (const r of rc) { assert.equal(typeof r.was, 'string'); assert.equal(typeof r.now, 'string'); assert.ok(r.label.length > 10); }
});

test('the committed run is ruled on by exactly these claims, and the reds are kept', () => {
  const f = path.join(root, 'data', 'run.json');
  if (!fs.existsSync(f)) return;                       // before the first run, nothing to rule on
  const run = JSON.parse(fs.readFileSync(f, 'utf8'));
  const vs = verdicts(run);
  assert.equal(vs.length, CLAIMS.length);
  assert.ok(vs.every((v) => v.pass === true || v.pass === false), 'the committed run must rule on every claim');
  const A = analyse(run);
  assert.ok(A.ok);
  assert.ok(A.R2 > 0 && Number.isFinite(A.R2));
  // the page must not be able to show a pass for a claim the kernel fails
  for (const v of vs) assert.ok(typeof v.result === 'string' && v.result.length > 0);
});

// --- every figure analyse() derives, pinned, and every string a claim prints
const R = mkRun({ d2: 5e-5, f2: 5e-4, f1: 1.5e-5, d1: 1e-5, f3: 2e-3, d3: 3e-5, f4: 5e-3, d4: 1.3e-4,
  rf2: 0.94, rd2: 0.78, cube: 7e-4, att: 4e-5, rand: 1.4e-3 });

test('analyse names the best attacker on each side, not just the number', () => {
  const A = analyse(R);
  assert.equal(A.bestFold2.id, 'flat-67', 'every attacker is level in this fixture, so the first is the one named');
  assert.equal(A.bestDeep2.id, 'flat-67');
  const sharper = analyse(mkRun({ d2: 5e-5, f2: 5e-4, f2over: { 'fold-d3': 1e-4 } }));
  assert.equal(sharper.bestFold2.id, 'fold-d3', 'when one attacker is better it is the one named');
  assert.ok(Math.abs(A.R2 - 10) < 1e-9, `R2 ${A.R2}`);
  assert.equal(A.ok, true);
});

test('analyse carries the roughness ratio and divides it out', () => {
  const A = analyse(R);
  assert.ok(Math.abs(A.roughRatio - 0.94 / 0.78) < 1e-12, String(A.roughRatio));
  assert.ok(Math.abs(A.normalisedResistance - A.R2 / A.roughRatio) < 1e-12);
  assert.ok(A.normalisedResistance < A.R2, 'a rougher model must normalise downward');
});

test('the depth curve is the ratio at each depth, which is what controls for size', () => {
  const A = analyse(R);
  assert.equal(A.depth.length, 4);
  assert.deepEqual(A.depth.map((d) => d.n), [1, 2, 3, 4]);
  assert.ok(Math.abs(A.depth[0].R - 1.5) < 1e-9, String(A.depth[0].R));
  assert.ok(Math.abs(A.depth[2].R - 2e-3 / 3e-5) < 1e-9);
  assert.equal(A.depthComplete, true);
  assert.equal(A.steps.length, 3);
  assert.ok(Math.abs(A.span - A.depth[3].R / A.depth[0].R) < 1e-9);
  // a missing depth must make the curve incomplete, not quietly shorter
  const gone = JSON.parse(JSON.stringify(R)); delete gone.teachers.FOLD3;
  const B = analyse(gone);
  assert.equal(B.depthComplete, false);
  assert.equal(B.depth[2].R, null);
  assert.equal(by(verdicts(gone), 'C4').pass, null);
});

test('the null suite carries each teacher\'s own roughness and its normalised figure', () => {
  const A = analyse(R);
  for (const id of ['FOLD2', 'CUBE-NOATT', 'ATT-NOCUBE', 'RANDFEAT', 'FLAT']) {
    assert.ok(id in A.nulls, id);
    assert.equal(typeof A.nulls[id].r, 'number');
    assert.equal(typeof A.nulls[id].rough, 'number');
    assert.ok(Math.abs(A.nulls[id].rn - A.nulls[id].r / A.nulls[id].roughRatio) < 1e-9, id);
  }
  assert.ok(Math.abs(A.nulls.RANDFEAT.r - 1.4e-3 / 5e-5) < 1e-9);
  assert.equal(A.strongest.id, 'RANDFEAT', 'the strongest class is named, whatever it is');
  assert.ok(A.attenuationAdds < 0, 'here the attenuation subtracts, and that must be visible');
  assert.ok(Math.abs(A.attenuationAdds - (A.nulls.FOLD2.r - A.nulls['CUBE-NOATT'].r)) < 1e-9);
});

test('the flat family is read in capacity order, on both the fold and the control', () => {
  const A = analyse(R);
  assert.deepEqual(A.flatFold.map((x) => x.a), ['flat-67', 'flat-134', 'flat-268', 'flat-536']);
  assert.deepEqual(A.flatDeep.map((x) => x.a), ['flat-67', 'flat-134', 'flat-268', 'flat-536']);
  assert.ok(A.flatFold.every((x) => typeof x.v === 'number'));
});

test('continuity keeps round 2\'s own numbers and computes the gain from them', () => {
  const A = analyse(R);
  assert.equal(A.continuity.round2Fold, 0.01663);
  assert.equal(A.continuity.round2Deep, 0.00014);
  assert.ok(Math.abs(A.continuity.gain - 0.01663 / A.continuity.fold) < 1e-9);
  assert.ok(Math.abs(A.continuity.ratio - A.continuity.fold / A.continuity.deep) < 1e-9);
  assert.equal(A.continuity.foldBy, 'flat-67');
});

test('each claim prints the figure it ruled on, not a bare verdict', () => {
  const vs = verdicts(R);
  assert.match(by(vs, 'C1').result, /best on DEEP-PLAIN .* by /);
  assert.match(by(vs, 'C2').result, /x — fold .* by .*, plain .* by /);
  assert.match(by(vs, 'C3').result, /no attacker of 12 reached parity/);
  assert.match(by(vs, 'C4').result, /R = .*x.*span .*x.*monotone (true|false)/);
  assert.match(by(vs, 'C5').result, /steps .*x.*against the band \[1.31, 5.24\]/);
  assert.match(by(vs, 'C6').result, /fold .*x · cube-no-attenuation .*x · attenuation-no-cube .*x · random features .*x → /);
  assert.match(by(vs, 'C7').result, /FOLD2 flat family .* → .* → .* → /);
  assert.match(by(vs, 'C8').result, /roughness .*x · resistance per unit roughness .*x/);
  assert.match(by(vs, 'C10').result, /round 2 best 1.663e-2 → round 3 best .* by .* \(.*x better\)/);
  for (const v of vs) {
    assert.ok(v.bar.length > 20, `${v.id} must state its bar in words`);
    assert.ok(v.name.length > 5);
    assert.ok(!/undefined|NaN|\[object/.test(v.result), `${v.id} printed a hole: ${v.result}`);
  }
});

test('a verdict is strictly true, false or null — never anything else', () => {
  for (const r of [R, mkRun(), {}, null, { teachers: { FOLD2: { rows: [] }, DEEP2: { rows: [] } } }]) {
    for (const v of verdicts(r)) assert.ok(v.pass === true || v.pass === false || v.pass === null, String(v.pass));
  }
});

test('C3 names the attacker that reached parity, and H1 uses that attacker\'s own off-distribution error', () => {
  const r = mkRun({ d2: 1e-4, f2: 5e-4, f2over: { 'fold-d3': 2e-4 } });
  const A = analyse(r);
  assert.equal(A.h1.attacker, 'fold-d3');
  assert.ok(Math.abs(A.h1.foldOff - 2e-4 * 4) < 1e-12, 'H1 reads the off-distribution error of the attacker that reached parity');
  assert.equal(typeof A.h1.survives, 'boolean');
  assert.match(by(verdicts(r), 'C3').result, /parity reached by fold-d3/);
});

test('the receipts the page shows are the measured figures, in order', () => {
  const rc = receipts(R);
  const A = analyse(R);
  assert.equal(rc[0].was, A.bestDeep2.train.toExponential(3));
  assert.equal(rc[0].now, A.bestFold2.train.toExponential(3));
  assert.equal(rc[1].now, A.R2.toFixed(2) + 'x');
  assert.equal(rc[2].was, A.depth[0].R.toFixed(2) + 'x');
  assert.equal(rc[2].now, A.depth[3].R.toFixed(2) + 'x');
  assert.equal(rc[3].now, A.roughRatio.toFixed(2) + 'x');
  for (const r of rc) assert.ok(!/undefined|NaN/.test(r.was + r.now + r.label));
});

test('every threshold is the one the pre-registration sealed', () => {
  assert.deepEqual(THRESHOLDS, {
    arsenal_competence: 0.001,
    H3_survives: 4.0, H3_dies: 1.5,
    H3a_class: 2.0,
    parity: 3.0,
    H1_offdist: 2.0,
    H5_span: 2.0, H5_kills: 1.5, H5_monotone_slack: 0.8,
    H5q_band: [1.31, 5.24],
    H6_ingredient: 0.7, H6_interaction: 2.0,
    roughness_level: 1.25,
  });
});

test('the monotone slack is exactly 0.8 of the step before', () => {
  const justInside = mkRun({ d1: 1e-4, f1: 1e-3, d2: 1e-4, f2: 8e-4, d3: 1e-4, f3: 2e-3, d4: 1e-4, f4: 4e-3 });
  assert.equal(analyse(justInside).monotone, true, 'a dip to exactly 0.8x still counts as monotone');
  const justOutside = mkRun({ d1: 1e-4, f1: 1e-3, d2: 1e-4, f2: 7.9e-4, d3: 1e-4, f3: 2e-3, d4: 1e-4, f4: 4e-3 });
  assert.equal(analyse(justOutside).monotone, false, 'a dip past 0.8x does not');
});

test('H3a is reported either way, and only fires when the fold class alone gets in', () => {
  const classOnly = analyse(mkRun({ d2: 1e-4, f2: 5e-4, f2over: { 'fold-d3': 1.5e-4 } }));
  assert.equal(classOnly.classDependent, true);
  const everyone = analyse(mkRun({ d2: 1e-4, f2: 1.5e-4 }));
  assert.equal(everyone.classDependent, false, 'if every class gets in, it is not class dependence');
  const nobody = analyse(mkRun({ d2: 1e-4, f2: 5e-4 }));
  assert.equal(nobody.classDependent, false, 'if no class gets in, it is not class dependence either');
});

// --- the guards: a missing teacher must give null, never a wrong number ----
const without = (...ids) => { const r = mkRun({ d2: 5e-5, f2: 5e-4 }); for (const id of ids) delete r.teachers[id]; return r; };

test('a missing teacher gives null, and never a figure computed from nothing', () => {
  const noCube = analyse(without('CUBE-NOATT'));
  assert.equal(noCube.nulls['CUBE-NOATT'].r, null);
  assert.equal(noCube.nulls['CUBE-NOATT'].rough, null);
  assert.equal(noCube.nulls['CUBE-NOATT'].roughRatio, null);
  assert.equal(noCube.nulls['CUBE-NOATT'].rn, null);
  assert.equal(noCube.attenuationAdds, null, 'with no cube control there is nothing to compare the attenuation against');
  assert.equal(noCube.ingredient, 'not measured');
  const noRand = analyse(without('RANDFEAT'));
  assert.equal(noRand.ingredient, 'not measured', 'without the random-feature control the suite names nothing');
  assert.equal(by(verdicts(without('RANDFEAT')), 'C6').pass, false, 'a missing control is not a pass');
});

test('a teacher with no roughness gives no roughness ratio', () => {
  const r = mkRun({ d2: 5e-5, f2: 5e-4 });
  delete r.teachers.DEEP2.roughness;
  assert.equal(analyse(r).roughRatio, null);
  assert.equal(analyse(r).normalisedResistance, null);
  assert.equal(by(verdicts(r), 'C8').pass, false, 'no roughness measured is not a pass');
  const r2 = mkRun({ d2: 5e-5, f2: 5e-4 });
  delete r2.teachers.FOLD2.roughness;
  assert.equal(analyse(r2).nulls.FOLD2.roughRatio, null);
});

test('continuity needs both of its teachers before it reports a ratio', () => {
  const r = without('DEEP2-R2');
  const A = analyse(r);
  assert.equal(A.continuity.ratio, null, 'one side alone cannot make a ratio');
  assert.ok(A.continuity.gain !== null, 'the gain against round 2 needs only the fold side, and is still reported');
  assert.equal(analyse(without('FOLD2-R2')).continuity.gain, null);
  assert.equal(by(verdicts(without('FOLD2-R2')), 'C10').pass, null);
});

test('H1 only survives when the ratio is there AND clears the bar', () => {
  const low = mkRun({ d2: 1e-4, f2: 5e-4, f2over: { 'fold-d3': 2e-4 } });
  // the fixture's off is 4x train, so FOLD off 8e-4 against DEEP off 4e-4 = 2.0x, exactly on the bar
  const A = analyse(low);
  assert.equal(A.parityReached, true);
  assert.equal(A.h1.survives, A.h1.ratio >= 2.0, `ratio ${A.h1.ratio}`);
  // and with no off-distribution figure at all it must be false, never true by default
  const noOff = JSON.parse(JSON.stringify(low));
  for (const row of noOff.teachers.FOLD2.rows) row.off = null;
  const B = analyse(noOff);
  assert.equal(B.h1.ratio, null);
  assert.equal(B.h1.survives, false, 'a missing number is not a pass');
});

test('the ingredient reading names what the numbers actually say', () => {
  const together = mkRun({ d2: 5e-5, f2: 5e-4, rand: 6e-5, cube: 6e-5, att: 6e-5 });
  assert.equal(analyse(together).ingredient, 'the two together — neither the cube nor the attenuation alone does it');
  const attOnly = mkRun({ d2: 5e-5, f2: 5e-4, att: 4.5e-4, cube: 6e-5, rand: 6e-5 });
  assert.equal(analyse(attOnly).ingredient, 'attenuation alone — the cube topology is not needed');
  const cubeOnly = mkRun({ d2: 5e-5, f2: 5e-4, cube: 4.5e-4, att: 6e-5, rand: 6e-5 });
  assert.equal(analyse(cubeOnly).ingredient, 'topology alone — the attenuation is not needed');
  const either = mkRun({ d2: 5e-5, f2: 5e-4, cube: 4.5e-4, att: 4.5e-4, rand: 6e-5 });
  assert.equal(analyse(either).ingredient, 'either alone is nearly as good — both sufficient, neither necessary');
  const dead = mkRun({ d2: 5e-5, f2: 5e-4, rand: 1.4e-3 });
  assert.match(analyse(dead).ingredient, /^not folding/);
  // mixed: the suite separates nothing
  const mixed = mkRun({ d2: 5e-5, f2: 5e-4, cube: 3e-4, att: 2.5e-4, rand: 6e-5 });
  assert.equal(analyse(mixed).ingredient, 'mixed');
});

// --- the bars are printed as well as applied, and a mutant that moves either dies
test('each bar is printed with the number the kernel actually compares against', () => {
  const vs = verdicts(mkRun({ d2: 5e-5, f2: 5e-4 }));
  assert.equal(by(vs, 'C1').bar, 'some attacker clones the plain control to train MSE <= 0.001, or the whole round is VOID');
  assert.equal(by(vs, 'C2').bar, 'BEST(FOLD) / BEST(DEEP-PLAIN) >= 4x (dies at <= 1.5x)');
  assert.equal(by(vs, 'C3').bar, 'parity within 3x is reached and H1 is answered, or no attacker reaches it and that is the measured fact');
  assert.equal(by(vs, 'C4').bar, 'R(n) monotone across depths 1-4 and R(4) >= 2x R(1) — the shape was written down before the run');
  assert.equal(by(vs, 'C5').bar, 'each consecutive R(n+1)/R(n) inside [1.31, 5.24]');
  assert.equal(by(vs, 'C8').bar, 'roughness ratio FOLD / DEEP-PLAIN <= 1.25x, so resistance is not just a rougher function');
});

// --- every comparison is inclusive exactly where the pre-registration says --
test('the H5q band is inclusive at both ends, to the exact float', () => {
  // the controls sit at 1 so R(n) is the fold value itself with no rounding,
  // and the chain is chosen so every consecutive ratio lands on the edge exactly
  const d = 1;
  const lo = [1e-6, 1.31e-6, 1.7161e-6, 2.248091e-6];
  const atLo = mkRun({ d1: d, f1: lo[0], d2: d, f2: lo[1], d3: d, f3: lo[2], d4: d, f4: lo[3] });
  assert.deepEqual(analyse(atLo).steps, [1.31, 1.31, 1.31]);
  assert.equal(analyse(atLo).inBand, true, 'a step of exactly 1.31 is inside');
  assert.equal(by(verdicts(atLo), 'C5').pass, true);
  const hi = [1e-6, 5.24e-6, 2.74576e-5, 1.43877824e-4];
  const atHi = mkRun({ d1: d, f1: hi[0], d2: d, f2: hi[1], d3: d, f3: hi[2], d4: d, f4: hi[3] });
  assert.deepEqual(analyse(atHi).steps, [5.24, 5.24, 5.24]);
  assert.equal(analyse(atHi).inBand, true, 'a step of exactly 5.24 is inside');
  const under = mkRun({ d1: d, f1: lo[0], d2: d, f2: lo[1] * 0.99, d3: d, f3: lo[2], d4: d, f4: lo[3] });
  assert.equal(analyse(under).inBand, false, 'a step under the low edge is outside');
  const over = mkRun({ d1: d, f1: hi[0], d2: d, f2: hi[1] * 1.01, d3: d, f3: hi[2] * 1.01, d4: d, f4: hi[3] });
  assert.equal(analyse(over).inBand, false, 'a step over the high edge is outside');
});

test('the depth span bar is inclusive at exactly 2.0x', () => {
  const d = 1e-4;
  // R(1)=2, R(2)=2.62, R(3)=3.2, R(4)=4 -> span exactly 2.0x, monotone
  const on = mkRun({ d1: d, f1: 2 * d, d2: d, f2: 2.62 * d, d3: d, f3: 3.2 * d, d4: d, f4: 4 * d });
  assert.ok(Math.abs(analyse(on).span - 2) < 1e-12, String(analyse(on).span));
  assert.equal(by(verdicts(on), 'C4').pass, true, 'a span of exactly 2.0x passes');
  const under = mkRun({ d1: d, f1: 2 * d, d2: d, f2: 2.62 * d, d3: d, f3: 3.2 * d, d4: d, f4: 3.999 * d });
  assert.equal(by(verdicts(under), 'C4').pass, false);
});

test('the null-suite comparisons are inclusive exactly where they are written', () => {
  const d2 = 5e-5, f2 = 5e-4, k = 0.7, rF = f2 / d2;
  // rR exactly equal to rF must still read as the claim dying
  assert.match(analyse(mkRun({ d2, f2, rand: f2 })).ingredient, /^not folding/, 'equal is not better, and still kills it');
  assert.equal(by(verdicts(mkRun({ d2, f2, rand: f2 })), 'C6').pass, false, 'equal resistance is not a pass');
  assert.equal(by(verdicts(mkRun({ d2, f2, rand: f2 * 0.999 })), 'C6').pass, true, 'a hair under is a pass');
  // rA exactly at 0.7 of rF reads as attenuation alone
  const onBar = d2 * (k * rF);                                   // the exact float the kernel compares against
  assert.ok(onBar / d2 >= k * rF, 'the fixture must land on or above the bar, not a hair under');
  assert.match(analyse(mkRun({ d2, f2, att: onBar, cube: 6e-5, rand: 6e-5 })).ingredient, /^attenuation alone/);
  assert.match(analyse(mkRun({ d2, f2, cube: onBar, att: 6e-5, rand: 6e-5 })).ingredient, /^topology alone/);
  assert.match(analyse(mkRun({ d2, f2, att: d2 * (k * rF) * 0.999, cube: 6e-5, rand: 6e-5 })).ingredient, /^mixed/, 'a hair under the bar names nothing');
  // rF exactly 2.0x the larger of the two single ingredients reads as the two together
  assert.match(analyse(mkRun({ d2, f2, cube: f2 / 2, att: f2 / 4, rand: 6e-5 })).ingredient, /^the two together/);
});

test('H3a and parity use inclusive bars, to the exact float', () => {
  const d2 = 1e-4;
  const on = mkRun({ d2, f2: 5e-4, f2over: { 'fold-d3': d2 * 2.0 } });
  assert.equal(analyse(on).classDependent, true, 'exactly 2.0x counts as getting in');
  const off = mkRun({ d2, f2: 5e-4, f2over: { 'fold-d3': d2 * 2.0 * 1.0000001 } });
  assert.equal(analyse(off).classDependent, false);
  const par = mkRun({ d2, f2: 5e-4, f2over: { 'deep-64': d2 * 3.0 } });
  assert.equal(analyse(par).parityReached, true, 'exactly 3.0x is parity');
  assert.equal(analyse(mkRun({ d2, f2: 5e-4, f2over: { 'deep-64': d2 * 3.0 * 1.0000001 } })).parityReached, false);
});

test('when two attackers tie at parity, the first is the one named', () => {
  const r = mkRun({ d2: 1e-4, f2: 5e-4, f2over: { 'deep-64': 2e-4, 'fold-d3': 2e-4 } });
  const A = analyse(r);
  assert.equal(A.parityRows.length, 2);
  assert.equal(A.h1.attacker, 'deep-64', 'the first of two equal attackers is named, not the last');
});

test('a flat family that merely stops improving is not "falls monotonically"', () => {
  const flat = mkRun({ f2over: { 'flat-67': 1.5e-2, 'flat-134': 9e-3, 'flat-268': 9e-3, 'flat-536': 7e-3 } });
  assert.equal(analyse(flat).foldFallsWithCapacity, false, 'two equal rungs break a strict fall');
  assert.equal(by(verdicts(flat), 'C7').pass, true);
});

test('a train value that is not a finite number is treated as missing, never as zero', () => {
  for (const bad of ['0.001', NaN, Infinity, null, undefined, {}]) {
    const r = mkRun({ d2: 5e-5, f2: 5e-4 });
    for (const row of r.teachers.FOLD2.rows) row.train = bad;
    const A = analyse(r);
    assert.equal(A.ok, false, `a FOLD2 of ${String(bad)} values must leave the analysis unmade, not make one from them`);
    assert.ok(verdicts(r).every((v) => v.pass === null));
  }
});

test('a teacher with roughness but no attacker rows does not crash and reports nothing', () => {
  const r = mkRun({ d2: 5e-5, f2: 5e-4 });
  r.teachers.RANDFEAT = { params: 402, layers: 1, roughness: 1.3, rows: [] };
  assert.doesNotThrow(() => analyse(r));
  const A = analyse(r);
  assert.equal(A.nulls.RANDFEAT.best, null);
  assert.equal(A.nulls.RANDFEAT.rn, null);
  assert.equal(A.ingredient, 'not measured');
});

test('H1 does not survive on a ratio that misses the bar', () => {
  const r = mkRun({ d2: 1e-4, f2: 5e-4, f2over: { 'fold-d3': 2e-4 } });
  // give the parity attacker a small off-distribution error: ratio below 2.0
  const pr = r.teachers.FOLD2.rows.find((x) => x.id === 'fold-d3');
  const deepBestOff = Math.min(...r.teachers.DEEP2.rows.map((x) => x.off));
  pr.off = deepBestOff * 1.5;
  const A = analyse(r);
  assert.ok(Math.abs(A.h1.ratio - 1.5) < 1e-9, String(A.h1.ratio));
  assert.equal(A.h1.survives, false, '1.5x does not clear a bar of 2.0x');
  pr.off = deepBestOff * 2.0;
  assert.equal(analyse(r).h1.survives, true, 'exactly 2.0x does clear it');
});

test('the "either alone" branch has inclusive bars on both sides', () => {
  const d2 = 5e-5, f2 = 5e-4, k = 0.7, rF = f2 / d2, onBar = d2 * (k * rF);
  assert.match(analyse(mkRun({ d2, f2, cube: onBar, att: onBar, rand: 6e-5 })).ingredient,
    /^either alone/, 'both exactly on the bar is "either alone"');
  assert.match(analyse(mkRun({ d2, f2, cube: onBar, att: 4.5e-4, rand: 6e-5 })).ingredient, /^either alone/);
  assert.match(analyse(mkRun({ d2, f2, cube: 4.5e-4, att: onBar, rand: 6e-5 })).ingredient, /^either alone/);
  // one exactly on the bar and the other under reads as the single ingredient, not "either"
  assert.match(analyse(mkRun({ d2, f2, att: onBar, cube: onBar * 0.99, rand: 6e-5 })).ingredient, /^attenuation alone/);
  assert.match(analyse(mkRun({ d2, f2, cube: onBar, att: onBar * 0.99, rand: 6e-5 })).ingredient, /^topology alone/);
});

test('H3a asks whether another class also got in, on the same inclusive bar', () => {
  const d2 = 1e-4, bar = d2 * 2.0;
  // the fold class gets in AND a flat student gets in at exactly the bar -> not class dependence
  const both = mkRun({ d2, f2: 5e-4, f2over: { 'fold-d3': 1.5e-4, 'flat-67': bar } });
  assert.equal(analyse(both).classDependent, false, 'if another class also gets in, it is not the class that matters');
  const onlyFold = mkRun({ d2, f2: 5e-4, f2over: { 'fold-d3': 1.5e-4, 'flat-67': bar * 1.0000001 } });
  assert.equal(analyse(onlyFold).classDependent, true);
});

test('attenuationAdds needs all three of its numbers', () => {
  const base = { d2: 5e-5, f2: 5e-4 };
  const noAtt = mkRun(base); delete noAtt.teachers['ATT-NOCUBE'];
  assert.equal(analyse(noAtt).attenuationAdds, null, 'without the attenuation-only control there is nothing to subtract');
  const noCube = mkRun(base); delete noCube.teachers['CUBE-NOATT'];
  assert.equal(analyse(noCube).attenuationAdds, null);
  assert.ok(analyse(mkRun(base)).attenuationAdds !== null, 'with all three it is a number');
});
