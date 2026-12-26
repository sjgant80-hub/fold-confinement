// kernel/score.mjs holds the confinement-score formula exactly as it was sealed
// in PREREGISTERED-ROUND3.md. This test pins every term, so a mutant that
// reweights a component, flips a comparison or clamps differently has to die.
import test from 'node:test';
import assert from 'node:assert/strict';
import { confinementScore, capacityCurve, capacitySlope } from '../kernel/score.mjs';

const rows = (m) => Object.entries(m).map(([id, [cap, train]]) => ({ id, cap, train, diverged: train === null }));

test('the capacity curve takes the best attacker at each rung', () => {
  const c = capacityCurve(rows({ a: [1, 5e-3], b: [1, 2e-3], c: [4, 9e-4], d: [4, 1e-3], e: [8, 4e-3] }));
  assert.deepEqual(c.map((x) => [x.cap, x.train, x.by]), [[1, 2e-3, 'b'], [4, 9e-4, 'c'], [8, 4e-3, 'e']]);
});

test('a diverged row is never read as a win', () => {
  const c = capacityCurve(rows({ a: [1, null], b: [1, 3e-3] }));
  assert.equal(c.length, 1);
  assert.equal(c[0].train, 3e-3);
});

test('the slope is -1 only when the thief keeps improving all the way', () => {
  assert.equal(capacitySlope(capacityCurve(rows({ a: [1, 1e-2], b: [2, 5e-3], c: [4, 2e-3], d: [8, 1e-3] }))), -1);
  assert.equal(capacitySlope(capacityCurve(rows({ a: [1, 1e-2], b: [2, 5e-3], c: [4, 2e-3], d: [8, 4e-3] }))), 1, 'getting worse at the top is a +1');
  assert.equal(capacitySlope(capacityCurve(rows({ a: [1, 1e-3], b: [8, 1e-3] }))), 1, 'flat is a +1');
  assert.equal(capacitySlope([]), 0);
});

const base = {
  bestModel: 5.202e-4, bestControl: 4.656e-5, roughModel: 0.9445, roughControl: 0.7870,
  rows: rows({ 'flat-67': [1, 1.54e-2], 'flat-268': [4, 8.02e-3], 'fold-d3': [4, 5.202e-4], 'active-fold': [8, 9.77e-4] }),
};

test('every component is reported, never only the number', () => {
  const s = confinementScore(base);
  for (const k of ['resistance', 'roughness_ratio', 'roughness_normalised_resistance', 'capacity_slope', 'capacity_curve', 'parity_reached', 'best_model', 'best_control']) {
    assert.ok(k in s.components, `${k} must be reported`);
  }
  assert.ok(typeof s.reading === 'string' && s.reading.length > 20);
});

test('the arithmetic is the sealed arithmetic', () => {
  const s = confinementScore(base);
  assert.ok(Math.abs(s.components.resistance - 5.202e-4 / 4.656e-5) < 1e-9);
  assert.ok(Math.abs(s.components.roughness_ratio - 0.9445 / 0.7870) < 1e-9);
  assert.ok(Math.abs(s.components.roughness_normalised_resistance - (5.202e-4 / 4.656e-5) / (0.9445 / 0.7870)) < 1e-9);
  // 40*log10(9.311)/3 + 25*(slope>0) + 25*(1-parity) + 10*(Rr>=4)
  const Rn = (5.202e-4 / 4.656e-5) / (0.9445 / 0.7870);
  const want = 40 * Math.log10(Rn) / 3 + 25 + 25 + 10;
  assert.ok(Math.abs(s.score - Math.round(want * 10) / 10) < 0.051, `${s.score} vs ${want}`);
});

test('parity is 3x the control and it costs 25 points', () => {
  const withParity = { ...base, rows: [...base.rows, { id: 'x', cap: 4, train: 4.656e-5 * 2.9, diverged: false }] };
  const a = confinementScore(base), b = confinementScore(withParity);
  assert.equal(a.components.parity_reached, false);
  assert.equal(b.components.parity_reached, true);
  assert.ok(Math.abs((a.score - b.score) - 25) < 0.11, `parity must cost exactly 25: ${a.score} vs ${b.score}`);
  const justOutside = { ...base, rows: [...base.rows, { id: 'x', cap: 4, train: 4.656e-5 * 3.1, diverged: false }] };
  assert.equal(confinementScore(justOutside).components.parity_reached, false, '3.1x is outside parity');
});

test('a model no harder than its control scores near the floor', () => {
  const s = confinementScore({ bestModel: 5e-5, bestControl: 5e-5, roughModel: 0.8, roughControl: 0.8,
    rows: rows({ a: [1, 1e-4], b: [2, 8e-5], c: [4, 6e-5], d: [8, 5e-5] }) });
  assert.ok(s.score <= 25, `an extractable model must not score high: ${s.score}`);
  assert.match(s.reading, /EXTRACTABLE/);
});

test('the score is clamped to 0..100 and never NaN', () => {
  for (const [m, c] of [[1e30, 1e-30], [1e-30, 1e30], [0, 1], [1, 0]]) {
    const s = confinementScore({ bestModel: m, bestControl: c, roughModel: 1, roughControl: 1, rows: rows({ a: [1, m] }) });
    assert.ok(Number.isFinite(s.score) && s.score >= 0 && s.score <= 100, `${m}/${c} gave ${s.score}`);
  }
});

test('roughness is divided out, so a merely bumpier model does not score higher', () => {
  const smooth = confinementScore({ ...base, roughModel: 0.787 });
  const bumpy = confinementScore({ ...base, roughModel: 3.0 });
  assert.ok(bumpy.score < smooth.score, 'a bumpier model at the same resistance must score lower, not higher');
});

// --- the exact boundaries, so a mutant that shifts one by a hair dies -------
const at = (Rr, extra = {}) => confinementScore({
  bestModel: Rr * 1e-4, bestControl: 1e-4, roughModel: 1, roughControl: 1,
  rows: rows({ a: [1, Rr * 1e-4] }), ...extra,
});

test('the 4x and 1.5x steps in the last term are inclusive, exactly', () => {
  assert.ok(Math.abs(at(4.0).score - at(4.0001).score) < 1e-6, '4.0 exactly must take the full 10');
  assert.ok(at(3.9999).score < at(4.0).score, 'just under 4.0 must take less than the full 10');
  assert.ok(Math.abs(at(1.5).score - at(1.5001).score) < 1e-6, '1.5 exactly must take the half step');
  assert.ok(at(1.4999).score < at(1.5).score, 'just under 1.5 must take none of it');
});

test('parity at exactly 3x the control counts as parity', () => {
  const r = (t) => confinementScore({ bestModel: 5e-4, bestControl: 1e-4, roughModel: 1, roughControl: 1,
    rows: [{ id: 'a', cap: 1, train: 5e-4, diverged: false }, { id: 'b', cap: 2, train: t, diverged: false }] });
  assert.equal(r(3e-4).components.parity_reached, true, '3.0x exactly is parity');
  assert.equal(r(3.0001e-4).components.parity_reached, false, 'just outside is not');
});

test('a slope of exactly zero is not treated as a rise', () => {
  const one = confinementScore({ bestModel: 5e-4, bestControl: 1e-4, roughModel: 1, roughControl: 1,
    rows: rows({ a: [1, 5e-4] }) });
  assert.equal(one.components.capacity_slope, 0, 'one rung cannot have a slope');
  assert.ok(one.score < confinementScore({ bestModel: 5e-4, bestControl: 1e-4, roughModel: 1, roughControl: 1,
    rows: rows({ a: [1, 9e-4], b: [8, 5e-4] }) }).score + 0.001);
  // a zero slope must not earn the 25 points that a rise earns
  const rise = confinementScore({ bestModel: 5e-4, bestControl: 1e-4, roughModel: 1, roughControl: 1,
    rows: rows({ a: [1, 5e-4], b: [8, 9e-4] }) });
  assert.equal(rise.components.capacity_slope, 1);
  assert.ok(Math.abs((rise.score - one.score) - 25) < 0.11, `a rise must be worth exactly 25 more: ${rise.score} vs ${one.score}`);
});

test('a flat curve counts as a rise, a falling one does not', () => {
  assert.equal(capacitySlope(capacityCurve(rows({ a: [1, 1e-3], b: [2, 1e-3], c: [4, 1e-3] }))), 1, 'dead flat is a rise');
  assert.equal(capacitySlope(capacityCurve(rows({ a: [1, 1e-3], b: [2, 9e-4], c: [4, 9e-4] }))), -1,
    'falling then plateauing still counts as the thief improving: it never got worse than where it started');
  assert.equal(capacitySlope(capacityCurve(rows({ a: [1, 1e-3], b: [2, 9e-4], c: [4, 8e-4] }))), -1);
  assert.equal(capacitySlope(capacityCurve(rows({ a: [1, 8e-4], b: [2, 9e-4], c: [4, 1e-3] }))), 1,
    'a curve that gets worse as the thief scales is the signature, and must read +1');
  assert.equal(capacitySlope(capacityCurve(rows({ a: [1, 1e-3], b: [2, 5e-4], c: [4, 1.1e-3] }))), 1,
    'a minimum in the middle means the thief stopped improving: +1');
});

test('a tie at one rung is resolved and the rung is reported once', () => {
  const c = capacityCurve(rows({ a: [4, 1e-3], b: [4, 1e-3] }));
  assert.equal(c.length, 1);
  assert.equal(c[0].by, 'a', 'the first of two equal attackers is the one reported');
});

test('each reading is produced by its own condition', () => {
  const confined = confinementScore({ bestModel: 5e-4, bestControl: 1e-4, roughModel: 1, roughControl: 1,
    rows: rows({ a: [1, 5e-4], b: [8, 9e-4] }) });
  assert.match(confined.reading, /^CONFINED/, confined.reading);
  const resistant = confinementScore({ bestModel: 5e-4, bestControl: 1e-4, roughModel: 1, roughControl: 1,
    rows: rows({ a: [1, 9e-4], b: [8, 5e-4] }) });
  assert.match(resistant.reading, /^RESISTANT/, resistant.reading);
  const extractable = confinementScore({ bestModel: 5e-4, bestControl: 1e-4, roughModel: 1, roughControl: 1,
    rows: rows({ a: [1, 5e-4], b: [2, 2.5e-4], c: [8, 9e-4] }) });
  assert.match(extractable.reading, /^EXTRACTABLE/, extractable.reading);
  // PARTIAL needs no parity AND resistance under 4x, which is the narrow band 3x-4x
  const partial = confinementScore({ bestModel: 3.5e-4, bestControl: 1e-4, roughModel: 1, roughControl: 1,
    rows: rows({ a: [1, 3.5e-4], b: [8, 9e-4] }) });
  assert.equal(partial.components.parity_reached, false);
  assert.match(partial.reading, /^PARTIAL/, partial.reading);
});

test('the reading boundaries are the same boundaries as the score', () => {
  // Rr exactly 4.0 with a falling curve must read RESISTANT, not PARTIAL
  const four = confinementScore({ bestModel: 4e-4, bestControl: 1e-4, roughModel: 1, roughControl: 1,
    rows: rows({ a: [1, 9e-4], b: [8, 4e-4] }) });
  assert.equal(four.components.capacity_slope, -1);
  assert.equal(four.components.parity_reached, false);
  assert.match(four.reading, /^RESISTANT/, four.reading);
  // a slope of exactly 0 must not read CONFINED, however resistant
  const zero = confinementScore({ bestModel: 4e-4, bestControl: 1e-4, roughModel: 1, roughControl: 1,
    rows: rows({ a: [1, 4e-4] }) });
  assert.equal(zero.components.capacity_slope, 0);
  assert.match(zero.reading, /^RESISTANT/, zero.reading);
});

test('parity is tested against the same product the formula uses', () => {
  const bar = 1e-4 * 3;                       // the exact float the kernel compares against
  const on = confinementScore({ bestModel: 5e-4, bestControl: 1e-4, roughModel: 1, roughControl: 1,
    rows: [{ id: 'a', cap: 1, train: 5e-4, diverged: false }, { id: 'b', cap: 2, train: bar, diverged: false }] });
  assert.equal(on.components.parity_reached, true, 'exactly on the bar is parity');
  const off = confinementScore({ bestModel: 5e-4, bestControl: 1e-4, roughModel: 1, roughControl: 1,
    rows: [{ id: 'a', cap: 1, train: 5e-4, diverged: false }, { id: 'b', cap: 2, train: bar * 1.0000001, diverged: false }] });
  assert.equal(off.components.parity_reached, false, 'a hair outside is not');
});

test('a minimum at the top rung with a rise in the middle still reads as improving', () => {
  // the curve goes up then down and ends at its own minimum: the thief did improve overall
  assert.equal(capacitySlope(capacityCurve(rows({ a: [1, 1e-3], b: [2, 2e-3], c: [4, 5e-4] }))), -1);
  // and the same shape ending above where it started reads as the signature
  assert.equal(capacitySlope(capacityCurve(rows({ a: [1, 5e-4], b: [2, 2e-3], c: [4, 1e-3] }))), 1);
});

test('the 4x bar in the CONFINED reading is the same inclusive bar as the score', () => {
  // Cs > 0, no parity, Rr exactly 4.0 -> CONFINED, not RESISTANT
  const four = confinementScore({ bestModel: 4e-4, bestControl: 1e-4, roughModel: 1, roughControl: 1,
    rows: rows({ a: [1, 4e-4], b: [8, 9e-4] }) });
  assert.equal(four.components.capacity_slope, 1);
  assert.equal(four.components.parity_reached, false);
  assert.ok(Math.abs(four.components.resistance - 4) < 1e-12);
  assert.match(four.reading, /^CONFINED/, four.reading);
});

test('a curve that ends exactly where it started counts as no improvement', () => {
  // minAt is the last rung and last === first: the thief ended where it began
  const c = capacityCurve(rows({ a: [1, 1e-3], b: [2, 2e-3], c: [4, 1e-3] }));
  assert.equal(c[c.length - 1].cap, 4);
  assert.equal(capacitySlope(c), 1, 'ending level with where it started is not improvement');
});
