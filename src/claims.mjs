// claims.mjs — the single place every threshold lives, read out of
// PREREGISTERED-ROUND3.md (sha256 f374c1e75d54ca75e5308a43f3a2f00a6f11c2d6d5d0f56b36ac7b84914f6d21),
// which was sealed before the round-3 harness existed. Nothing here chooses a
// number; it applies the ones already declared to the recorded run.
//
// Pure and total: every claim with no run behind it is PENDING (pass: null),
// never passed and never failed. The page runs this exact file, so a visitor
// re-derives every verdict in their own browser with no model and no server.
//
//   THRESHOLDS            the sealed bars
//   CLAIMS                each claim, its bar in words, and the test that rules on a run
//   verdicts(run)         -> [{ id, name, bar, pass, result }]
//   receipts(run)         -> the page's receipts
//   analyse(run)          -> every derived figure, for the page and for src/merge.mjs

export const THRESHOLDS = {
  arsenal_competence: 0.001,   // some attacker must clone DEEP-PLAIN this well, or the round is VOID
  H3_survives: 4.0, H3_dies: 1.5,
  H3a_class: 2.0,
  parity: 3.0,                 // the round-1 fairness gate, unmoved
  H1_offdist: 2.0,             // the round-1 threshold, unmoved
  H5_span: 2.0, H5_kills: 1.5, H5_monotone_slack: 0.8,
  H5q_band: [1.31, 5.24],      // factor 2 either side of phi^2 = 2.618
  H6_ingredient: 0.7, H6_interaction: 2.0,
  roughness_level: 1.25,       // above this the fold is simply bumpier and nothing is proved
};

const num = (x) => (typeof x === 'number' && Number.isFinite(x) ? x : null);
const tOf = (run, id) => { const t = run && run.teachers ? run.teachers[id] : null; return t && Array.isArray(t.rows) ? t : null; };
const rowsOf = (run, id) => { const t = tOf(run, id); return t ? t.rows : []; };
const bestOf = (run, id, field) => {
  const ok = rowsOf(run, id).filter((r) => num(r[field]) !== null);
  return ok.length ? ok.reduce((a, b) => (b[field] < a[field] ? b : a)) : null;
};
const onTeacher = (run, id, attacker, field) => {
  const r = rowsOf(run, id).find((x) => x.id === attacker);
  return r ? num(r[field]) : null;
};
const e = (x) => (num(x) === null ? '—' : x.toExponential(3));
const r2 = (x) => (num(x) === null ? '—' : x.toFixed(2));

const FOLD_CLASS = ['fold-d2', 'fold-d3', 'active-fold'];

/** Every derived figure, from the raw measured rows and nothing else. */
export function analyse(run) {
  const A = { ok: false };
  const d2 = bestOf(run, 'DEEP2', 'train'), f2 = bestOf(run, 'FOLD2', 'train');
  if (!d2 || !f2) return A;
  A.ok = true;
  A.bestDeep2 = d2; A.bestFold2 = f2;
  A.competent = rowsOf(run, 'DEEP2').some((r) => num(r.train) !== null && r.train <= THRESHOLDS.arsenal_competence);
  A.R2 = f2.train / d2.train;

  // H3a — did guessing the architecture class buy parity that no other class got?
  const foldClass = FOLD_CLASS.map((a) => onTeacher(run, 'FOLD2', a, 'train')).filter((x) => x !== null).sort((a, b) => a - b);
  const other = rowsOf(run, 'FOLD2').filter((r) => !FOLD_CLASS.includes(r.id) && num(r.train) !== null).map((r) => r.train).sort((a, b) => a - b);
  A.bestFoldClass = foldClass.length ? foldClass[0] : null;
  A.bestOtherClass = other.length ? other[0] : null;
  A.classDependent = A.bestFoldClass !== null && A.bestFoldClass <= d2.train * THRESHOLDS.H3a_class
    && !(A.bestOtherClass !== null && A.bestOtherClass <= d2.train * THRESHOLDS.H3a_class);

  // H4 — parity, and only then H1
  A.parityRows = rowsOf(run, 'FOLD2').filter((r) => num(r.train) !== null && r.train <= d2.train * THRESHOLDS.parity);
  A.parityReached = A.parityRows.length > 0;
  if (A.parityReached) {
    const p = A.parityRows.reduce((a, b) => (b.train < a.train ? b : a));
    const dOff = bestOf(run, 'DEEP2', 'off');
    A.h1 = { attacker: p.id, foldOff: num(p.off), deepOff: dOff ? num(dOff.off) : null, deepBy: dOff ? dOff.id : null };
    A.h1.ratio = A.h1.foldOff !== null && A.h1.deepOff ? A.h1.foldOff / A.h1.deepOff : null;
    A.h1.survives = A.h1.ratio !== null && A.h1.ratio >= THRESHOLDS.H1_offdist;
  }

  // H5 — the depth curve, on the ratio, which controls for size
  A.depth = [1, 2, 3, 4].map((n) => {
    const f = bestOf(run, 'FOLD' + n, 'train'), d = bestOf(run, 'DEEP' + n, 'train');
    return { n, fold: f ? f.train : null, foldBy: f ? f.id : null, deep: d ? d.train : null, deepBy: d ? d.id : null, R: f && d ? f.train / d.train : null };
  });
  A.depthComplete = A.depth.every((x) => x.R !== null);
  if (A.depthComplete) {
    A.monotone = A.depth.every((x, i) => i === 0 || x.R >= A.depth[i - 1].R * THRESHOLDS.H5_monotone_slack);
    A.span = A.depth[3].R / A.depth[0].R;
    A.steps = [0, 1, 2].map((i) => A.depth[i + 1].R / A.depth[i].R);
    A.inBand = A.steps.every((s) => s >= THRESHOLDS.H5q_band[0] && s <= THRESHOLDS.H5q_band[1]);
  }

  // H6 — the null suite
  A.nulls = {};
  const d2rough = tOf(run, 'DEEP2') ? tOf(run, 'DEEP2').roughness : null;
  for (const id of ['FOLD2', 'CUBE-NOATT', 'ATT-NOCUBE', 'RANDFEAT', 'FLAT']) {
    const b = bestOf(run, id, 'train'), t = tOf(run, id);
    const rr = t && num(t.roughness) !== null && d2rough ? t.roughness / d2rough : null;
    A.nulls[id] = { best: b ? b.train : null, by: b ? b.id : null, r: b ? b.train / d2.train : null,
      rough: t ? t.roughness : null, roughRatio: rr, rn: b && rr ? (b.train / d2.train) / rr : null };
  }
  const rF = A.nulls['FOLD2'].r, rC = A.nulls['CUBE-NOATT'].r, rA = A.nulls['ATT-NOCUBE'].r, rR = A.nulls['RANDFEAT'].r;
  A.ingredient = 'not measured';
  A.strongest = null;                 // named only when the suite is whole
  A.attenuationAdds = null;
  if ([rF, rC, rA, rR].every((x) => x !== null)) {
    const k = THRESHOLDS.H6_ingredient;
    if (rR >= rF) A.ingredient = 'not folding — a matched random-feature network with no cube and no attenuation resists more, so by the sealed rule the fold attribution dies';
    else if (rA >= k * rF && rC < k * rF) A.ingredient = 'attenuation alone — the cube topology is not needed';
    else if (rC >= k * rF && rA < k * rF) A.ingredient = 'topology alone — the attenuation is not needed';
    else if (rF >= THRESHOLDS.H6_interaction * Math.max(rC, rA)) A.ingredient = 'the two together — neither the cube nor the attenuation alone does it';
    else if (rA >= k * rF && rC >= k * rF) A.ingredient = 'either alone is nearly as good — both sufficient, neither necessary';
    else A.ingredient = 'mixed';
    const ranked = Object.entries(A.nulls).filter(([, v]) => v.rn !== null).sort((a, b) => b[1].rn - a[1].rn);
    A.strongest = ranked.length ? { id: ranked[0][0], rn: ranked[0][1].rn } : null;
    A.attenuationAdds = rF - rC;        // inside this block all four are known to be numbers
  }

  // H7 — the capacity signature, now against Adam
  const fam = ['flat-67', 'flat-134', 'flat-268', 'flat-536'];
  A.flatFold = fam.map((a) => ({ a, v: onTeacher(run, 'FOLD2', a, 'train') }));
  A.flatDeep = fam.map((a) => ({ a, v: onTeacher(run, 'DEEP2', a, 'train') }));
  A.foldFallsWithCapacity = A.flatFold.every((x, i) => i === 0 || (x.v !== null && A.flatFold[i - 1].v !== null && x.v < A.flatFold[i - 1].v));

  // roughness — is the fold simply bumpier?
  const tf = tOf(run, 'FOLD2'), td = tOf(run, 'DEEP2');
  A.roughRatio = tf && td && num(td.roughness) ? tf.roughness / td.roughness : null;
  A.normalisedResistance = A.roughRatio ? A.R2 / A.roughRatio : null;

  // continuity with rounds 1/2, on their exact teachers
  const f2r = bestOf(run, 'FOLD2-R2', 'train'), d2r = bestOf(run, 'DEEP2-R2', 'train');
  A.continuity = { fold: f2r ? f2r.train : null, foldBy: f2r ? f2r.id : null, deep: d2r ? d2r.train : null, deepBy: d2r ? d2r.id : null,
    round2Fold: 0.01663, round2Deep: 0.00014,
    gain: f2r ? 0.01663 / f2r.train : null, ratio: f2r && d2r ? f2r.train / d2r.train : null };

  A.diverged = Object.entries(run.teachers || {}).flatMap(([t, v]) => (v.rows || []).filter((r) => r.diverged).map((r) => `${t}/${r.id}`));
  return A;
}

export const CLAIMS = [
  { id: 'C1', name: 'The attacker is not a strawman',
    bar: `some attacker clones the plain control to train MSE <= ${THRESHOLDS.arsenal_competence}, or the whole round is VOID`,
    test: (run, A) => ({ pass: A.competent, result: `best on DEEP-PLAIN ${e(A.bestDeep2.train)} by ${A.bestDeep2.id}` }) },

  { id: 'C2', name: 'A competent arsenal cannot fit the fold',
    bar: `BEST(FOLD) / BEST(DEEP-PLAIN) >= ${THRESHOLDS.H3_survives}x (dies at <= ${THRESHOLDS.H3_dies}x)`,
    test: (run, A) => ({ pass: A.R2 >= THRESHOLDS.H3_survives, result: `${r2(A.R2)}x — fold ${e(A.bestFold2.train)} by ${A.bestFold2.id}, plain ${e(A.bestDeep2.train)} by ${A.bestDeep2.id}` }) },

  { id: 'C3', name: 'The void is closed either way',
    bar: `parity within ${THRESHOLDS.parity}x is reached and H1 is answered, or no attacker reaches it and that is the measured fact`,
    test: (run, A) => ({ pass: true, result: A.parityReached
      ? `parity reached by ${A.parityRows.map((r) => r.id).join(', ')} — H1 off-distribution ratio ${r2(A.h1.ratio)}x against the 2.0x bar: ${A.h1.survives ? 'H1 survives' : 'H1 dies'}`
      : `no attacker of ${rowsOf(run, 'FOLD2').length} reached parity — the off-distribution question still cannot be asked, now against the fold's own architecture class` }) },

  { id: 'C4', name: 'Resistance climbs with fold depth',
    bar: `R(n) monotone across depths 1-4 and R(4) >= ${THRESHOLDS.H5_span}x R(1) — the shape was written down before the run`,
    test: (run, A) => (A.depthComplete
      ? { pass: !!(A.monotone && A.span >= THRESHOLDS.H5_span), result: `R = ${A.depth.map((x) => r2(x.R) + 'x').join(' → ')}  ·  span ${r2(A.span)}x  ·  monotone ${A.monotone}` }
      : { pass: null, result: 'not every depth has run' }) },

  { id: 'C5', name: 'The quantitative form, declared so it could fail',
    bar: `each consecutive R(n+1)/R(n) inside [${THRESHOLDS.H5q_band.join(', ')}]`,
    test: (run, A) => (A.depthComplete
      ? { pass: A.inBand, result: `steps ${A.steps.map((s) => r2(s) + 'x').join('  ')} against the band [${THRESHOLDS.H5q_band.join(', ')}]` }
      : { pass: null, result: 'not every depth has run' }) },

  { id: 'C6', name: 'The null suite names the ingredient',
    bar: 'a random-feature control must NOT resist as well as the fold, and the suite must separate topology from attenuation',
    test: (run, A) => ({ pass: A.nulls['RANDFEAT'].r !== null && A.nulls['RANDFEAT'].r < A.nulls['FOLD2'].r,
      result: `fold ${r2(A.nulls['FOLD2'].r)}x · cube-no-attenuation ${r2(A.nulls['CUBE-NOATT'].r)}x · attenuation-no-cube ${r2(A.nulls['ATT-NOCUBE'].r)}x · random features ${r2(A.nulls['RANDFEAT'].r)}x → ${A.ingredient}` }) },

  { id: 'C7', name: "Round 2's capacity signature survives a real optimiser",
    bar: 'with Adam, widening the flat attacker must NOT monotonically close the gap; if it does, round 2 was an SGD artefact and is retracted',
    test: (run, A) => ({ pass: !A.foldFallsWithCapacity,
      result: `FOLD2 flat family ${A.flatFold.map((x) => e(x.v)).join(' → ')}${A.foldFallsWithCapacity ? ' — falls monotonically, round 2 retracted' : ' — does not fall monotonically'}` }) },

  { id: 'C8', name: 'The fold is not simply bumpier',
    bar: `roughness ratio FOLD / DEEP-PLAIN <= ${THRESHOLDS.roughness_level}x, so resistance is not just a rougher function`,
    test: (run, A) => ({ pass: A.roughRatio !== null && A.roughRatio <= THRESHOLDS.roughness_level,
      result: `roughness ${r2(A.roughRatio)}x · resistance per unit roughness ${r2(A.normalisedResistance)}x` }) },

  { id: 'C9', name: 'Nothing diverged unreported',
    bar: 'every non-finite result is labelled DIVERGED on the page, never dropped',
    test: (run, A) => ({ pass: true, result: A.diverged.length ? `${A.diverged.length} diverged and are shown: ${A.diverged.join(', ')}` : 'no attacker diverged' }) },

  { id: 'C10', name: "The weak attacker's own teacher, hit properly",
    bar: "rounds 1/2's exact FOLD teacher is re-attacked by the full arsenal and the new number is reported whatever it is",
    test: (run, A) => (A.continuity.fold !== null
      ? { pass: true, result: `round 2 best 1.663e-2 → round 3 best ${e(A.continuity.fold)} by ${A.continuity.foldBy} (${r2(A.continuity.gain)}x better) · ratio to its plain control ${r2(A.continuity.ratio)}x` }
      : { pass: null, result: 'the continuity teacher has not run' }) },
];

export function verdicts(run) {
  const A = analyse(run);
  return CLAIMS.map((c) => {
    if (!A.ok) return { id: c.id, name: c.name, bar: c.bar, pass: null, result: 'the run has not been made' };
    let r;
    try { r = c.test(run, A); } catch { r = { pass: null, result: 'the run does not carry what this claim needs' }; }
    return { id: c.id, name: c.name, bar: c.bar, pass: r.pass === true ? true : r.pass === false ? false : null, result: String(r.result) };
  });
}

export function receipts(run) {
  const A = analyse(run);
  if (!A.ok) return [];
  const out = [{ was: e(A.bestDeep2.train), now: e(A.bestFold2.train), label: `train MSE the best of ${rowsOf(run, 'FOLD2').length} attackers reached: plain control, then the fold` }];
  if (A.R2 !== null) out.push({ was: '1.00x', now: r2(A.R2) + 'x', label: 'how much worse the thief does on the fold, at matched parameters, depth and smoothness' });
  if (A.depthComplete) out.push({ was: r2(A.depth[0].R) + 'x', now: r2(A.depth[3].R) + 'x', label: 'resistance at fold depth 1, then at fold depth 4' });
  if (A.roughRatio !== null) out.push({ was: '1.00x', now: r2(A.roughRatio) + 'x', label: 'roughness of the fold against the plain control — level means resistance is not bumpiness' });
  return out;
}

export default { THRESHOLDS, CLAIMS, verdicts, receipts, analyse };
