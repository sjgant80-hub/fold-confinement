// THE CONFINEMENT SCORE — the formula transcribed verbatim from
// PREREGISTERED-ROUND3.md (sha256 f374c1e75d54ca75e5308a43f3a2f00a6f11c2d6d5d0f56b36ac7b84914f6d21),
// which was sealed before this file existed. It is not tuned, ever.
//
//   resistance      Rr = BEST(M) / BEST(P)
//   roughness_norm  Rn = Rr / (roughness(M) / roughness(P))
//   capacity_slope  Cs = +1 if the best-per-capacity trend on M rises or is flat, -1 if it falls
//   parity          Pp = 1 if some attacker reaches within 3x of BEST(P), else 0
//
//   score = clamp(0, 100, 40*log10(clamp(1,1e6,Rn))/3 + 25*(Cs>0) + 25*(1-Pp)
//                       + 10*(Rr>=4 ? 1 : Rr>=1.5 ? 0.5 : 0))
const clamp = (lo, hi, x) => Math.min(hi, Math.max(lo, x));

/** Best train MSE at each capacity rung, from arsenal rows. */
export function capacityCurve(rows) {
  const by = new Map();
  for (const r of rows) {
    if (r.train === null) continue;
    const c = r.cap;
    if (!by.has(c) || r.train < by.get(c).train) by.set(c, r);
  }
  return [...by.entries()].sort((a, b) => a[0] - b[0]).map(([cap, r]) => ({ cap, train: r.train, by: r.id }));
}

/** +1 when resistance rises or holds with attacker capacity, -1 when it falls. */
export function capacitySlope(curve) {
  if (curve.length < 2) return 0;
  const first = curve[0].train, last = curve[curve.length - 1].train;
  const minAt = curve.reduce((a, b) => (b.train < a.train ? b : a));
  const fallsThroughout = curve.every((p, i) => i === 0 || p.train <= curve[i - 1].train * 1.0001);
  if (fallsThroughout && last < first) return -1;
  // rises or flattens somewhere: the thief stops getting better as it scales
  return (minAt.cap < curve[curve.length - 1].cap || last >= first) ? 1 : -1;
}

export function confinementScore({ bestModel, bestControl, roughModel, roughControl, rows, parityFactor = 3.0 }) {
  const Rr = bestModel / bestControl;
  const roughRatio = (roughModel / roughControl) || 1;
  const Rn = Rr / roughRatio;
  const curve = capacityCurve(rows);
  const Cs = capacitySlope(curve);
  const Pp = rows.some((r) => r.train !== null && r.train <= bestControl * parityFactor) ? 1 : 0;
  const score = clamp(0, 100,
    40 * Math.log10(clamp(1, 1e6, Rn)) / 3
    + 25 * (Cs > 0 ? 1 : 0)
    + 25 * (1 - Pp)
    + 10 * (Rr >= 4 ? 1 : Rr >= 1.5 ? 0.5 : 0));
  return {
    score: Math.round(score * 10) / 10,
    components: {
      resistance: Rr, roughness_ratio: roughRatio, roughness_normalised_resistance: Rn,
      capacity_slope: Cs, capacity_curve: curve, parity_reached: !!Pp,
      best_model: bestModel, best_control: bestControl,
    },
    reading: Cs > 0 && !Pp && Rr >= 4
      ? 'CONFINED on this attack: no attacker in the arsenal reached parity, and the thief stops improving as it scales.'
      : !Pp && Rr >= 4
        ? 'RESISTANT on this attack: no attacker reached parity, but the thief still improves with capacity.'
        : Pp
          ? 'EXTRACTABLE on this attack: an attacker in the arsenal reached parity with the plain control.'
          : 'PARTIAL: resistance below 4x and no parity. Reported as partial, claimed as nothing more.',
  };
}
