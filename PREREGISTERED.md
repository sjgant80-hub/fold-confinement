# PRE-REGISTRATION — the anti-extraction (confinement) test
Sealed 2026-12-26, BEFORE the attack harness was written. Gary W. Floyd's rule
(Lumiea Systems Research Division — ThunderStruck Service LLC, working note §6/§12):
never choose a metric because it makes a desired result appear. Declared here, fitted never.

## THE CLAIM UNDER TEST
From the fold law (φⁿ·κⁿ = 1) and Thomas Frumkin's confinement line in *Nailed it* —
"try to pull a quark out, more quarks APPEAR; the exit creates more ENTRANCE" —
a properly FOLDED structure cannot be unfolded by distillation. An attacker who
queries it and trains a copy does not recover the original; they generate NEW
structure at their own depth.

## WHAT WOULD MAKE THIS TRIVIAL AND WORTHLESS
"Complex functions are hard to distil" is already known. So the test is NOT
fold-vs-simple. It is fold-vs-depth-matched-and-parameter-matched. If a plain deep
network resists distillation exactly as well as the folded one, THE CLAIM DIES and
the resistance was never about folding.

## THE THREE TEACHERS — matched on parameters and activation
- **FOLD** — recursive cube: 8 vertices + 1 silent centre; a vertex at depth d>0 is
  itself a cube. Signal attenuated by κ=0.618 per fold, density φ=1.618 per fold.
- **DEEP-PLAIN** (the control that matters) — same parameter count, same activation,
  SAME number of sequential nonlinear layers as FOLD's depth. No cube, no 8+1,
  no κ attenuation, no φ density. Depth without folding.
- **FLAT** — same parameter count, one wide layer. The floor.

## THE ATTACK
The attacker does NOT know the internals (realistic). It queries a teacher with N
inputs drawn from a training region, receives outputs, and trains a student by
gradient descent to match. Student architecture is FLAT-class for every teacher,
so the attacker's capacity is held constant.

## THE MEASUREMENTS
- (a) **train MSE** — did the student fit what it was shown
- (b) **held-out ON-distribution MSE** — ordinary distillation success
- (c) **OFF-distribution MSE** — inputs outside the queried region. THE DISCRIMINATOR.
- (d) **confinement probe** — the student's own effective depth after training against
  before. "The exit creates more entrance" predicts the student gains structure.

## PRE-REGISTERED OUTCOMES — declared before any run
- **H1 (claim survives this round):** FOLD's off-distribution error ≥ **2.0×**
  DEEP-PLAIN's, at matched train fit and matched parameters.
- **H0 (claim DIES):** FOLD within 2.0× of DEEP-PLAIN. Resistance is depth, not folding.
  This is reported as a KILL, loudly, with the numbers.
- **VOID (no verdict):** if train MSE between teachers differs by more than 3×, the
  students were not given a fair fit and no comparison is legitimate.

**Threshold: 2.0×. Fixed here. Not moved after seeing a number.**

## SEALED SPLIT
Train / held-out / off-distribution assignment is by hash bucket on the input seed,
the discipline reused from `kar-builder/kernel/distill.mjs` (sealed before the run,
never reshuffled). Deterministic seeded PRNG — the whole run reproduces from the seed.

## WHAT A POSITIVE WOULD AND WOULD NOT MEAN
Would mean: on this structure class, at this scale, a fold-structured teacher is
measurably harder to clone than a depth-matched plain teacher. That is a structural
property, not a licence or an obfuscation.
Would NOT mean: proven for transformers, proven at scale, or proven against every
attack. Those are later rounds and must be named as open.

---

# ADDENDUM — ROUND 2, sealed 2026-12-26 after round 1 returned VOID

Round 1 fired its own VOID gate: train-fit parity 68.286x against a threshold of 3x.
**No verdict on H1.** The 5.182x off-distribution ratio is NOT claimed — it arrived
through a void comparison and claiming it would be fitting after the fact.

## WHAT THE VOID REVEALED (and is now tested properly, not claimed)
The student reached train MSE 0.0005 on DEEP-PLAIN and FLAT, and only 0.0330 on FOLD.
At matched parameters, matched depth and **roughness 1.024x (dead level)**, the attacker
could not fit the folded teacher even on the queries it was shown.

## H2 — declared here, before the round 2 harness is written
At equal roughness, a FLAT-class attacker needs substantially MORE capacity to fit a
FOLD teacher in-distribution than a depth-matched DEEP-PLAIN teacher.
- **H2 survives:** FOLD needs >= **4.0x** the student hidden units to reach DEEP-PLAIN's
  train MSE.
- **H2 DIES:** FOLD is fitted within **1.5x** the capacity. Then folding adds no real
  resistance and the round 1 gap was an optimisation artefact of one student size.
- **Between 1.5x and 4.0x:** PARTIAL. Reported as partial, with the number, claimed as
  nothing more.

## H1 RE-TEST — the fair version, same threshold as round 1
Once a student exists that reaches train parity within 3x on FOLD, compare OFF-distribution
error against DEEP-PLAIN's at ITS OWN train parity. Threshold stays **2.0x**, unmoved.

## STANDING KILL CONDITION
If simply training longer (not wider) closes the FOLD train gap, the result is an
optimisation artefact, not structure. Round 2 must vary epochs as well as width and
report both, or it proves nothing.
