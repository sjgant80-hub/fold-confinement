# PRE-REGISTRATION — ROUND 3: the competent attacker

Sealed 2026-12-26, **before the round-3 harness was written**. Continues
`PREREGISTERED.md` (sha256 `b07db74a…`) and its round-2 addendum (`379f61fc…`).
Gary W. Floyd's rule (Lumiea Systems Research Division — ThunderStruck Service LLC,
working note §6/§12): never choose a metric because it makes a desired result appear.
Declared here, fitted never.

## WHAT ROUND 3 EXISTS TO FIX

Round 2 returned **H2 SURVIVES** and left **H1 VOID**. The void's named cause:

> the attacker's architecture class was held FIXED at the flat student for every
> teacher, so in-distribution parity against a folded teacher was unreachable by
> construction, and no off-distribution comparison built on top of it is legitimate.

Round 3 changes the **substrate: topology** — the attacker's architecture class and the
teacher's fold depth both become variables, where both were fixed. Nothing else about
the claim is restated as settled.

## WHAT WOULD MAKE ROUND 3 WORTHLESS

An attacker that was never going to win. Round 2's attacker was plain SGD, one
architecture class, 2,000 queries. If round 3 beats that strawman again it proves
nothing. **A competent attacker that walks through the fold is the most valuable
result this round can produce, and it is reported first and loudest if it happens.**

---

# THE ARSENAL — declared in full, before the first attack

Query budget **20,000** clean (x, teacher(x)) pairs for every attacker, no exceptions.
Optimiser **Adam** (β₁ 0.9, β₂ 0.999, ε 1e-8), learning rate 3e-3 with cosine decay to
3e-4, **40 epochs**, sample-at-a-time updates, deterministic from `SEED 0x5EEDC0DE`.

| id | attacker | what it is |
|----|----------|------------|
| `flat-67` | flat student, 67 hidden | round 2's class, now with Adam |
| `flat-134` | flat student, 134 hidden | 2× capacity |
| `flat-268` | flat student, 268 hidden | 4× capacity |
| `flat-536` | flat student, 536 hidden | 8× capacity |
| `deep-64` | MLP `[4,64,64,1]` | depth the round-2 attacker never had |
| `deep-96` | MLP `[4,96,96,1]`, ~9,900 params | wide **and** deep |
| `fold-d2` | **student is itself a fold**, depth 2 | the architecture-class fix: the attacker guesses the teacher's own class |
| `fold-d3` | **student is itself a fold**, depth 3 | a fold student with more capacity than the teacher |
| `ens-5` | ensemble of 5 (`flat-134`, `flat-268`, `deep-64`, `fold-d2`, `fold-d3`), prediction = mean | voting |
| `active-qbc` | **active querying**: 5,000 uniform queries train a committee of 3; the remaining 15,000 of the budget are chosen from a 200,000-candidate pool by maximum committee disagreement, in 3 batches; final student `flat-268` | the attacker picks what to ask |

`active-qbc` never exceeds 20,000 teacher queries. Committee disagreement is computed
from the attacker's own students and costs it nothing — that is standard
query-by-committee and it is fair.

## ARSENAL COMPETENCE GATE — round 3 is VOID if this fails

At depth 2, **some attacker in the arsenal must reach train MSE ≤ 0.001 on DEEP-PLAIN.**
If none does, the arsenal is a strawman, nothing it says about FOLD means anything, and
round 3 is VOID with no verdict. Declared here so it cannot be waived later.

## DIVERGENCE IS NOT A MEASUREMENT

A non-finite result is a divergence. It is re-run once at learning rate ×0.25 and, if
still non-finite, reported in the table as `DIVERGED` with that label visible. It is
never silently dropped and never counted as a win for either side.

---

# THE TEACHERS — twelve, all fixed random structures, never trained

Every teacher is output-normalised over the query region (mean 0, sd 1 on TRAIN only;
OFF never informs the normaliser), so what is measured is structure and not output scale.

**The depth arm** — FOLD at fold-depth 1, 2, 3, 4, each paired with a DEEP-PLAIN of the
**same number of sequential nonlinear layers and parameter count matched within 10%**:

| teacher | what it is |
|---|---|
| `FOLD1`…`FOLD4` | recursive cube, 8 vertices + silent centre, a vertex at depth d>0 is itself a cube, signal × κ=0.618 per fold |
| `DEEP1`…`DEEP4` | MLP, same nonlinear-layer count, params matched. No cube, no attenuation |

**The null suite** — at depth 2 only, to separate which ingredient does the work:

| teacher | topology | attenuation | what it isolates |
|---|---|---|---|
| `FOLD2` | cube | κ per fold | both |
| `CUBE-NOATT` | cube | **none** (κ=1) | topology alone |
| `ATT-NOCUBE` | plain MLP, matched depth | κ per layer | attenuation alone |
| `RANDFEAT` | random features, fixed projection + random readout | none | "is it just a random function?" |
| `FLAT` | one wide layer | none | the floor |

---

# THE HYPOTHESES — thresholds fixed here, not moved after seeing a number

Write `BEST(T)` = the **lowest train MSE any attacker in the arsenal achieves** on
teacher `T` at the 20,000-query budget.

### H3 — PRIMARY (fresh, this round's headline; no earlier round's number is promoted)
`R₂ = BEST(FOLD2) / BEST(DEEP2)`
- **H3 SURVIVES: R₂ ≥ 4.0** — a competent arsenal still cannot fit the folded teacher.
- **H3 DIES: R₂ ≤ 1.5** — a competent attacker walks through. **Reported first, loudly,
  with the attacker that did it named.** The confinement claim is then dead.
- **PARTIAL: 1.5 < R₂ < 4.0** — reported as partial, claimed as nothing more.

### H3a — ARCHITECTURE-CLASS DEPENDENCE (the honest sub-question)
If `fold-d2` or `fold-d3` reaches train MSE within **2.0×** of `BEST(DEEP2)` while no
flat or deep student does, then **confinement is a property of architecture mismatch,
not of folding as such**, and the claim shrinks to exactly that: *a thief who guesses
your architecture class gets in; a thief who does not, does not.* Declared now so the
shrink cannot be dressed up later.

### H4 — CLOSING THE VOID
Train parity = some attacker reaching train MSE on FOLD2 within **3.0×** of `BEST(DEEP2)`
(the round-1 gate, unmoved).
- **Parity reached** → H1 is asked at last: off-distribution MSE ratio FOLD2 / DEEP2 at
  that parity point, against the **2.0× threshold, unmoved since round 1**. H1 SURVIVES
  at ≥ 2.0×, H1 DIES below it.
- **No attacker reaches parity** → the void is **closed as unreachable-by-a-competent-
  arsenal**, and that becomes the headline stated as the measured fact it is, with the
  full arsenal table printed so a reader sees every attacker that was tried.

### H5 — THE DEPTH CURVE (shape and tolerance declared before the run)
The confound is that a deeper fold has more parameters, so the depth quantity is the
**ratio at each depth**, which controls for size: `R(n) = BEST(FOLDn) / BEST(DEEPn)`.
- **H5 SURVIVES:** `R(n)` rises with depth — monotone non-decreasing from n=1 to n=4
  (one step may fall by up to 20% and still count as monotone, for noise), **and**
  `R(4) ≥ 2.0 × R(1)`.
- **H5 DIES (flat curve):** `R(4) < 1.5 × R(1)`, or no rising trend. **The depth story
  is then dead and only the single-depth result survives.**
- **PARTIAL:** rising but `1.5 × R(1) ≤ R(4) < 2.0 × R(1)`.

### H5q — THE QUANTITATIVE FORM (declared so it can fail, and expected to be the first thing that does)
The fold law gives each fold a factor φ on stored structure and κ on transmitted signal.
If resistance tracks that directly, consecutive ratios should sit near **φ² = 2.618**:
`R(n+1) / R(n) ∈ [1.31, 5.24]` (a tolerance band of factor 2 either side) for every step.
- **H5q REJECTED** the moment one step falls outside that band, **even if H5's shape
  survives.** The shape and the number are separate claims and fail separately.

### H6 — THE NULL SUITE (which ingredient carries the effect)
Write `r_X = BEST(X) / BEST(DEEP2)`.
- `r_RANDFEAT ≥ r_FOLD2` → the effect is not about folding at all. **The claim dies.**
- `r_ATT-NOCUBE ≥ 0.7 × r_FOLD2` → **attenuation alone explains it.** The claim shrinks
  to "κ attenuation confines" and is stated that way. A smaller true claim.
- `r_CUBE-NOATT ≥ 0.7 × r_FOLD2` → **topology alone explains it.**
- `r_FOLD2 ≥ 2.0 × max(r_CUBE-NOATT, r_ATT-NOCUBE)` → **the two together carry it**, and
  neither ingredient alone does.
- Anything else → **mixed**, reported as mixed with the four numbers side by side.

### H7 — THE CAPACITY SIGNATURE, RE-TESTED AGAINST ADAM (a kill condition volunteered)
Round 2's headline was that FOLD resistance **rose** with attacker capacity past 268
hidden units. That was measured with plain SGD.
- **H7 SURVIVES** if, with Adam and scaled rates, the flat family's train MSE on FOLD2 is
  **not** monotonically decreasing across 67 → 134 → 268 → 536, while on DEEP2 it is
  non-increasing.
- **H7 DIES** if Adam makes FOLD2's error fall monotonically with capacity like DEEP2's.
  **Then round 2's rising-resistance headline was an SGD artefact and is retracted in
  those words.** Declared here, before the run, because a result that only survives a
  weak optimiser is not a result.

---

# THE CONFINEMENT SCORE — the product's formula, fixed before it is computed

So the shipped score cannot be tuned to flatter anything, its formula is sealed here.
For a user's model `M`, with a parameter-and-depth-matched plain control `P` built by the
kernel, the arsenal run against both:

```
resistance      Rr = BEST(M) / BEST(P)                      (how much worse the thief does)
roughness_norm  Rn = Rr / (roughness(M) / roughness(P))     (not merely bumpier)
capacity_slope  Cs = sign of the trend of BEST-per-capacity on M across the capacity ladder
                     (+1 rises or flat, -1 falls)
parity          Pp = 1 if some attacker reaches within 3x of BEST(P), else 0
```

```
score = clamp(0, 100,  40 * log10(clamp(1, 1e6, Rn)) / 3
                     + 25 * (Cs > 0 ? 1 : 0)
                     + 25 * (1 - Pp)
                     + 10 * (Rr >= 4 ? 1 : Rr >= 1.5 ? 0.5 : 0) )
```

Reported with all four components visible, never as a bare number. A score is a
measurement of one attack at one budget, and the receipt says which.

---

# SEALED SPLIT, SEED AND REPRODUCIBILITY

`SEED 0x5EEDC0DE`. TRAIN 20,000 / HELD-OUT 4,000 in the query region [-1,1]⁴ /
OFF-DISTRIBUTION 4,000 outside it ([1,2]⁴ and [-2,-1]⁴). Assignment is sealed before
anything is trained and never reshuffled — the discipline reused from
`kar-builder/kernel/distill.mjs`. Every cell of the grid is independent and deterministic
from the seed and its own cell id, so the whole run reproduces from the seed alone, in
any order, on any machine, and a stranger's CI re-runs it.

# SHRINK DISCLOSURE

If any attacker, any depth or any null teacher named above does not run, the report says
**exactly which and exactly why**, in the headline section, not a footnote. Dropping an
attacker to keep a number clean is the one thing this round cannot do.

# WHAT A POSITIVE WOULD AND WOULD NOT MEAN

Would mean: against this arsenal, at this budget, on this structure class, a
fold-structured teacher is measurably harder to clone than a depth-matched,
parameter-matched, equally smooth plain teacher. A structural property.
Would not mean: proven for transformers, proven at scale, or proven against every attack
that exists. Those are later rounds and are named as open, not implied as done.
