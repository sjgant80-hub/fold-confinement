# ROUND 3 — the competent attacker

```
=== fold-confinement · ROUND 3 · the competent attacker ===
pre-registration sha256 f374c1e75d54ca75e5308a43f3a2f00a6f11c2d6d5d0f56b36ac7b84914f6d21 — sealed before the round-3 harness existed (git records the order)
seed 0x5eedc0de · 20,000 queries · Adam · 40 epochs · 12 attackers · 14 teachers

TRAIN MSE — what each attacker achieved on each teacher (lower = cloned better)
teacher     params  rough      flat-67    flat-134    flat-268    flat-536     deep-64     deep-96     fold-d2     fold-d3       ens-5  active-qbc active-deep active-fold
FOLD1          49  0.601     1.12e-4     1.11e-4     9.96e-5     2.04e-4     1.87e-5     1.31e-5     1.92e-5     1.24e-5     2.14e-5     9.43e-5     2.74e-5     1.58e-5
DEEP1          49  0.655     4.26e-5     5.24e-5     4.24e-5     2.75e-5     2.26e-5     1.61e-5     1.31e-5     8.03e-6     9.78e-6     1.06e-4     2.37e-5     2.91e-5
FOLD2         401  0.945     1.54e-2     9.70e-3     8.02e-3     7.15e-3     1.36e-3     1.74e-3     3.72e-3     5.20e-4     2.28e-3     1.13e-2     2.30e-3     9.77e-4
DEEP2         409  0.787     2.08e-4     2.17e-4     2.10e-4     1.62e-4     1.38e-4     9.76e-5     1.46e-4     6.78e-5     4.66e-5     2.13e-4     2.64e-4     1.06e-4
FOLD3        3217  1.189     2.55e-2     2.57e-2     2.15e-2     1.96e-2     4.75e-3     4.70e-3     8.82e-3     2.30e-3     6.96e-3     2.67e-2     8.38e-3     3.27e-3
DEEP3        3193  0.687     1.91e-4     1.07e-4     1.07e-4     1.14e-4     8.18e-5     9.57e-5     5.58e-5     2.86e-5     3.01e-5     1.67e-4     1.68e-4     9.15e-5
FOLD4       25745  1.207     4.47e-2     4.40e-2     3.64e-2     3.25e-2     8.71e-3     8.79e-3     2.60e-2     5.09e-3     1.23e-2     4.21e-2     1.41e-2     6.93e-3
DEEP4       25663  0.785     7.14e-4     5.32e-4     5.00e-4     4.61e-4     2.34e-4     2.46e-4     4.87e-4     1.30e-4     2.18e-4     5.88e-4     3.16e-4     2.31e-4
FOLD2-R2      401  0.645     1.64e-2     1.37e-2     1.29e-2     1.33e-2     1.27e-3     1.52e-3     1.22e-3     2.13e-4     2.34e-3     1.56e-2     2.57e-3     3.08e-4
DEEP2-R2      399  0.712     8.69e-5     8.93e-5     9.73e-5     9.41e-5     8.70e-5     5.37e-5     6.83e-5     1.72e-5     2.20e-5     1.11e-4     1.57e-4     4.64e-5
FLAT          403  0.688     1.08e-4     5.88e-5     6.85e-5     7.50e-5     5.82e-5     4.38e-5     6.34e-5     2.50e-5     1.98e-5     1.27e-4     1.36e-4     5.85e-5
CUBE-NOATT    401  0.922     3.26e-2     1.79e-2     1.87e-2     1.31e-2     1.97e-3     1.89e-3     3.75e-3     7.30e-4     3.39e-3     2.12e-2     3.35e-3     1.68e-3
ATT-NOCUBE    409  0.765     1.30e-4     1.50e-4     8.73e-5     1.66e-4     8.61e-5     6.66e-5     1.22e-4     4.10e-5     3.70e-5     1.26e-4     1.93e-4     6.47e-5
RANDFEAT      402  1.300     1.02e-2     5.00e-3     2.64e-3     3.16e-3     3.90e-3     3.59e-3     7.36e-3     1.37e-3     1.78e-3     5.44e-3     4.93e-3     2.57e-3

--- EVERY SEALED KILL CONDITION, AND WHAT HAPPENED TO IT ---
  C1  PASS  The attacker is not a strawman
        bar: some attacker clones the plain control to train MSE <= 0.001, or the whole round is VOID
        got: best on DEEP-PLAIN 4.656e-5 by ens-5
  C2  PASS  A competent arsenal cannot fit the fold
        bar: BEST(FOLD) / BEST(DEEP-PLAIN) >= 4x (dies at <= 1.5x)
        got: 11.17x — fold 5.202e-4 by fold-d3, plain 4.656e-5 by ens-5
  C3  PASS  The void is closed either way
        bar: parity within 3x is reached and H1 is answered, or no attacker reaches it and that is the measured fact
        got: no attacker of 12 reached parity — the off-distribution question still cannot be asked, now against the fold's own architecture class
  C4  FAIL  Resistance climbs with fold depth
        bar: R(n) monotone across depths 1-4 and R(4) >= 2x R(1) — the shape was written down before the run
        got: R = 1.54x → 11.17x → 80.31x → 39.17x  ·  span 25.41x  ·  monotone false
  C5  FAIL  The quantitative form, declared so it could fail
        bar: each consecutive R(n+1)/R(n) inside [1.31, 5.24]
        got: steps 7.25x  7.19x  0.49x against the band [1.31, 5.24]
  C6  FAIL  The null suite names the ingredient
        bar: a random-feature control must NOT resist as well as the fold, and the suite must separate topology from attenuation
        got: fold 11.17x · cube-no-attenuation 15.68x · attenuation-no-cube 0.79x · random features 29.33x → not folding — a matched random-feature network with no cube and no attenuation resists more, so by the sealed rule the fold attribution dies
  C7  FAIL  Round 2's capacity signature survives a real optimiser
        bar: with Adam, widening the flat attacker must NOT monotonically close the gap; if it does, round 2 was an SGD artefact and is retracted
        got: FOLD2 flat family 1.542e-2 → 9.703e-3 → 8.016e-3 → 7.146e-3 — falls monotonically, round 2 retracted
  C8  PASS  The fold is not simply bumpier
        bar: roughness ratio FOLD / DEEP-PLAIN <= 1.25x, so resistance is not just a rougher function
        got: roughness 1.20x · resistance per unit roughness 9.31x
  C9  PASS  Nothing diverged unreported
        bar: every non-finite result is labelled DIVERGED on the page, never dropped
        got: no attacker diverged
  C10  PASS  The weak attacker's own teacher, hit properly
        bar: rounds 1/2's exact FOLD teacher is re-attacked by the full arsenal and the new number is reported whatever it is
        got: round 2 best 1.663e-2 → round 3 best 2.134e-4 by fold-d3 (77.92x better) · ratio to its plain control 12.42x

--- THE DEPTH CURVE against the shape pre-registered before the run ---
  depth  BEST(FOLDn)   by             BEST(DEEPn)   by              R(n)
    1    1.237e-5  fold-d3        8.025e-6  fold-d3        1.54x
    2    5.202e-4  fold-d3        4.656e-5  ens-5          11.17x
    3    2.297e-3  fold-d3        2.860e-5  fold-d3        80.31x
    4    5.090e-3  fold-d3        1.299e-4  fold-d3        39.17x
  span R(4)/R(1) = 25.41x (bar 2x) · monotone false · steps 7.25x 7.19x 0.49x vs band [1.31, 5.24]

--- THE NULL SUITE ---
  FOLD2       BEST 5.202e-4 by fold-d3      r = 11.17x   recursive cube, fold-depth 2, x kappa per fold
  CUBE-NOATT  BEST 7.300e-4 by fold-d3      r = 15.68x   cube topology, NO attenuation (kappa = 1) — topology alone
  ATT-NOCUBE  BEST 3.700e-5 by ens-5        r = 0.79x   plain MLP 4-17-17-1 with kappa attenuation per layer, NO cube — attenuation alone (params 409)
  RANDFEAT    BEST 1.365e-3 by fold-d3      r = 29.33x   random Fourier features, fixed frequencies and phases, random readout
  FLAT        BEST 1.979e-5 by ens-5        r = 0.43x   one wide layer — the floor
  -> which ingredient carries it: not folding — a matched random-feature network with no cube and no attenuation resists more, so by the sealed rule the fold attribution dies

--- CONTINUITY: rounds 1/2's exact teachers, now under the competent arsenal ---
  FOLD  round-2 best 1.663e-2 (SGD, flat-268)  ->  round-3 best 2.134e-4 by fold-d3   (77.92x better)
  DEEP  round-2 best 1.400e-4 (SGD, flat-268)  ->  round-3 best 1.719e-5 by fold-d3
  ratio now 12.42x, was 118.8x against the weak attacker

--- THE CONFINEMENT SCORE for FOLD2 (formula sealed in the pre-registration, never tuned) ---
  72.9 / 100 — CONFINED on this attack: no attacker in the arsenal reached parity, and the thief stops improving as it scales.
  resistance 11.17x · roughness 1.20x · roughness-normalised 9.31x
  capacity slope +1 the thief stops improving as it scales · parity not reached
  capacity curve 1x=3.72e-3(fold-d2)  2x=9.70e-3(flat-134)  4x=5.20e-4(fold-d3)  8x=9.77e-4(active-fold)

```
