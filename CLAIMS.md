# CLAIMS — registered before the run, ruled on by src/claims.mjs

Every bar below comes out of `PREREGISTERED-ROUND3.md` (sha256 `f374c1e75d54ca75e5308a43f3a2f00a6f11c2d6d5d0f56b36ac7b84914f6d21`),
sealed before the round-3 harness existed. None has been moved. A failed claim stays here and on the page, in red.

| | Claim | Bar | Verdict | Measured |
| --- | --- | --- | --- | --- |
| C1 | The attacker is not a strawman | some attacker clones the plain control to train MSE <= 0.001, or the whole round is VOID | **PASS** | best on DEEP-PLAIN 4.656e-5 by ens-5 |
| C2 | A competent arsenal cannot fit the fold | BEST(FOLD) / BEST(DEEP-PLAIN) >= 4x (dies at <= 1.5x) | **PASS** | 11.17x — fold 5.202e-4 by fold-d3, plain 4.656e-5 by ens-5 |
| C3 | The void is closed either way | parity within 3x is reached and H1 is answered, or no attacker reaches it and that is the measured fact | **PASS** | no attacker of 12 reached parity — the off-distribution question still cannot be asked, now against the fold's own architecture class |
| C4 | Resistance climbs with fold depth | R(n) monotone across depths 1-4 and R(4) >= 2x R(1) — the shape was written down before the run | **FAIL · kept** | R = 1.54x → 11.17x → 80.31x → 39.17x  ·  span 25.41x  ·  monotone false |
| C5 | The quantitative form, declared so it could fail | each consecutive R(n+1)/R(n) inside [1.31, 5.24] | **FAIL · kept** | steps 7.25x  7.19x  0.49x against the band [1.31, 5.24] |
| C6 | The null suite names the ingredient | a random-feature control must NOT resist as well as the fold, and the suite must separate topology from attenuation | **FAIL · kept** | fold 11.17x · cube-no-attenuation 15.68x · attenuation-no-cube 0.79x · random features 29.33x → not folding — a matched random-feature network with no cube and no attenuation resists more, so by the sealed rule the fold attribution dies |
| C7 | Round 2's capacity signature survives a real optimiser | with Adam, widening the flat attacker must NOT monotonically close the gap; if it does, round 2 was an SGD artefact and is retracted | **FAIL · kept** | FOLD2 flat family 1.542e-2 → 9.703e-3 → 8.016e-3 → 7.146e-3 — falls monotonically, round 2 retracted |
| C8 | The fold is not simply bumpier | roughness ratio FOLD / DEEP-PLAIN <= 1.25x, so resistance is not just a rougher function | **PASS** | roughness 1.20x · resistance per unit roughness 9.31x |
| C9 | Nothing diverged unreported | every non-finite result is labelled DIVERGED on the page, never dropped | **PASS** | no attacker diverged |
| C10 | The weak attacker's own teacher, hit properly | rounds 1/2's exact FOLD teacher is re-attacked by the full arsenal and the new number is reported whatever it is | **PASS** | round 2 best 1.663e-2 → round 3 best 2.134e-4 by fold-d3 (77.92x better) · ratio to its plain control 12.42x |

## The verdict in one line

A competent arsenal of twelve attackers could not clone the folded structure — and the null suite proved that folding is not why.
The attribution dies by the rule sealed before the run; what survives is that the architecture class, not the size or the depth, decides.

## The confinement score for the sealed teacher

| | |
| --- | --- |
| score | **72.9 / 100** |
| reading | CONFINED on this attack: no attacker in the arsenal reached parity, and the thief stops improving as it scales. |
| resistance | 11.17x |
| roughness ratio | 1.200x |
| roughness-normalised resistance | 9.31x |
| capacity slope | +1 — across the arsenal the best result sits at the 4x rung and the 8x rung is worse |
| parity reached | no |

The capacity component is the weaker of the two readings, because the rungs mix capacity with architecture class.
The sharper test is C7, within one architecture family, and it **fails** — which is why round 2 is retracted.
The score is printed as the sealed formula computes it; it is never tuned.

## Receipt

| | |
| --- | --- |
| record sha256 | `82d76db7eb9be210b10d7ba3fe640fdcd26c9c7646451fd9cb8a0c5fb28ed665` |
| receipt sha256 | `39ca45266293972307bceb2a49ea4c120e20c26cbe72f020563f98c186a20cdc` |
| contract | [seam/1](https://sjgant80-hub.github.io/assertion-store/seam/CONTRACT.md), checked against its own test vectors in `test/seam.test.mjs` |

Powered by the Konomi architecture, created by Thomas Frumkin.

DSI (Distributed Synthetic Intelligence) and GEP by Gary W. Floyd, Lumiea Systems Research Division — ThunderStruck Service LLC.
