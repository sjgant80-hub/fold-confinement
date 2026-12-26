**Live: https://sjgant80-hub.github.io/fold-confinement/**

# Fold Confinement

Load your own model. Twelve attackers try to clone it on your machine, by asking it questions and nothing else.
You get a confinement score with every component shown, and a receipt anyone can re-run from the seed.

Nothing is uploaded. There is no account and no server. The kernel makes no network call.

| | |
| --- | --- |
| **11.17x** | worse the best of twelve attackers did on the folded structure than on a plain network of the same depth, parameters and activation ([the run](data/run.json)) |
| **0 of 12** | attackers that reached parity with the plain control — the closest came in at 11.2x ([the run](data/run.json)) |
| **29.33x** | resistance of a **random-feature** control with no cube and no attenuation — **more than the fold**, which is what killed our own prediction ([the run](data/run.json)) |
| **0.79x** | resistance of the attenuation on its own: none. Marginally *easier* to steal than the plain control ([the run](data/run.json)) |
| **4.656e-5** | what the same twelve attackers cloned the matched plain network to, at 20,000 queries |
| **6 of 10** | pre-registered bars passed. The four that failed are on the page, in red, and they are the useful ones |

## The result, stated plainly

A competent attacker did **not** walk through the folded structure. Twelve attackers — flat, wide, deep,
fold-shaped with a trainable attenuation, a five-member ensemble, and three that choose their own questions by
committee disagreement — got 20,000 query-answer pairs each and Adam with cosine decay. None came within 11x of
parity on the fold, while the same arsenal cloned a depth-and-parameter-matched plain network to `4.656e-5`.

**But the null suite says folding is not the reason, and by the rule sealed before the run, the fold attribution
dies.** A random-Fourier-feature network of matched parameter count — no cube, no attenuation — resisted
**29.33x** against the fold's 11.17x (17.76x against 9.31x once roughness is divided out). The per-layer 0.618
attenuation, the one ingredient the prediction actually named, contributed **nothing**: 0.79x, marginally easier
to steal than the plain control. The cube topology *without* attenuation resisted 15.68x, more than the cube
*with* it.

What survives is larger than what we set out to prove, and we did not predict it: **the architecture class
decides whether a model can be lifted by querying it — not its size and not its depth.** Three different fixed
random structures resist 9–18x (roughness-normalised) where a dense network of the same size is cloned cleanly.
That is what the product measures, on anyone's model.

**Round 2 is retracted.** Its headline was that resistance *rises* with attacker capacity. That was measured with
plain gradient descent at a fixed learning rate. With Adam, widening the flat attacker closes the gap
monotonically (`1.542e-2 → 9.703e-3 → 8.016e-3 → 7.146e-3`). The effect was an optimiser artefact and the claim
is withdrawn in those words.

## Use it on your own model

```
node src/probe-cli.mjs your-model.onnx --budget sealed --out receipt.json
node src/probe-cli.mjs your-model.json  --budget quick
node src/probe-cli.mjs your-log.csv     --budget standard     # no model needed: your own records
```

Or open the [live page](https://sjgant80-hub.github.io/fold-confinement/), choose your file and press run. The
file is read in the tab and the attack runs there.

It reads: **ONNX** exports of dense networks (Gemm / MatMul+Add / Tanh / ReLU / Sigmoid / LeakyRelu — the reader
is checked against PyTorch's own outputs to 4e-8 in [test/load.test.mjs](test/load.test.mjs)), **JSON** weight
files in three shapes, and **CSV or JSONL** query logs of records you already have.

## Reproduce the whole thing

```
node --test test/*.test.mjs        # the kernels, the seam/1 contract vectors, the ONNX reader, the page
node src/round3-all.mjs            # the sealed run: 14 teachers x 12 attackers, about 85 minutes on 12 cores
node src/merge.mjs                 # the verdicts against the sealed thresholds
```

Everything is deterministic from `SEED 0x5EEDC0DE`. Each cell is independent, so the run shards any way you like
and a stranger's CI reproduces it.

## How the order is proved

| | |
| --- | --- |
| [`PREREGISTERED.md`](PREREGISTERED.md) | round 1, sealed `b07db74a…`, with the round-2 addendum `379f61fc…` |
| [`PREREGISTERED-ROUND3.md`](PREREGISTERED-ROUND3.md) | this round, sealed `f374c1e7…`: the arsenal, the depths, every threshold and the expected shape of the depth curve |
| [`SEAL.txt`](SEAL.txt) | the hashes, written before the harness existed |
| git | the first commit contains the pre-registration and **no round-3 code**. The order is on the record, not asserted |

Before anything was changed, rounds 1, 2 and 2b were re-run on this machine and reproduced bit for bit against
`SEAL.txt`. The round-3 kernel rebuilds round 1's teachers to a maximum difference of `0.00e+0`
([test/identity.test.mjs](test/identity.test.mjs)).

## The reds this round carries

| | |
| --- | --- |
| **C4** | the depth curve is **not** the sealed shape. R = 1.54x → 11.17x → 80.31x → 39.17x: it climbs hard to depth 3 and falls at depth 4. Named cause: roughness is not matched across depth — at depths 3 and 4 the fold is 1.73x and 1.54x rougher than its control, against 1.20x at depth 2 |
| **C5** | the quantitative form is **rejected**. Steps 7.25x, 7.19x, 0.49x against the sealed band 1.31–5.24 |
| **C6** | the null suite **kills the fold attribution**. Named cause: the suite had one non-fold random control and no family of them, so the round could not tell "folding resists" from "a fixed random structure that is not a dense network resists" |
| **C7** | **round 2 retracted**. Named cause: plain SGD at a fixed learning rate diverging at width, read as the teacher resisting |

Each red is a named cause and a next step, not a shrug. The fix for C6 is the next round: sweep a family of fixed
random function classes at matched parameters **and matched roughness**, and find which measurable property of the
class predicts resistance.

## What is open

Transformers. Scale. Attackers not in this arsenal. Models with more than one output. Each is named, not implied
as done. Everything here is measured on structures with four inputs and 49 to 25,745 parameters.

## Built on

The estate's own organs: the [house standard](https://sjgant80-hub.github.io/house-standard/) (the page and its
ship gate), [witness](https://github.com/sjgant80-hub/witness) and proof-of-play (the mutation gate), the
[`seam/1` contract](https://sjgant80-hub.github.io/assertion-store/seam/CONTRACT.md) from `assertion-store` and
`dsi-bridge` (the receipt, checked against the contract's own test vectors), the split discipline from
`kar-builder/kernel/distill.mjs`, and the cube from `femto-cube` and `twelve-faces`.

Powered by the Konomi architecture, created by Thomas Frumkin.

DSI (Distributed Synthetic Intelligence) and GEP by Gary W. Floyd, Lumiea Systems Research Division — ThunderStruck Service LLC.

MIT licence, holder Simon Gant. Built by Kar, supplied by [AI Native Solutions](https://www.ai-nativesolutions.com).
