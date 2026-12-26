// Export the sealed teachers as ordinary dense weight files, so the product's
// own loader reads them through the same door a stranger's export comes in by —
// and so the page has a one-click sample.
//
// A fold IS exactly a dense network with a sparse weight pattern. Each fold
// multiplies its output by 0.618 after the activation:  a = tanh(z) * k.
// The next layer computes  tanh(W.a + b) = tanh((W*k).tanh(z) + b),
// so the factor folds into the NEXT layer's weights with nothing lost. The
// last fold's factor is a plain output scale, and the attack normalises the
// output anyway. This file asserts the dense form matches the fold's own
// forward pass before it writes anything.
//
//   node src/export-sample.mjs
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { prng, SEED, KAPPA, DIN } from '../kernel/rng.mjs';
import { buildFold, buildMLP, matchedMLPSizes } from '../kernel/teachers.mjs';
import { fromJSON } from '../kernel/load.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.join(here, '..');

/** A fold, as dense layers. Layer 0: every leaf reads the input. Layer L>0:
 *  each node reads its own eight children and nothing else. */
export function foldToDense(f) {
  const layers = [];
  // leaves
  {
    const out = f.nLeaf, W = new Float64Array(out * DIN), b = new Float64Array(out);
    for (let i = 0; i < out; i++) { for (let d = 0; d < DIN; d++) W[i * DIN + d] = f.lw[i * DIN + d]; b[i] = f.lb[i]; }
    layers.push({ W, b, in: DIN, out, act: 'tanh' });
  }
  for (let l = 0; l < f.depth; l++) {
    const lv = f.levels[l], inp = l === 0 ? f.nLeaf : f.levels[l - 1].n;
    const W = new Float64Array(lv.n * inp), b = new Float64Array(lv.n);
    // the previous level's attenuation folds into these weights
    const carry = l === 0 ? 1 : f.kappa;
    for (let j = 0; j < lv.n; j++) {
      for (let k = 0; k < 8; k++) W[j * inp + (8 * j + k)] = lv.cw[j * 8 + k] * carry;
      b[j] = lv.cb[j];
    }
    layers.push({ W, b, in: inp, out: lv.n, act: 'tanh' });
  }
  return layers;
}

const toJSON = (layers, note) => ({
  format: 'fold-confinement-model/1',
  what: note,
  model: { layers: layers.map((l) => ({
    W: Array.from({ length: l.out }, (_, j) => Array.from({ length: l.in }, (_, i) => l.W[j * l.in + i])),
    b: Array.from(l.b), act: l.act })) },
  credits: [
    'Powered by the Konomi architecture, created by Thomas Frumkin.',
    'DSI (Distributed Synthetic Intelligence) and GEP by Gary W. Floyd, Lumiea Systems Research Division — ThunderStruck Service LLC.',
  ],
});

if (process.argv[1] && process.argv[1].endsWith('export-sample.mjs')) {
  const fold = buildFold(2, SEED ^ 0xA1 ^ 2, KAPPA);
  const dense = foldToDense(fold);
  // assert: the dense form IS the fold, up to the last fold's output scale
  const r = prng(0x515E);
  let worst = 0;
  const m = fromJSON(toJSON(dense, 'x'));
  for (let t = 0; t < 2000; t++) {
    const x = Float64Array.from({ length: DIN }, () => r() * 4 - 2);
    worst = Math.max(worst, Math.abs(m.call(x, 0) * KAPPA - fold.evalOne(x, 0)));
  }
  if (!(worst < 1e-12)) { console.error(`the dense export does not match the fold: max |diff| ${worst.toExponential(3)}`); process.exit(1); }
  console.log(`dense export == the fold itself, max |diff| ${worst.toExponential(2)} over 2000 points (the last fold's 0.618 is a plain output scale, and the attack normalises the output)`);

  const target = fold.params;
  const plain = buildMLP(matchedMLPSizes(3, target).sizes, SEED ^ 0xB2 ^ 2);
  const pl = plain.L.map((l) => ({ W: l.W, b: l.b, in: l.in, out: l.out, act: 'tanh' }));
  let worst2 = 0;
  const m2 = fromJSON(toJSON(pl, 'x'));
  for (let t = 0; t < 2000; t++) {
    const x = Float64Array.from({ length: DIN }, () => r() * 4 - 2);
    worst2 = Math.max(worst2, Math.abs(m2.call(x, 0) - plain.evalOne(x, 0)));
  }
  if (!(worst2 < 1e-12)) { console.error(`the plain export does not match its teacher: ${worst2.toExponential(3)}`); process.exit(1); }
  console.log(`plain export == the matched DEEP2 control itself, max |diff| ${worst2.toExponential(2)}`);

  fs.mkdirSync(path.join(root, 'data'), { recursive: true });
  fs.writeFileSync(path.join(root, 'data', 'sample-fold.json'), JSON.stringify(toJSON(dense,
    'The sealed FOLD teacher at fold depth 2 — eight vertices and a silent centre, each vertex itself a cube, the signal multiplied by 0.618 at every fold — written out as ordinary dense layers so any tool can read it.'), null, 1));
  fs.writeFileSync(path.join(root, 'data', 'sample-plain.json'), JSON.stringify(toJSON(pl,
    'The matched plain control: the same number of sequential nonlinear layers and the same parameter count as the folded sample, with no cube and no attenuation.'), null, 1));
  console.log('written: data/sample-fold.json · data/sample-plain.json');
}
