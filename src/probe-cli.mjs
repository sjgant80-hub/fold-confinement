// The product, from the command line and from your own CI.
//
//   node src/probe-cli.mjs <your-model.onnx|.json|.csv> [--budget quick|standard|sealed] [--range -1,1] [--out receipt.json]
//
// Reads your file from disk, runs the same arsenal the sealed experiment runs,
// prints the confinement score with all four components, and writes the
// receipt. Nothing is uploaded; the kernel makes no network call.
import fs from 'node:fs';
import path from 'node:path';
import { loadModel } from '../kernel/load.mjs';
import { probe, BUDGETS } from '../kernel/probe.mjs';

const argv = process.argv.slice(2);
const flag = (k, d) => { const i = argv.indexOf(k); return i >= 0 ? argv[i + 1] : d; };
const file = argv.find((a) => !a.startsWith('--') && argv[argv.indexOf(a) - 1] !== '--budget' && argv[argv.indexOf(a) - 1] !== '--range' && argv[argv.indexOf(a) - 1] !== '--out');
if (!file) {
  console.error('usage: node src/probe-cli.mjs <model.onnx|model.json|log.csv> [--budget quick|standard|sealed] [--range -1,1] [--out receipt.json]');
  process.exit(2);
}
const budget = flag('--budget', 'quick');
if (!BUDGETS[budget]) { console.error(`--budget must be one of: ${Object.keys(BUDGETS).join(', ')}`); process.exit(2); }
const range = String(flag('--range', '-1,1')).split(',').map(Number);
const outPath = flag('--out', 'confinement-receipt.json');

const bytes = new Uint8Array(fs.readFileSync(file));
const model = loadModel(path.basename(file), bytes);
console.log(`loaded: ${model.kind} · ${model.detail}${model.params ? ' · ' + model.params + ' parameters' : ''}`);
console.log(`budget: ${BUDGETS[budget].label}`);
console.log('');

let last = '';
const o = await probe({
  model, budget, range, yieldEvery: false,
  onProgress: (p) => { if (p.note !== last) { last = p.note; process.stdout.write(`  [${p.done}/${p.total}] ${p.note}\n`); } },
});

const e3 = (x) => (Number.isFinite(x) ? x.toExponential(3) : '—');
const r2 = (x) => (Number.isFinite(x) ? x.toFixed(2) : '—');
console.log('');
console.log(`CONFINEMENT SCORE  ${o.score} / 100`);
console.log(`  ${o.reading}`);
console.log('');
console.log('  reconstruction error, best of the arsenal      ' + e3(o.components.best_model) + '  by ' + o.best.id);
console.log('  the matched plain control, same arsenal        ' + e3(o.components.best_control) + '  by ' + o.bestControl.id);
console.log('  resistance                                    ' + r2(o.components.resistance) + 'x');
console.log('  roughness ratio                               ' + (o.roughness.model === null ? 'not applicable to a query log' : r2(o.components.roughness_ratio) + 'x'));
console.log('  roughness-normalised resistance               ' + r2(o.components.roughness_normalised_resistance) + 'x');
console.log('  resistance rises as the thief scales          ' + (o.components.capacity_slope > 0 ? 'yes — it stops improving' : 'no — it keeps improving'));
console.log('  any attacker reached parity                   ' + (o.components.parity_reached ? 'yes' : 'no'));
console.log('  capacity curve                                ' + o.components.capacity_curve.map((p) => p.cap + 'x=' + p.train.toExponential(2)).join('  '));
console.log('');
console.log('attacker       cap   your model     control        ratio');
o.rows.forEach((r, i) => {
  const c = o.controlRows[i] || {};
  console.log('  ' + r.id.padEnd(13) + String(r.cap).padStart(2) + 'x  ' +
    (r.diverged ? 'DIVERGED' : e3(r.train)).padStart(12) + '  ' +
    (c.diverged ? 'DIVERGED' : e3(c.train)).padStart(12) + '  ' +
    (r.diverged || c.diverged ? '—' : r2(r.train / c.train) + 'x').padStart(8));
});
fs.writeFileSync(outPath, JSON.stringify(o.receipt, null, 1));
console.log('');
console.log(`receipt written to ${outPath}`);
console.log(`  record sha256  ${o.receipt.record.sha256}`);
console.log(`  receipt sha256 ${o.receipt.receipt_sha256}`);
console.log('  nothing left this machine.');
