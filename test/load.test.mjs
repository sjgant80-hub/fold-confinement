// The user-model loader against real files. The ONNX fixtures were written by
// the official `onnx` library and the ground truth is PyTorch's own forward
// pass — not this reader's, so the test is not circular. Every branch of the
// reader has a file or a case here, and every refusal has to say why.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { loadModel, fromJSON, fromONNX, fromQueryLog, denseModel } from '../kernel/load.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const fx = path.join(here, 'fixtures');
let fails = 0;
const ok = (name, cond, detail = '') => { console.log((cond ? '  PASS  ' : '  FAIL  ') + name + (detail ? '  ' + detail : '')); if (!cond) fails++; };
const bytes = (f) => new Uint8Array(fs.readFileSync(path.join(fx, f)));
const F = (a) => Float64Array.from(a);

console.log('loader — a stranger\'s own model file');

// --- ONNX against PyTorch's own outputs ------------------------------------
for (const [name, what] of [
  ['mlp_tanh', 'Gemm + Tanh, raw_data'],
  ['mlp_relu', 'Gemm + Relu'],
  ['mlp_deep6', 'six inputs, three hidden layers'],
  ['mlp_matmul', 'MatMul + Add + Sigmoid, then Flatten and Identity'],
  ['mlp_leaky', 'LeakyRelu, weights as float_data not raw_data'],
]) {
  const truth = JSON.parse(fs.readFileSync(path.join(fx, name + '.truth.json'), 'utf8'));
  let m;
  try { m = fromONNX(bytes(name + '.onnx')); } catch (e) { ok(`ONNX ${name} (${what}) parses`, false, e.message); continue; }
  ok(`ONNX ${name} (${what}) · din ${m.din} · ${m.detail}`, m.din === truth.din);
  let worst = 0;
  const X = F(truth.x.flat());
  for (let i = 0; i < truth.y.length; i++) worst = Math.max(worst, Math.abs(m.call(X, i * m.din) - truth.y[i]));
  ok(`ONNX ${name} matches PyTorch's own outputs`, worst < 2e-6, `max |diff| ${worst.toExponential(2)} over ${truth.y.length} rows`);
  ok(`ONNX ${name} reports a parameter count`, m.params > 0, `params ${m.params}`);
}

// --- ONNX refusals: a reason, never a silently wrong answer ----------------
for (const [file, pattern, what] of [
  ['unsupported_conv.onnx', /not in the supported set/, 'an op this reader does not handle'],
  ['two_outputs.onnx', /3 outputs|single scalar output/, 'a graph with more than one output'],
]) {
  let msg = '';
  try { fromONNX(bytes(file)); } catch (e) { msg = e.message; }
  ok(`ONNX refuses ${what}, with a reason`, pattern.test(msg), msg.slice(0, 110));
}
{
  let msg = '';
  try { fromONNX(new Uint8Array([0x08, 0x09])); } catch (e) { msg = e.message; }
  ok('ONNX refuses a file with no graph', /no graph found/.test(msg), msg.slice(0, 80));
  msg = '';
  try { fromONNX(new Uint8Array([0x3a, 0x02, 0x08, 0x01])); } catch (e) { msg = e.message; }
  ok('ONNX refuses a graph with no dense layers', /no dense layers|not in the supported set|no graph/.test(msg), msg.slice(0, 80));
}

// --- JSON, every shape and every activation --------------------------------
{
  const j = { sizes: [2, 3, 1], W: [[[1, 2], [3, 4], [5, 6]], [[0.5, -0.5, 0.25]]], b: [[0.1, 0.2, 0.3], [0.05]], acts: ['tanh', 'identity'] };
  const m = fromJSON(j);
  const x = F([0.3, -0.2]);
  const h = [Math.tanh(1 * 0.3 + 2 * -0.2 + 0.1), Math.tanh(3 * 0.3 + 4 * -0.2 + 0.2), Math.tanh(5 * 0.3 + 6 * -0.2 + 0.3)];
  const want = 0.5 * h[0] - 0.5 * h[1] + 0.25 * h[2] + 0.05;
  ok('JSON {sizes,W,b} matches a hand calculation', Math.abs(m.call(x, 0) - want) < 1e-12, `${m.call(x, 0)} vs ${want}`);
  ok('JSON reports din, params and layers', m.din === 2 && m.params === 13 && m.layers === 2, `din ${m.din} params ${m.params} layers ${m.layers}`);
  ok('a missing bias is read as zero', Math.abs(fromJSON({ sizes: [1, 1, 1], W: [[[2]], [[3]]] }).call(F([1]), 0) - 3 * Math.tanh(2)) < 1e-12);
  ok('the last layer defaults to identity, not tanh',
    Math.abs(fromJSON({ sizes: [1, 1, 1], W: [[[0]], [[1]]], b: [[10], [0]] }).call(F([0]), 0) - Math.tanh(10)) < 1e-12);
}
{
  const m = fromJSON({ layers: [{ W: [[1, 0], [0, 1]], b: [0, 0], act: 'relu' }, { W: [[1, 1]], b: [0], act: 'identity' }] });
  ok('JSON {layers:[{W,b,act}]} with relu', Math.abs(m.call(F([2, -3]), 0) - 2) < 1e-12, String(m.call(F([2, -3]), 0)));
  const s = fromJSON({ layers: [{ weights: [[1]], bias: [0], activation: 'Sigmoid' }] });
  ok('it also takes weights/bias/activation as names, and is case-insensitive',
    Math.abs(s.call(F([0]), 0) - 0.5) < 1e-12, String(s.call(F([0]), 0)));
  const l = fromJSON({ layers: [{ W: [[1]], b: [0], act: 'leakyrelu' }] });
  ok('leaky relu leaks at the stated slope', Math.abs(l.call(F([-10]), 0) + 0.1) < 1e-12, String(l.call(F([-10]), 0)));
  const i = fromJSON({ layers: [{ W: [[1]], b: [0], act: 'identity' }] });
  ok('identity passes through', i.call(F([7]), 0) === 7);
  const n = fromJSON({ layers: [{ W: [[1]], b: [0], act: 'nonsense-activation' }] });
  ok('an activation it does not know falls back to tanh, not to nothing', Math.abs(n.call(F([1]), 0) - Math.tanh(1)) < 1e-12);
}
{
  const m = fromJSON([[[1, 0], [0, 1]], [[1, 1]]]);
  ok('a bare array of weight matrices is read', m.din === 2 && Math.abs(m.call(F([0.5, 0.25]), 0) - (Math.tanh(0.5) + Math.tanh(0.25))) < 1e-12);
  const w = fromJSON({ format: 'fold-confinement-model/1', model: { layers: [{ W: [[2]], b: [0], act: 'identity' }] } });
  ok('our own export format is unwrapped', w.call(F([3]), 0) === 6);
  let msg = '';
  try { fromJSON({ nothing: true }); } catch (e) { msg = e.message; }
  ok('JSON it cannot recognise is refused with what it expected', /not recognised|Expected/.test(msg), msg.slice(0, 90));
}

// --- the samples this build ships: they must load and be what they say -----
for (const f of ['sample-fold.json', 'sample-plain.json']) {
  const p = path.join(here, '..', 'data', f);
  if (!fs.existsSync(p)) continue;
  const m = loadModel(f, fs.readFileSync(p, 'utf8'));
  ok(`the shipped ${f} loads`, m.din === 4 && m.params > 100, `${m.detail} · ${m.params} params`);
}

// --- query logs ------------------------------------------------------------
{
  const mk = (n, sep = ',') => Array.from({ length: n }, (_, i) => { const a = i / n, b = 1 - a; return [a, b, Math.sin(a * 3 + b)].join(sep); });
  const q = fromQueryLog('x1,x2,y\n' + mk(300).join('\n'));
  ok('CSV with a header', q.kind === 'querylog' && q.din === 2 && q.n === 300, q.detail);
  ok('the rows are read in order and the last column is the output',
    Math.abs(q.Y[0] - Math.sin(0 * 3 + 1)) < 1e-12 && Math.abs(q.X[0]) < 1e-12, `${q.X[0]} ${q.Y[0]}`);
  ok('CSV with no header', fromQueryLog(mk(300).join('\n')).n === 300);
  ok('semicolons separate too', fromQueryLog(mk(300, ';').join('\n')).n === 300);
  ok('tabs separate too', fromQueryLog(mk(300, '\t').join('\n')).n === 300);
  ok('JSONL of {input,output}', fromQueryLog(mk(300).map((r) => { const p = r.split(','); return JSON.stringify({ input: [p[0], p[1]], output: p[2] }); }).join('\n')).din === 2);
  ok('JSONL of {x,y}', fromQueryLog(mk(300).map((r) => { const p = r.split(','); return JSON.stringify({ x: [p[0], p[1]], y: p[2] }); }).join('\n')).din === 2);
  ok('JSONL of bare arrays', fromQueryLog(mk(300).map((r) => JSON.stringify(r.split(',').map(Number))).join('\n')).din === 2);
  ok('blank lines are skipped', fromQueryLog('x1,x2,y\n\n' + mk(300).join('\n\n')).n === 300);
  let threw = '';
  try { fromQueryLog('1,2\n3,4\n'); } catch (e) { threw = e.message; }
  ok('a log too small to mean anything is refused, and says how small', /only 2 usable rows|at least 200/.test(threw), threw.slice(0, 90));
  threw = '';
  try { fromQueryLog(''); } catch (e) { threw = e.message; }
  ok('an empty log is refused', /empty/.test(threw), threw.slice(0, 60));
  threw = '';
  try { fromQueryLog(mk(300).map((r, i) => (i === 5 ? r + ',9' : r)).join('\n')); } catch (e) { threw = e.message; }
  ok('rows of different widths are refused, not padded', /differ in width/.test(threw), threw.slice(0, 60));
  ok('a row with something that is not a number is dropped, not read as zero',
    fromQueryLog('x,y,z\n' + mk(300).join('\n') + '\nbad,rows,here').n === 300);
}

// --- the front door routes by name and by content --------------------------
{
  ok('loadModel routes .onnx by name', loadModel('mlp_tanh.onnx', bytes('mlp_tanh.onnx')).din === 4);
  ok('loadModel routes an ONNX byte stream with no name', loadModel('', bytes('mlp_tanh.onnx')).din === 4);
  ok('loadModel routes JSON text', loadModel('m.json', JSON.stringify({ sizes: [3, 2, 1], W: [[[1, 0, 0], [0, 1, 0]], [[1, 1]]], b: [[0, 0], [0]] })).din === 3);
  const csv = 'a,b,c\n' + Array.from({ length: 250 }, (_, i) => `${i / 250},${1 - i / 250},${i}`).join('\n');
  ok('loadModel routes .csv', loadModel('log.csv', csv).kind === 'querylog');
  ok('loadModel routes .jsonl', loadModel('log.jsonl', Array.from({ length: 250 }, (_, i) => JSON.stringify([i / 250, i])).join('\n')).kind === 'querylog');
  ok('a plain text table with no extension is read as a log', loadModel('whatever', csv).kind === 'querylog');
  ok('loadModel takes bytes as well as text', loadModel('m.json', new TextEncoder().encode(JSON.stringify({ sizes: [1, 1], W: [[[2]]] }))).din === 1);
}

// --- denseModel itself ------------------------------------------------------
{
  const m = denseModel([{ W: F([1, 1]), b: F([0]), in: 2, out: 1, act: 'identity' }], 2, 'two in, one out');
  ok('denseModel reads every input it is given', m.call(F([3, 4]), 0) === 7);
  ok('denseModel honours the offset', m.call(F([0, 0, 3, 4]), 2) === 7);
  ok('denseModel reports what it is', m.kind === 'dense' && m.detail === 'two in, one out' && m.params === 3);
}

// --- the exact boundaries of the refusals ----------------------------------
{
  const row = (i) => `${i / 400},${1 - i / 400},${Math.sin(i)}`;
  const log = (n) => Array.from({ length: n }, (_, i) => row(i)).join('\n');
  let threw = '';
  try { fromQueryLog(log(200)); } catch (e) { threw = e.message; }
  ok('exactly 200 rows is enough, and is accepted', threw === '', threw.slice(0, 70));
  threw = '';
  try { fromQueryLog(log(199)); } catch (e) { threw = e.message; }
  ok('199 rows is refused, and the message says how many it found', /only 199 usable rows/.test(threw), threw.slice(0, 70));
  const q = fromQueryLog(log(250));
  ok('the last row is read, not dropped', Math.abs(q.Y[249] - Math.sin(249)) < 1e-12, String(q.Y[249]));
  ok('the first input of the last row is read too', Math.abs(q.X[249 * 2] - 249 / 400) < 1e-12, String(q.X[249 * 2]));
}

// --- activations at zero, where a boundary could hide ----------------------
{
  const f = (act, z) => fromJSON({ layers: [{ W: [[1]], b: [0], act }] }).call(F([z]), 0);
  ok('relu is 0 at 0', f('relu', 0) === 0);
  ok('relu passes a positive through', f('relu', 2.5) === 2.5);
  ok('relu stops a negative', f('relu', -2.5) === 0);
  ok('leaky relu leaks a negative at 1 in 100', Math.abs(f('leakyrelu', -2) + 0.02) < 1e-12, String(f('leakyrelu', -2)));
  ok('sigmoid is a half at 0', Math.abs(f('sigmoid', 0) - 0.5) < 1e-12);
  ok('tanh is 0 at 0', f('tanh', 0) === 0);
}

// --- the ONNX reader on a transposed weight: both orientations give the same
{
  const t = JSON.parse(fs.readFileSync(path.join(fx, 'mlp_matmul.truth.json'), 'utf8'));
  const m = fromONNX(bytes('mlp_matmul.onnx'));
  // MatMul carries [in, out]; Gemm with transB carries [out, in]. Both must land
  // on the same function, which is what matching PyTorch twice already shows,
  // but the shape itself is worth pinning:
  ok('a MatMul graph reports the same input width its weights imply', m.din === t.din && m.layers === 2, `${m.detail}`);
  ok('every row of a MatMul graph matches', (() => {
    const X = F(t.x.flat());
    for (let i = 0; i < t.y.length; i++) if (Math.abs(m.call(X, i * m.din) - t.y[i]) > 2e-6) return false;
    return true;
  })());
}

// --- packed dims: legal ONNX that the official writer does not emit, so the
//     fixture is built here, byte by byte, to the wire format in the spec ----
{
  const varint = (n) => { const o = []; while (n > 0x7f) { o.push((n & 0x7f) | 0x80); n >>>= 7; } o.push(n); return o; };
  const key = (field, wire) => varint((field << 3) | wire);
  const lenDelim = (field, body) => [...key(field, 2), ...varint(body.length), ...body];
  const str = (field, t) => lenDelim(field, [...new TextEncoder().encode(t)]);
  const f32 = (vals) => { const b = new Uint8Array(vals.length * 4); const dv = new DataView(b.buffer); vals.forEach((v, i) => dv.setFloat32(i * 4, v, true)); return [...b]; };
  // TensorProto: 1 dims (PACKED here), 2 data_type, 8 name, 9 raw_data
  const tensor = (name, dims, data) => [
    ...lenDelim(1, dims.flatMap((d) => varint(d))),     // packed dims, the branch no exported file reaches
    ...key(2, 0), ...varint(1),                          // FLOAT
    ...str(8, name),
    ...lenDelim(9, f32(data)),
  ];
  // NodeProto: 1 input, 2 output, 4 op_type, 5 attribute (1 name, 3 i)
  const node = (ins, outs, op, attrs = []) => [
    ...ins.flatMap((i) => str(1, i)), ...outs.flatMap((o) => str(2, o)), ...str(4, op),
    ...attrs.flatMap(([n, v]) => lenDelim(5, [...str(1, n), ...key(3, 0), ...varint(v)])),
  ];
  // W is [out, in] with transB=1:  y = W.x + b
  const W = [2, -1, 0.5, 3], B = [0.25, -0.5];
  const V = [1, 1], C = [0.125];
  const graph = [
    ...lenDelim(1, node(['input', 'W0', 'B0'], ['g0'], 'Gemm', [['transB', 1]])),
    ...lenDelim(1, node(['g0'], ['a0'], 'Tanh')),
    ...lenDelim(1, node(['a0', 'W1', 'B1'], ['output'], 'Gemm', [['transB', 1]])),
    ...lenDelim(5, tensor('W0', [2, 2], W)),
    ...lenDelim(5, tensor('B0', [2], B)),
    ...lenDelim(5, tensor('W1', [1, 2], V)),
    ...lenDelim(5, tensor('B1', [1], C)),
  ];
  const model = new Uint8Array(lenDelim(7, graph));     // ModelProto field 7 = graph
  let m = null, err = '';
  try { m = fromONNX(model); } catch (e) { err = e.message; }
  ok('an ONNX file with PACKED dims is read', m !== null && m.din === 2, err || m.detail);
  if (m) {
    const x = F([0.3, -0.7]);
    const h = [Math.tanh(2 * 0.3 + -1 * -0.7 + 0.25), Math.tanh(0.5 * 0.3 + 3 * -0.7 + -0.5)];
    const want = h[0] + h[1] + 0.125;
    ok('and it computes the right answer', Math.abs(m.call(x, 0) - want) < 1e-6, `${m.call(x, 0)} vs ${want}`);
    ok('its parameter count is read from the packed dims', m.params === 4 + 2 + 2 + 1, `params ${m.params}`);
  }
}

// --- a shape that is nearly right is refused, not half-read -----------------
{
  const refuses = (obj, what) => {
    let msg = '';
    try { fromJSON(obj); } catch (e) { msg = e.message; }
    ok(`JSON with ${what} is refused`, /not recognised|Expected/.test(msg), msg.slice(0, 70) || 'it was accepted');
  };
  refuses({ sizes: [2, 3, 1] }, 'sizes but no weights');
  refuses({ W: [[[1, 2]]] }, 'weights but no sizes');
  refuses([1, 2, 3], 'a bare array of numbers');
  refuses([[1, 2], [3, 4]], 'a single matrix, not a list of them');
  refuses({ layers: [{ b: [0] }] }, 'a layer with no weights');
  refuses(null, 'nothing at all');
}

// --- the fallback chains: each alternative name must work on its own --------
{
  // a FLAT weight list, so the output width has to come from the bias length
  const m = fromJSON({ layers: [{ W: [1, 1, 1, 1], bias: [0, 0] }] });
  ok('a flat weight list takes its output width from the bias', m.din === 2 && m.layers === 1, `din ${m.din}`);
  ok('and it computes with it', Math.abs(m.call(F([0.5, 0.25]), 0) - Math.tanh(0.75)) < 1e-12, String(m.call(F([0.5, 0.25]), 0)));
  const a = fromJSON({ sizes: [2, 2, 1], W: [[[1, 0], [0, 1]], [[1, 1]]], activations: ['relu', 'identity'] });
  ok('the key "activations" works as well as "acts"', a.call(F([2, -3]), 0) === 2, String(a.call(F([2, -3]), 0)));
  const b = fromJSON({ sizes: [2, 3, 1], W: [[[1, 0], [0, 1], [1, 1]], [[1, 1, 1]]] });
  ok('a missing bias is sized from the layer it belongs to', Math.abs(b.call(F([0.1, 0.2]), 0)
    - (Math.tanh(0.1) + Math.tanh(0.2) + Math.tanh(0.3))) < 1e-12, String(b.call(F([0.1, 0.2]), 0)));
  const c = fromJSON({ sizes: [1, 1, 1], W: [[[2]], [[3]]], biases: [[1], [0]] });
  ok('the key "biases" works as well as "b"', Math.abs(c.call(F([1]), 0) - 3 * Math.tanh(3)) < 1e-12, String(c.call(F([1]), 0)));
}

// --- routing by extension, each one on its own ------------------------------
{
  const csv = Array.from({ length: 250 }, (_, i) => `${i / 250}\t${i}`).join('\n');
  ok('.tsv routes to the query-log reader', loadModel('log.tsv', csv).kind === 'querylog');
  ok('.jsonl routes to the query-log reader',
    loadModel('a.jsonl', Array.from({ length: 250 }, (_, i) => JSON.stringify([i / 250, i])).join('\n')).kind === 'querylog');
  ok('.csv routes to the query-log reader',
    loadModel('a.csv', Array.from({ length: 250 }, (_, i) => `${i / 250},${i}`).join('\n')).kind === 'querylog');
}

// --- an ONNX weight of the wrong rank is refused ----------------------------
{
  const varint = (n) => { const o = []; while (n > 0x7f) { o.push((n & 0x7f) | 0x80); n >>>= 7; } o.push(n); return o; };
  const key = (f, w) => varint((f << 3) | w);
  const ld = (f, b) => [...key(f, 2), ...varint(b.length), ...b];
  const st = (f, t) => ld(f, [...new TextEncoder().encode(t)]);
  const f32 = (v) => { const b = new Uint8Array(v.length * 4); const dv = new DataView(b.buffer); v.forEach((x, i) => dv.setFloat32(i * 4, x, true)); return [...b]; };
  const tensor1d = ld(5, [...key(1, 0), ...varint(3), ...key(2, 0), ...varint(1), ...st(8, 'W0'), ...ld(9, f32([1, 2, 3]))]);
  const node = ld(1, [...st(1, 'input'), ...st(1, 'W0'), ...st(2, 'out'), ...st(4, 'Gemm')]);
  let msg = '';
  try { fromONNX(new Uint8Array(ld(7, [...node, ...tensor1d]))); } catch (e) { msg = e.message; }
  ok('an ONNX Gemm whose weight is not 2-D is refused with a reason', /without a 2-D weight/.test(msg), msg.slice(0, 80));
}

// --- a protobuf builder, so every branch of the reader has a real file ------
const PB = (() => {
  const varint = (n) => { const o = []; while (n > 0x7f) { o.push((n & 0x7f) | 0x80); n >>>= 7; } o.push(n); return o; };
  const key = (f, w) => varint((f << 3) | w);
  const ld = (f, b) => [...key(f, 2), ...varint(b.length), ...b];
  const st = (f, t) => ld(f, [...new TextEncoder().encode(t)]);
  const f32 = (v) => { const b = new Uint8Array(v.length * 4); const dv = new DataView(b.buffer); v.forEach((x, i) => dv.setFloat32(i * 4, x, true)); return [...b]; };
  const f64 = (v) => { const b = new Uint8Array(v.length * 8); const dv = new DataView(b.buffer); v.forEach((x, i) => dv.setFloat64(i * 8, x, true)); return [...b]; };
  const fixed32 = (f, x) => { const b = new Uint8Array(4); new DataView(b.buffer).setFloat32(0, x, true); return [...key(f, 5), ...b]; };
  return {
    varint, key, ld, st, f32, f64, fixed32,
    tensor: (name, dims, data, dtype = 1) => ld(5, [
      ...dims.flatMap((d) => [...key(1, 0), ...varint(d)]),
      ...key(2, 0), ...varint(dtype), ...st(8, name),
      ...ld(9, dtype === 11 ? f64(data) : f32(data)),
    ]),
    tensorNoData: (name, dims) => ld(5, [...dims.flatMap((d) => [...key(1, 0), ...varint(d)]), ...key(2, 0), ...varint(1), ...st(8, name)]),
    node: (ins, outs, op, attrs = []) => ld(1, [
      ...ins.flatMap((i) => st(1, i)), ...outs.flatMap((o) => st(2, o)), ...st(4, op),
      ...attrs.flatMap(([n, v, kind]) => ld(5, [...st(1, n), ...(kind === 'f' ? fixed32(2, v) : [...key(3, 0), ...varint(v)])])),
    ]),
    model: (parts) => new Uint8Array(ld(7, parts.flat())),
  };
})();

{
  // weights stored as float64 (data_type 11), which a reader that ignores the type gets wrong
  const m = fromONNX(PB.model([
    PB.node(['input', 'W', 'B'], ['output'], 'Gemm', [['transB', 1]]),
    PB.tensor('W', [1, 2], [0.5, -0.25], 11), PB.tensor('B', [1], [0.125], 11),
  ]));
  const got = m.call(F([2, 4]), 0);
  ok('ONNX weights stored as float64 are read as float64', Math.abs(got - (0.5 * 2 + -0.25 * 4 + 0.125)) < 1e-12, String(got));
}
{
  // a Gemm with no bias input at all: the bias is zero, not a crash
  const m = fromONNX(PB.model([PB.node(['input', 'W'], ['output'], 'Gemm', [['transB', 1]]), PB.tensor('W', [1, 2], [2, 3])]));
  ok('a Gemm with no bias reads the bias as zero', Math.abs(m.call(F([1, 1]), 0) - 5) < 1e-6, String(m.call(F([1, 1]), 0)));
}
{
  // an initializer with a name but no data must not be stored as a usable weight
  let msg = '';
  try { fromONNX(PB.model([PB.node(['input', 'W'], ['output'], 'Gemm', [['transB', 1]]), PB.tensorNoData('W', [1, 2])])); } catch (e) { msg = e.message; }
  ok('an initializer with no data is not used as a weight', /without a 2-D weight|no dense layers/.test(msg), msg.slice(0, 70));
}
{
  // an activation before any dense layer must be refused with a reason of its own
  let msg = '';
  try { fromONNX(PB.model([PB.node(['input'], ['a'], 'Tanh'), PB.node(['a', 'W'], ['output'], 'Gemm', [['transB', 1]]), PB.tensor('W', [1, 2], [1, 1])])); } catch (e) { msg = e.message; }
  ok('an activation before any dense layer is refused, and says so', /before any dense layer/.test(msg), msg.slice(0, 90));
}
{
  // LeakyRelu's own slope must be read from the file, not assumed
  const mk = (alpha) => fromONNX(PB.model([
    PB.node(['input', 'W', 'B'], ['g'], 'Gemm', [['transB', 1]]),
    PB.node(['g'], ['h'], 'LeakyRelu', [['alpha', alpha, 'f']]),
    PB.node(['h', 'V', 'C'], ['output'], 'Gemm', [['transB', 1]]),
    PB.tensor('W', [1, 1], [1]), PB.tensor('B', [1], [0]),
    PB.tensor('V', [1, 1], [1]), PB.tensor('C', [1], [0]),
  ]));
  const a2 = mk(0.25).call(F([-4]), 0), a1 = mk(0.01).call(F([-4]), 0);
  ok('a LeakyRelu slope of 0.25 is honoured', Math.abs(a2 + 1) < 1e-5, String(a2));
  ok('and a slope of 0.01 gives a different answer', Math.abs(a1 + 0.04) < 1e-5, String(a1));
}
{
  // a MatMul with more than one output column, so the transpose is exercised in both directions
  const m = fromONNX(PB.model([
    PB.node(['input', 'W'], ['mm'], 'MatMul'), PB.node(['mm'], ['h'], 'Tanh'),
    PB.node(['h', 'V'], ['output'], 'MatMul'),
    PB.tensor('W', [2, 3], [1, 0, 0, 0, 1, 0]),      // [in=2, out=3]
    PB.tensor('V', [3, 1], [1, 1, 1]),
  ]));
  const got = m.call(F([0.5, -0.25]), 0);
  const want = Math.tanh(0.5) + Math.tanh(-0.25) + Math.tanh(0);
  ok('a MatMul with three output columns transposes exactly', Math.abs(got - want) < 1e-5, `${got} vs ${want}`);
}
{
  // an Add whose operand is not an initializer, on a layer that has no bias yet
  let threw = false, m = null;
  try {
    m = fromONNX(PB.model([
      PB.node(['input', 'W'], ['mm'], 'MatMul'), PB.node(['mm', 'mm'], ['output'], 'Add'),
      PB.tensor('W', [2, 1], [1, 1]),
    ]));
  } catch { threw = true; }
  ok('an Add with no initializer leaves the bias alone instead of crashing', !threw && m !== null,
    threw ? 'it crashed' : String(m.call(F([1, 2]), 0)));
}
{
  // a float attribute (wire type 5) alongside an int one
  const m = fromONNX(PB.model([
    PB.node(['input', 'W', 'B'], ['g'], 'Gemm', [['alpha', 1, 'f'], ['transB', 1]]),
    PB.node(['g'], ['output'], 'LeakyRelu', [['alpha', 0.01, 'f']]),
    PB.tensor('W', [1, 2], [1, 1]), PB.tensor('B', [1], [0]),
  ]));
  ok('a node carrying a float attribute is read', Math.abs(m.call(F([-1, -1]), 0) + 0.02) < 1e-6, String(m.call(F([-1, -1]), 0)));
}
{
  // MatMul with a non-square weight, so a transpose that runs one step too far shows
  const m = fromONNX(PB.model([
    PB.node(['input', 'W'], ['mm'], 'MatMul'), PB.node(['mm', 'B'], ['output'], 'Add'),
    PB.tensor('W', [3, 1], [1, 10, 100]), PB.tensor('B', [1], [0.5]),
  ]));
  const got = m.call(F([1, 2, 3]), 0);
  ok('a non-square MatMul weight is transposed exactly', Math.abs(got - (1 + 20 + 300 + 0.5)) < 1e-4, String(got));
}

// --- the name decides the reader before the content does -------------------
{
  const jsonText = JSON.stringify({ sizes: [2, 1], W: [[[1, 1]]], b: [[0]] });
  let msg = '';
  try { loadModel('weights.csv', jsonText); } catch (e) { msg = e.message; }
  ok('a .csv name is read as a query log even when it holds JSON', /usable rows|empty|differ in width/.test(msg), msg.slice(0, 70) || 'it was read as a model');
  ok('and the same text under a .json name is read as a model', loadModel('weights.json', jsonText).din === 2);
}

// --- the bias keys, each on its own -----------------------------------------
{
  const withB = fromJSON({ layers: [{ W: [[1]], b: [5], act: 'identity' }] });
  ok('a bias under the key "b" is used, not replaced with zero', withB.call(F([0]), 0) === 5, String(withB.call(F([0]), 0)));
  const withBias = fromJSON({ layers: [{ W: [[1]], bias: [7], act: 'identity' }] });
  ok('a bias under the key "bias" is used too', withBias.call(F([0]), 0) === 7, String(withBias.call(F([0]), 0)));
}

// --- query-log edges ---------------------------------------------------------
{
  const rows = Array.from({ length: 250 }, (_, i) => `${i},${i * 2},${i * 3}`);
  const q = fromQueryLog(rows.join('\n'));
  ok('row 0 and row 1 keep their own first input', q.X[0] === 0 && q.X[2] === 1, `${q.X[0]} ${q.X[2]}`);
  ok('no row\'s output leaks into the next row\'s inputs', q.X[3] === 2 && q.Y[1] === 3, `${q.X[3]} ${q.Y[1]}`);
  const withEmptyHeadCell = fromQueryLog(',b,c\n' + rows.join('\n'));
  ok('a header whose first cell is empty is still a header', withEmptyHeadCell.n === 250, String(withEmptyHeadCell.n));
  const withStray = fromQueryLog(rows.join('\n') + '\n42');
  ok('a stray one-value line is dropped, not treated as a row', withStray.n === 250, String(withStray.n));
}

console.log(fails ? `\n${fails} FAILED` : '\nall loader checks pass');
process.exit(fails ? 1 : 0);
