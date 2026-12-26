// LOAD A USER'S OWN MODEL — their file, on their machine, nothing uploaded.
// Four doors, all local:
//   1. JSON        — a weights export: {sizes,W,b} | {layers:[{W,b,act}]} | nested arrays
//   2. ONNX        — a real minimal protobuf reader for Gemm / MatMul+Add / Tanh / Relu /
//                    Sigmoid / LeakyRelu chains, which is what an exported MLP is
//   3. query log   — CSV or JSONL of their own records: inputs..., output. No model at all
//   4. a function  — JS the user pastes; it never leaves the page
// Everything returns { call(X, off) -> number, din, kind, detail, params }.

const tanh = Math.tanh;
const ACT = {
  tanh, relu: (z) => (z > 0 ? z : 0), sigmoid: (z) => 1 / (1 + Math.exp(-z)),
  leakyrelu: (z) => (z > 0 ? z : 0.01 * z), identity: (z) => z, linear: (z) => z, none: (z) => z,
};
// a layer may carry its own slope, as ONNX's LeakyRelu does
const actOf = (name, alpha) => (name === 'leakyrelu' && typeof alpha === 'number'
  ? (z) => (z > 0 ? z : alpha * z)
  : (ACT[name] || tanh));

// --------------------------------------------------------------- dense MLP
export function denseModel(layers, din, detail) {
  // layers: [{ W: Float64Array(out*in), b: Float64Array(out), in, out, act }]
  const bufs = layers.map((l) => new Float64Array(l.out));
  const params = layers.reduce((a, l) => a + l.out + l.out * l.in, 0);
  return {
    kind: 'dense', din, detail, params, layers: layers.length,
    call(X, off = 0) {
      let a = null;
      for (let li = 0; li < layers.length; li++) {
        const l = layers[li], o = bufs[li], f = actOf(l.act, l.alpha);
        for (let j = 0; j < l.out; j++) {
          let z = l.b ? l.b[j] : 0, w = j * l.in;
          if (a === null) for (let i = 0; i < l.in; i++) z += l.W[w + i] * X[off + i];
          else for (let i = 0; i < l.in; i++) z += l.W[w + i] * a[i];
          o[j] = f(z);
        }
        a = o;
      }
      return a[0];
    },
  };
}

const flat = (m) => (Array.isArray(m[0]) ? Float64Array.from(m.flat()) : Float64Array.from(m));

// ------------------------------------------------------------------- JSON
export function fromJSON(obj) {
  if (obj && obj.format === 'fold-confinement-model/1') obj = obj.model;
  // shape A: { layers: [ { W: [[..]], b: [..], act } ] }
  if (obj && Array.isArray(obj.layers) && obj.layers[0] && (obj.layers[0].W || obj.layers[0].weights)) {
    const layers = obj.layers.map((L) => {
      const Wm = L.W || L.weights;
      const out = Array.isArray(Wm[0]) ? Wm.length : (L.b || L.bias || []).length;
      const inp = Array.isArray(Wm[0]) ? Wm[0].length : Wm.length / out;
      return { W: flat(Wm), b: Float64Array.from(L.b || L.bias || new Array(out).fill(0)), in: inp, out, act: String(L.act || L.activation || 'tanh').toLowerCase() };
    });
    return denseModel(layers, layers[0].in, `JSON dense ${layers.map((l) => l.in).concat(layers[layers.length - 1].out).join('-')}`);
  }
  // shape B: { sizes: [...], W: [ [[..]] , ... ], b: [ [..], ... ] }
  if (obj && Array.isArray(obj.sizes) && Array.isArray(obj.W)) {
    const layers = obj.W.map((Wm, i) => ({
      W: flat(Wm), b: Float64Array.from((obj.b || obj.biases || [])[i] || new Array(obj.sizes[i + 1]).fill(0)),
      in: obj.sizes[i], out: obj.sizes[i + 1],
      act: String((obj.acts || obj.activations || [])[i] || (i === obj.W.length - 1 ? 'identity' : 'tanh')).toLowerCase(),
    }));
    return denseModel(layers, obj.sizes[0], `JSON dense ${obj.sizes.join('-')}`);
  }
  // shape C: a bare array of weight matrices
  if (Array.isArray(obj) && Array.isArray(obj[0]) && Array.isArray(obj[0][0])) {
    const layers = obj.map((Wm, i) => ({ W: flat(Wm), b: null, in: Wm[0].length, out: Wm.length, act: i === obj.length - 1 ? 'identity' : 'tanh' }));
    return denseModel(layers, layers[0].in, `JSON weight matrices ${layers.map((l) => l.in).concat(1).join('-')}`);
  }
  throw new Error('JSON model not recognised. Expected {layers:[{W,b,act}]}, {sizes,W,b}, or an array of weight matrices.');
}

// ------------------------------------------------------------------- ONNX
// A real, small protobuf reader. ONNX ModelProto field 7 = graph; GraphProto
// field 1 = node, 5 = initializer; TensorProto 1 = dims, 2 = data_type,
// 8 = name, 9 = raw_data, 4 = float_data; NodeProto 1 = input, 2 = output,
// 4 = op_type, 5 = attribute.
function pbScan(buf, start, end, onField) {
  let i = start;
  while (i < end) {
    let k = 0, shift = 0, b;
    do { b = buf[i++]; k |= (b & 0x7f) << shift; shift += 7; } while (b & 0x80);
    const field = k >>> 3, wire = k & 7;
    if (wire === 0) { let v = 0n, s = 0n, c; do { c = buf[i++]; v |= BigInt(c & 0x7f) << s; s += 7n; } while (c & 0x80); onField(field, 'varint', v); }
    else if (wire === 1) { onField(field, 'f64', i); i += 8; }
    else if (wire === 2) { let len = 0, sh = 0, c; do { c = buf[i++]; len |= (c & 0x7f) << sh; sh += 7; } while (c & 0x80); onField(field, 'bytes', [i, i + len]); i += len; }
    else if (wire === 5) { onField(field, 'f32', i); i += 4; }
    else throw new Error('onnx: unsupported wire type ' + wire);
  }
}
const pbStr = (buf, [a, b]) => new TextDecoder().decode(buf.subarray(a, b));

export function fromONNX(bytes) {
  const buf = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  let graph = null;
  pbScan(buf, 0, buf.length, (f, t, v) => { if (f === 7 && t === 'bytes') graph = v; });
  if (!graph) throw new Error('onnx: no graph found (field 7 of ModelProto)');
  const inits = new Map(), nodes = [];
  pbScan(buf, graph[0], graph[1], (f, t, v) => {
    if (f === 5 && t === 'bytes') {                      // initializer
      let dims = [], dtype = 0, name = '', raw = null, fdata = null;
      pbScan(buf, v[0], v[1], (g, gt, gv) => {
        if (g === 1 && gt === 'varint') dims.push(Number(gv));
        else if (g === 1 && gt === 'bytes') { for (let i = gv[0]; i < gv[1];) { let x = 0, s = 0, c; do { c = buf[i++]; x |= (c & 0x7f) << s; s += 7; } while (c & 0x80); dims.push(x); } }
        else if (g === 2 && gt === 'varint') dtype = Number(gv);
        else if (g === 8 && gt === 'bytes') name = pbStr(buf, gv);
        else if (g === 9 && gt === 'bytes') raw = gv;
        else if (g === 4 && gt === 'bytes') fdata = gv;
      });
      let data = null;
      if (raw) {
        const n = (raw[1] - raw[0]) / (dtype === 11 ? 8 : 4);
        data = new Float64Array(n);
        const dv = new DataView(buf.buffer, buf.byteOffset + raw[0], raw[1] - raw[0]);
        for (let i = 0; i < n; i++) data[i] = dtype === 11 ? dv.getFloat64(i * 8, true) : dv.getFloat32(i * 4, true);
      } else if (fdata) {
        const n = (fdata[1] - fdata[0]) / 4;
        data = new Float64Array(n);
        const dv = new DataView(buf.buffer, buf.byteOffset + fdata[0], fdata[1] - fdata[0]);
        for (let i = 0; i < n; i++) data[i] = dv.getFloat32(i * 4, true);
      }
      if (name && data) inits.set(name, { dims, data });
    } else if (f === 1 && t === 'bytes') {               // node
      const n = { in: [], op: '', attrs: {} };
      pbScan(buf, v[0], v[1], (g, gt, gv) => {
        if (g === 1 && gt === 'bytes') n.in.push(pbStr(buf, gv));
        else if (g === 2 && gt === 'bytes') { /* the output name: this reader walks the nodes in order and never resolves names */ }
        else if (g === 4 && gt === 'bytes') n.op = pbStr(buf, gv);
        else if (g === 5 && gt === 'bytes') {            // attribute: 1=name, 2=f, 3=i
          let an = '', af = null, ai = null;
          pbScan(buf, gv[0], gv[1], (h, ht, hv) => {
            if (h === 1 && ht === 'bytes') an = pbStr(buf, hv);
            else if (h === 2 && ht === 'f32') af = new DataView(buf.buffer, buf.byteOffset + hv, 4).getFloat32(0, true);
            else if (h === 3 && ht === 'varint') ai = Number(hv);
          });
          if (an) n.attrs[an] = af !== null ? af : ai;
        }
      });
      nodes.push(n);
    }
  });

  // walk the graph, folding MatMul+Add and Gemm into dense layers
  const layers = [];
  let pendingAct = null;
  const matOf = (name) => inits.get(name);
  for (const n of nodes) {
    const op = n.op;
    if (op === 'Gemm' || op === 'MatMul') {
      const w = matOf(n.in[1]) || matOf(n.in[0]);
      if (!w || w.dims.length !== 2) throw new Error(`onnx: ${op} without a 2-D weight initializer`);
      const transB = op === 'Gemm' ? (n.attrs.transB ? 1 : 0) : 0;
      let out, inp, W;
      if (transB) { out = w.dims[0]; inp = w.dims[1]; W = w.data; }
      else {                                            // [in, out] -> [out, in]
        inp = w.dims[0]; out = w.dims[1]; W = new Float64Array(out * inp);
        for (let i = 0; i < inp; i++) for (let j = 0; j < out; j++) W[j * inp + i] = w.data[i * out + j];
      }
      let b = null;
      if (op === 'Gemm' && n.in[2] && matOf(n.in[2])) b = matOf(n.in[2]).data;
      layers.push({ W, b, in: inp, out, act: 'identity' });
    } else if (op === 'Add' && layers.length) {
      const bi = n.in.map(matOf).find(Boolean);
      if (bi && !layers[layers.length - 1].b) layers[layers.length - 1].b = bi.data;
    } else if (['Tanh', 'Relu', 'Sigmoid', 'LeakyRelu'].includes(op)) {
      if (!layers.length) throw new Error(`onnx: a ${op} before any dense layer — this reader walks an exported dense network in order and has nothing to apply it to`);
      layers[layers.length - 1].act = op.toLowerCase();
      if (op === 'LeakyRelu' && typeof n.attrs.alpha === 'number') layers[layers.length - 1].alpha = n.attrs.alpha;
    } else if (['Identity', 'Reshape', 'Flatten', 'Cast', 'Squeeze', 'Unsqueeze'].includes(op)) {
      /* shape-only: this reader works on the layer list, so there is nothing to carry */
    } else {
      throw new Error(`onnx: op "${op}" is not in the supported set (Gemm, MatMul, Add, Tanh, Relu, Sigmoid, LeakyRelu, Identity, Reshape, Flatten). This reader handles exported dense networks; it does not pretend to handle every graph.`);
    }
  }
  if (!layers.length) throw new Error('onnx: no dense layers found');
  if (layers[layers.length - 1].out !== 1) throw new Error(`onnx: the graph has ${layers[layers.length - 1].out} outputs; this attack measures a single scalar output. Export one output, or pick a column.`);
  return denseModel(layers, layers[0].in, `ONNX dense ${layers.map((l) => l.in).concat(1).join('-')} (${nodes.length} graph nodes)`);
}

// -------------------------------------------------------------- query log
/** CSV or JSONL: the last column is the output, the rest are inputs. */
export function fromQueryLog(text) {
  const lines = text.split(/\r?\n/).filter((l) => l.trim().length);
  if (!lines.length) throw new Error('query log is empty');
  let rows = [];
  if (lines[0].trim().startsWith('{') || lines[0].trim().startsWith('[')) {
    for (const l of lines) {
      const o = JSON.parse(l);
      if (Array.isArray(o)) rows.push(o.map(Number));
      else if (Array.isArray(o.input ?? o.x)) rows.push([...(o.input ?? o.x).map(Number), Number(o.output ?? o.y)]);
      else rows.push(Object.values(o).map(Number));
    }
  } else {
    const head = lines[0].split(/[,;\t]/);
    const hasHeader = head.some((h) => Number.isNaN(Number(h.trim())) && h.trim() !== '');
    for (const l of lines.slice(hasHeader ? 1 : 0)) {
      const p = l.split(/[,;\t]/).map((s) => Number(s.trim()));
      if (p.every((v) => Number.isFinite(v))) rows.push(p);
    }
  }
  rows = rows.filter((r) => r.length >= 2 && r.every(Number.isFinite));
  if (rows.length < 200) throw new Error(`query log has only ${rows.length} usable rows; the attack needs at least 200 to mean anything`);
  const din = rows[0].length - 1;
  if (!rows.every((r) => r.length === din + 1)) throw new Error('query log rows differ in width');
  const X = new Float64Array(rows.length * din), Y = new Float64Array(rows.length);
  rows.forEach((r, i) => { for (let d = 0; d < din; d++) X[i * din + d] = r[d]; Y[i] = r[din]; });
  return { kind: 'querylog', din, detail: `query log, ${rows.length} rows, ${din} inputs -> 1 output`, params: null, X, Y, n: rows.length };
}

// --------------------------------------------------------- the front door
export function loadModel(name, data) {
  const lower = String(name || '').toLowerCase();
  if (lower.endsWith('.onnx') || (data instanceof Uint8Array && data[0] === 0x08)) {
    return fromONNX(data instanceof Uint8Array ? data : new Uint8Array(data));
  }
  const text = typeof data === 'string' ? data : new TextDecoder().decode(data);
  if (lower.endsWith('.csv') || lower.endsWith('.tsv') || lower.endsWith('.jsonl')) return fromQueryLog(text);
  const t = text.trimStart();
  if (t.startsWith('{') || t.startsWith('[')) {
    try { return fromJSON(JSON.parse(text)); }
    catch (e) { try { return fromQueryLog(text); } catch { throw e; } }
  }
  return fromQueryLog(text);
}
