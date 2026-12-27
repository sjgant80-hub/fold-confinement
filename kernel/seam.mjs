// THE RECEIPT — a seam/1 record, to the contract published at
// https://sjgant80-hub.github.io/assertion-store/seam/CONTRACT.md
// Six fields exactly: claim {s,p,o}, provenance, check_method, status,
// confidence, sha256. The hash covers what is claimed and where from, never
// its status, so changing a status never changes which claim it is.
//
// Works in node and in the browser: SubtleCrypto where there is one, a small
// pure-JS SHA-256 otherwise, and the two are checked against each other by
// test/seam.test.mjs so nothing silently differs between page and CI.

const norm = (s) => String(s).trim().replace(/\s+/g, ' ').toLowerCase();

/** The identity JSON, keys in the contract's order, no spaces. */
export function identityJSON(claim, provenance, check_method) {
  return JSON.stringify({
    s: norm(claim.s), p: norm(claim.p), o: norm(claim.o),
    provenance: String(provenance).trim(), check_method: String(check_method).trim(),
  });
}

// ---- pure JS SHA-256 (works everywhere, used as the reference) -------------
const K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2]);

export function sha256Hex(input) {
  const bytes = typeof input === 'string' ? new TextEncoder().encode(input) : new Uint8Array(input);
  const l = bytes.length, bitLen = l * 8;
  const withPad = new Uint8Array((((l + 8) >> 6) + 1) << 6);
  withPad.set(bytes); withPad[l] = 0x80;
  const dv = new DataView(withPad.buffer);
  dv.setUint32(withPad.length - 4, bitLen >>> 0, false);
  dv.setUint32(withPad.length - 8, Math.floor(bitLen / 4294967296), false);
  const H = new Uint32Array([0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]);
  const w = new Uint32Array(64);
  for (let i = 0; i < withPad.length; i += 64) {
    for (let t = 0; t < 16; t++) w[t] = dv.getUint32(i + t * 4, false);
    for (let t = 16; t < 64; t++) {
      const a = w[t - 15], b = w[t - 2];
      const s0 = ((a >>> 7) | (a << 25)) ^ ((a >>> 18) | (a << 14)) ^ (a >>> 3);
      const s1 = ((b >>> 17) | (b << 15)) ^ ((b >>> 19) | (b << 13)) ^ (b >>> 10);
      w[t] = (w[t - 16] + s0 + w[t - 7] + s1) >>> 0;
    }
    let [a, b, c, d, e, f, g, h] = H;
    for (let t = 0; t < 64; t++) {
      const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
      const ch = (e & f) ^ (~e & g);
      const t1 = (h + S1 + ch + K[t] + w[t]) >>> 0;
      const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
      const mj = (a & b) ^ (a & c) ^ (b & c);
      const t2 = (S0 + mj) >>> 0;
      h = g; g = f; f = e; e = (d + t1) >>> 0; d = c; c = b; b = a; a = (t1 + t2) >>> 0;
    }
    H[0] = (H[0] + a) >>> 0; H[1] = (H[1] + b) >>> 0; H[2] = (H[2] + c) >>> 0; H[3] = (H[3] + d) >>> 0;
    H[4] = (H[4] + e) >>> 0; H[5] = (H[5] + f) >>> 0; H[6] = (H[6] + g) >>> 0; H[7] = (H[7] + h) >>> 0;
  }
  return [...H].map((x) => x.toString(16).padStart(8, '0')).join('');
}

/** Canonical JSON: keys sorted at every depth, no spaces, JS number formatting. */
export function canonical(v) {
  if (v === null || typeof v === 'number' || typeof v === 'boolean') return JSON.stringify(v);
  if (typeof v === 'string') return JSON.stringify(v);
  if (Array.isArray(v)) return '[' + v.map(canonical).join(',') + ']';
  const keys = Object.keys(v).filter((k) => v[k] !== undefined).sort();
  return '{' + keys.map((k) => JSON.stringify(k) + ':' + canonical(v[k])).join(',') + '}';
}

/** Build one seam/1 record. status is always `provisional` on the wire. */
export function buildRecord({ s, p, o, provenance, check_method, confidence = 0 }) {
  const sha256 = sha256Hex(identityJSON({ s, p, o }, provenance, check_method));
  return {
    check_method: String(check_method).trim(),
    claim: { s: String(s).trim(), p: String(p).trim(), o: String(o).trim() },
    confidence,
    provenance: String(provenance).trim(),
    sha256,
    status: 'provisional',
  };
}

// The wire envelope is canonical JSON — keys sorted at every depth, as the
// contract's own vector is (claim comes out o, p, s; record before v).
export const envelope = (record) => canonical({ record, v: 'seam/1' });

/**
 * The exportable confinement receipt: the seam/1 record plus the full run it
 * attests, so a third party reproduces the numbers from the seed alone.
 */
export function buildReceipt({ subject, result, prereg, seed, thresholds, arsenal, extra = {} }) {
  const record = buildRecord({
    s: subject,
    p: 'confinement score under the sealed extraction arsenal',
    o: `${result.score} / 100 — ${result.reading}`,
    provenance: `fold-confinement round 3, pre-registration sha256 ${prereg}, seed ${seed}`,
    check_method: 'rerun node src/round3-all.mjs && node src/merge.mjs from the seed; every number is deterministic',
  });
  const body = {
    v: 'fold-confinement-receipt/1',
    record,
    subject,
    seed,
    prereg_sha256: prereg,
    thresholds,
    arsenal,
    score: result.score,
    reading: result.reading,
    components: result.components,
    credits: [
      'Powered by the Konomi architecture, created by Thomas Frumkin.',
      'DSI (Distributed Synthetic Intelligence) and GEP by Gary W. Floyd, Lumiea Systems Research Division — ThunderStruck Service LLC.',
    ],
    ...extra,
  };
  body.receipt_sha256 = sha256Hex(canonical(body));
  return body;
}
