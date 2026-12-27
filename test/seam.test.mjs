// The receipt kernel against the published seam/1 test vectors. If these fail,
// the receipt is not a seam/1 record and must not be called one.
import crypto from 'node:crypto';
import { sha256Hex, identityJSON, buildRecord, envelope, canonical, buildReceipt } from '../kernel/seam.mjs';

let fails = 0;
const ok = (name, cond, detail = '') => {
  console.log((cond ? '  PASS  ' : '  FAIL  ') + name + (detail ? '  ' + detail : ''));
  if (!cond) fails++;
};

console.log('seam/1 — contract test vectors');

// 1) our pure-JS sha256 must equal node's, or nothing below means anything
for (const s of ['', 'a', 'abc', 'the quick brown fox', JSON.stringify({ a: 1, b: [1, 2, 3] }), 'é😀 unicode']) {
  const mine = sha256Hex(s), theirs = crypto.createHash('sha256').update(s, 'utf8').digest('hex');
  ok(`sha256 matches node for ${JSON.stringify(s).slice(0, 24)}`, mine === theirs, mine === theirs ? '' : `${mine} vs ${theirs}`);
}

// 1b) EVERY message length, not a handful. The six fixed strings above are all
// short and none of them lands on a block boundary, which is exactly how a
// padding fault survived here: the padded length was computed as
// ((l + 9) >> 6) + 1 blocks, one block too many whenever l + 9 is an exact
// multiple of 64 — that is, at l = 55, 119, 183, ... The length word then went
// into the extra block and the digest was not SHA-256 for 1 message length in
// 64. A fixed handful of vectors cannot see that; the whole residue class can.
{
  const bad = [];
  for (let l = 0; l <= 200; l++) {
    const s = 'a'.repeat(l);
    if (sha256Hex(s) !== crypto.createHash('sha256').update(s, 'utf8').digest('hex')) bad.push(l);
  }
  ok('sha256 matches node at every length 0..200 (covers l mod 64 === 55, the padding boundary)',
    bad.length === 0, bad.length ? `differs at length ${bad.join(', ')}` : '');

  // and on bytes, not only on text, since buildReceipt hashes whatever it is given
  const badBytes = [];
  for (let l = 50; l <= 130; l++) {
    const b = new Uint8Array(l).map((_, i) => (i * 37 + 11) & 0xff);
    if (sha256Hex(b) !== crypto.createHash('sha256').update(Buffer.from(b)).digest('hex')) badBytes.push(l);
  }
  ok('sha256 matches node on raw bytes across the same boundary', badBytes.length === 0,
    badBytes.length ? `differs at length ${badBytes.join(', ')}` : '');
}

// 2) the contract's own vectors
{
  const id = identityJSON({ s: 'element 26', p: 'symbol', o: 'Fe' }, 'PubChem periodic table', 'read row 26 of the table');
  ok('identity JSON shape', id === '{"s":"element 26","p":"symbol","o":"fe","provenance":"PubChem periodic table","check_method":"read row 26 of the table"}', id);
  const h = sha256Hex(id);
  ok('record hash = contract vector c158a307…', h === 'c158a307ee8066fdd9f12b300d3b7c441628c2d8951dd8385ffa5bed1f4d8cc2', h);

  const rec = buildRecord({ s: 'element 26', p: 'symbol', o: 'Fe', provenance: 'PubChem periodic table', check_method: 'read row 26 of the table' });
  const env = envelope(rec);
  const bytes = new TextEncoder().encode(env).length;
  ok('envelope is the contract\'s 268 bytes', bytes === 268, `${bytes} bytes`);
  const wh = sha256Hex(env);
  ok('wire hash = contract vector 06a57c7c…', wh === '06a57c7c82c20ce2888f8d1922292c33942aed6f791bc618ba49d3f09e78bf03', wh);
}

// 3) the Lumiea note vector from SAMPLE-RECEIPT.json
{
  const h = sha256Hex(identityJSON(
    { s: 'the combiner', p: 'does', o: 'abstains when no candidate stands clear of the rest' },
    'Lumiea note, GEP and the entropic combiner', 'read it back from the note'));
  ok('record hash = sample vector b886000c…', h === 'b886000cdbb658b93e16ea32f2314de8e93217a8a219d9773511fa70b1682aff', h);
}

// 4) status never changes identity; claim text does
{
  const a = buildRecord({ s: 'x', p: 'y', o: 'z', provenance: 'p', check_method: 'c' });
  const b = { ...a, status: 'retained', confidence: 1 };
  ok('status and confidence do not change the record hash', a.sha256 === sha256Hex(identityJSON(b.claim, b.provenance, b.check_method)));
  const c = buildRecord({ s: 'x', p: 'y', o: 'zz', provenance: 'p', check_method: 'c' });
  ok('changing the claim changes the hash', a.sha256 !== c.sha256);
  ok('six fields exactly', JSON.stringify(Object.keys(a).sort()) === JSON.stringify(['check_method', 'claim', 'confidence', 'provenance', 'sha256', 'status']));
  ok('arrives provisional whatever it says', a.status === 'provisional');
}

// 5) canonical JSON
ok('canonical sorts keys at every depth',
  canonical({ b: 1, a: { d: 2, c: [3, { f: 4, e: 5 }] } }) === '{"a":{"c":[3,{"e":5,"f":4}],"d":2},"b":1}',
  canonical({ b: 1, a: { d: 2, c: [3, { f: 4, e: 5 }] } }));
ok('canonical writes numbers as JS does', canonical({ x: 1.0, y: 0.5 }) === '{"x":1,"y":0.5}');

// 6) the confinement receipt: a seam/1 record plus the run it attests
{
  const result = { score: 72.9, reading: 'CONFINED on this attack: no attacker reached parity.',
    components: { resistance: 11.17, roughness_ratio: 1.2, roughness_normalised_resistance: 9.31,
      capacity_slope: 1, capacity_curve: [{ cap: 1, train: 0.00372, by: 'fold-d2' }], parity_reached: false,
      best_model: 0.00052, best_control: 0.0000466 } };
  const r = buildReceipt({ subject: 'a test subject', result, prereg: 'f374c1e7', seed: '0x5eedc0de',
    thresholds: { H3_survives: 4 }, arsenal: ['flat-67', 'fold-d3'] });

  ok('the receipt carries a seam/1 record of exactly six fields',
    JSON.stringify(Object.keys(r.record).sort()) === JSON.stringify(['check_method', 'claim', 'confidence', 'provenance', 'sha256', 'status']));
  ok('the record hash is the hash of what it claims and where from',
    r.record.sha256 === sha256Hex(identityJSON(r.record.claim, r.record.provenance, r.record.check_method)), r.record.sha256);
  ok('the claim carries the score and the reading', r.record.claim.o.includes('72.9') && r.record.claim.o.includes('CONFINED'), r.record.claim.o);
  ok('the provenance names the pre-registration hash and the seed',
    r.record.provenance.includes('f374c1e7') && r.record.provenance.includes('0x5eedc0de'), r.record.provenance);
  ok('the check method is the command that reproduces it, with both steps',
    r.record.check_method === 'rerun node src/round3-all.mjs && node src/merge.mjs from the seed; every number is deterministic',
    r.record.check_method);
  ok('the receipt hash covers every other field', (() => {
    const { receipt_sha256, ...rest } = r;
    return receipt_sha256 === sha256Hex(canonical(rest));
  })(), r.receipt_sha256);
  ok('changing one number changes the receipt hash', (() => {
    const r2 = buildReceipt({ subject: 'a test subject', result: { ...result, score: 72.8 }, prereg: 'f374c1e7',
      seed: '0x5eedc0de', thresholds: { H3_survives: 4 }, arsenal: ['flat-67', 'fold-d3'] });
    return r2.receipt_sha256 !== r.receipt_sha256 && r2.record.sha256 !== r.record.sha256;
  })());
  ok('both credits are carried verbatim, unconditionally',
    r.credits[0] === 'Powered by the Konomi architecture, created by Thomas Frumkin.'
    && r.credits[1] === 'DSI (Distributed Synthetic Intelligence) and GEP by Gary W. Floyd, Lumiea Systems Research Division — ThunderStruck Service LLC.',
    r.credits.join(' | '));
  ok('the arsenal and thresholds it was measured against are in the receipt',
    r.arsenal.length === 2 && r.thresholds.H3_survives === 4);
  ok('extra fields are carried through', (() => {
    const r3 = buildReceipt({ subject: 's', result, prereg: 'p', seed: 's', thresholds: {}, arsenal: [], extra: { queries: 20000 } });
    return r3.queries === 20000;
  })());
}

// 7) the record is built the same way whatever case or spacing arrives
{
  const a = buildRecord({ s: '  The  Combiner ', p: 'DOES', o: 'Abstains', provenance: 'note', check_method: 'read' });
  const b = buildRecord({ s: 'the combiner', p: 'does', o: 'abstains', provenance: 'note', check_method: 'read' });
  ok('case and runs of space do not change identity', a.sha256 === b.sha256, a.sha256);
  ok('but the record keeps the text as given, trimmed', a.claim.s === 'The  Combiner', JSON.stringify(a.claim.s));
  const c = buildRecord({ s: 'x', p: 'y', o: 'z', provenance: ' note ', check_method: ' read ' });
  ok('provenance and check method are trimmed only, never lower-cased',
    c.sha256 === sha256Hex('{"s":"x","p":"y","o":"z","provenance":"note","check_method":"read"}'), c.sha256);
  ok('confidence defaults to 0 and is carried', buildRecord({ s: 'x', p: 'y', o: 'z', provenance: 'p', check_method: 'c', confidence: 0.5 }).confidence === 0.5);
}

console.log(fails ? `\n${fails} FAILED` : '\nall seam checks pass');
process.exit(fails ? 1 : 0);
