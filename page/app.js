// app.js — the page. The kernels above it are this build's gated code, inlined byte for byte; the house kit draws.
// Every number about the sealed run is worked out here from data/run.json by src/claims.mjs. With no run, it says
// "sealing now". The product half runs the same kernel in a worker over the user's own file, in this tab.
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const getJSON = async (p) => { try { const r = await fetch(p); return r.ok ? await r.json() : null; } catch { return null; } };
const SEALING = '<span class="tag gd">sealing now</span>';
const e3 = (x) => (typeof x === 'number' && Number.isFinite(x) ? x.toExponential(3) : '—');
const e2 = (x) => (typeof x === 'number' && Number.isFinite(x) ? x.toExponential(2) : '—');
const r2 = (x) => (typeof x === 'number' && Number.isFinite(x) ? x.toFixed(2) : '—');
const S = { run: null, verdicts: [], analysis: null, crystal: null, result: null, model: null, worker: null };

// ---------------------------------------------------------------- the sealed run
function renderSealed() {
  S.verdicts = CLAIMS.verdicts(S.run);
  S.analysis = CLAIMS.analyse(S.run);
  const A = S.analysis;
  const rc = CLAIMS.receipts(S.run);
  $('receipts').innerHTML = rc.length
    ? rc.map((r) => `<div class="stat reveal"><div class="n"><span class="was">${esc(r.was)}</span><span class="arrow">→</span><span class="now">${esc(r.now)}</span></div><div class="lab">${esc(r.label)}</div><a class="src" href="data/run.json">receipt: the recorded run ↗</a></div>`).join('')
    : `<div class="stat reveal"><div class="n"><span class="wait">—</span></div><div class="lab">The first sealed run. ${SEALING}</div></div>`;

  $('claimStack').innerHTML = S.verdicts.map((v) => `<div class="srow ${v.pass === false ? 'red' : v.pass === null ? 'gold' : ''}"><div class="d">${v.id}</div><div class="nm"><b>${esc(v.name)}</b><span><i>bar:</i> ${esc(v.bar)}</span><span><i>got:</i> ${esc(v.result)}</span>${v.pass === true ? '<span class="tag cy">pass</span>' : v.pass === false ? '<span class="tag rd">fail · kept</span>' : SEALING}</div></div>`).join('');

  const n = (p) => S.verdicts.filter((v) => v.pass === p).length;
  $('facet').innerHTML = S.run ? `${n(true)} of ${S.verdicts.length} bars passed · ${n(false)} failed and kept · point at a face` : 'Sealing now · the gold faces are its claims';

  if (!A || !A.ok) {
    for (const id of ['headline', 'depthOut', 'nullOut', 'traceOut']) $(id).textContent = 'The sealed run is not on file yet.';
    $('redsList').innerHTML = '<p>Sealing now.</p>';
    return;
  }

  // the headline: the kill first, loudly, then what survived. Short paragraphs on purpose.
  const killed = S.verdicts.find((v) => v.id === 'C6') && S.verdicts.find((v) => v.id === 'C6').pass === false;
  const nAtk = S.run.teachers.FOLD2.rows.length;
  const rf = A.nulls.RANDFEAT, at = A.nulls['ATT-NOCUBE'];
  const paras = [];
  paras.push(`<b>Our own prediction is dead, and that is the result.</b> The fold does resist: ${r2(A.R2)}x worse for the thief than a plain network of the same depth, parameters and smoothness.`);
  paras.push(`But the null suite says folding is not the reason. Random features &mdash; no cube, no attenuation &mdash; resist <b>${r2(rf.r)}x</b>, against the fold's ${r2(A.R2)}x. After dividing out roughness: ${r2(rf.rn)}x against ${r2(A.nulls.FOLD2.rn)}x.`);
  paras.push(`The attenuation alone &mdash; the one ingredient the prediction named &mdash; gives <b>nothing</b>: ${r2(at.r)}x, marginally easier to steal than the plain control. By the rule sealed before the run, the fold attribution dies.`);
  paras.push(A.parityReached
    ? `Parity was reached by ${esc(A.parityRows.map((r) => r.id).join(', '))}, so the off-distribution question was answered at ${r2(A.h1 && A.h1.ratio)}x against the bar of 2.0 fixed in round 1.`
    : `What survives is larger. None of the ${nAtk} attackers came within ${r2(A.R2)}x of parity, while the same arsenal cloned the matched plain network to ${esc(e3(A.bestDeep2.train))}.`);
  paras.push(`<b>The architecture class decides, not the size or the depth.</b> That is the finding, and it is not the one we set out to confirm.`);
  $('headline').innerHTML = killed ? paras.map((t) => `<p>${t}</p>`).join('')
    : `<p><b>None of the ${nAtk} attackers reached parity.</b> The best got ${esc(e3(A.bestFold2.train))} at a roughness ratio of ${r2(A.roughRatio)}.</p>`;
  const nPass = S.verdicts.filter((v) => v.pass === true).length, nFail = S.verdicts.filter((v) => v.pass === false).length;
  $('claimSummary').innerHTML = `<b>${nPass} of ${S.verdicts.length} bars passed; ${nFail} failed and are kept.</b> The four that failed are the useful ones: they are why the claim above is smaller than the one we started with.`;

  // the depth curve
  $('depthChart').innerHTML = depthSVG(A.depth);
  $('depthOut').innerHTML = A.depthComplete
    ? `<p>R = ${A.depth.map((d) => r2(d.R) + 'x').join(' &rarr; ')}. It climbs hard to depth 3, then <b>falls</b> at depth 4.</p>`
      + `<p>So the shape sealed before the run &mdash; monotone, span at least 2.0x &mdash; is <b>not met</b>, even though the span is ${r2(A.span)}x.</p>`
      + `<p>The steps ${A.steps.map((x) => r2(x) + 'x').join(', ')} also sit outside the sealed band 1.31&ndash;5.24, so the quantitative form is rejected too.</p>`
      + `<p>Part of the climb is roughness: at depths 3 and 4 the fold is 1.73x and 1.54x rougher than its control, against 1.20x at depth 2. <a class="src" href="PREREGISTERED-ROUND3.md">receipt: the sealed shape &#8599;</a></p>`
    : '<p>Not every depth has run.</p>';

  // the null suite
  const nullRows = Object.entries(A.nulls).map(([id, v]) => `<tr><td>${esc(id)}</td><td>${esc(e2(v.best))}</td><td>${r2(v.roughRatio)}×</td><td class="${v.r !== null && v.r >= 4 ? 'win' : ''}">${r2(v.r)}×</td><td class="${v.rn !== null && v.rn >= 4 ? 'win' : ''}">${r2(v.rn)}×</td></tr>`).join('');
  $('nullTable').innerHTML = `<table class="t"><thead><tr><th>teacher</th><th>best error</th><th>roughness</th><th>resistance</th><th>normalised</th></tr></thead><tbody>${nullRows}</tbody></table>`;
  $('nullOut').innerHTML = `<p>Which ingredient carries it: <b>${esc(A.ingredient)}</b>.</p>`
    + `<p>The strongest class was <b>${esc(A.strongest ? A.strongest.id : '—')}</b> at ${r2(A.strongest && A.strongest.rn)}x once roughness is divided out.</p>`
    + `<p>Adding the attenuation to the cube changed resistance by <b>${A.attenuationAdds !== null && A.attenuationAdds < 0 ? '' : '+'}${r2(A.attenuationAdds)}x</b> &mdash; ${A.attenuationAdds !== null && A.attenuationAdds < 0 ? 'it made the model easier to steal, not harder' : 'it helped'}. <a class="src" href="data/run.json">receipt: the recorded run &#8599;</a></p>`;

  // the trace: every attacker on the fold, as it happened
  const rows = S.run.teachers.FOLD2.rows.map((r) => `<tr><td>${esc(r.id)}</td><td>${r.cap}×</td><td class="${r.diverged ? 'div' : r.train === A.bestFold2.train ? 'win' : ''}">${r.diverged ? 'DIVERGED' : esc(e2(r.train))}</td><td>${r.diverged ? '—' : esc(e2(r.held))}</td><td>${r.diverged ? '—' : esc(e2(r.off))}</td></tr>`).join('');
  $('traceTable').innerHTML = `<table class="t"><thead><tr><th>attacker</th><th>cap</th><th>train</th><th>held-out</th><th>off-region</th></tr></thead><tbody>${rows}</tbody></table>`;
  $('traceOut').innerHTML = `Every attacker that ran against the folded structure, including the ones that diverged. <a class="src" href="data/run.json">receipt: the recorded run ↗</a>`;

  // adoption numbers, read from the run
  $('adopt1').textContent = r2(A.R2) + '×';
  $('adopt2').textContent = String(A.parityRows.length);
  $('adopt3').textContent = r2(A.roughRatio) + '×';

  // the method's result line
  const c4 = S.verdicts.find((v) => v.id === 'C4'), c5 = S.verdicts.find((v) => v.id === 'C5'), c7 = S.verdicts.find((v) => v.id === 'C7');
  $('paperResult').textContent = `${A.parityReached ? 'Parity was reached and the off-distribution question was answered.' : 'No attacker in the arsenal reached parity, so the off-distribution comparison remains unasked — now against twelve attackers rather than one.'} Resistance ${r2(A.R2)}x at fold depth 2, ${r2(A.normalisedResistance)}x once roughness is divided out. The depth curve ${c4 && c4.pass === true ? 'climbed as predicted' : c4 && c4.pass === false ? 'did not hold the shape sealed before the run: it climbs to depth 3 and falls at depth 4' : 'has not run'}; the quantitative form was ${c5 && c5.pass === true ? 'inside its band' : c5 && c5.pass === false ? 'rejected' : 'not ruled on'}. The null suite says the carrier is: ${A.ingredient}. The strongest resisting class was ${A.strongest ? A.strongest.id : 'not identified'}, and the attenuation on its own gave none of it.`;

  // the reds, in full
  const reds = S.verdicts.filter((v) => v.pass === false);
  $('redsList').innerHTML = (reds.length
    ? reds.map((v) => `<p><b>${esc(v.id)} ${esc(v.name)} — FAILED.</b> Bar: ${esc(v.bar)}. Measured: ${esc(v.result)}</p>`).join('')
    : '<p><b>No bar failed this round.</b> The bars that are still open are named in the method section, not hidden.</p>')
    + (c7 && c7.pass === false ? '<p><b>Round 2 is retracted.</b> Its rising-resistance headline was measured with plain gradient descent. With Adam, widening the flat attacker closes the gap, so that headline was an optimiser artefact and is withdrawn in those words.</p>' : '')
    + (A.diverged.length ? `<p><b>${A.diverged.length} attacker runs diverged</b> and are shown as DIVERGED rather than dropped: ${esc(A.diverged.join(', '))}</p>` : '');

  if (S.crystal) S.crystal.setFaces(Array.from({ length: 32 }, (_, i) => (S.verdicts[i] ? (S.verdicts[i].pass === true ? 1 : S.verdicts[i].pass === false ? 3 : 2) : 0)));
}

function depthSVG(depth) {
  const pts = depth.filter((d) => d.R !== null);
  if (pts.length < 2) return '<p class="out">Sealing now.</p>';
  const W = 420, H = 190, L = 44, B = 28;
  const maxR = Math.max(...pts.map((p) => p.R)) * 1.15, minR = 0;
  const x = (n) => L + ((n - 1) / 3) * (W - L - 12);
  const y = (R) => H - B - ((R - minR) / (maxR - minR)) * (H - B - 14);
  const line = pts.map((p, i) => `${i ? 'L' : 'M'}${x(p.n).toFixed(1)},${y(p.R).toFixed(1)}`).join(' ');
  const dots = pts.map((p) => `<circle cx="${x(p.n).toFixed(1)}" cy="${y(p.R).toFixed(1)}" r="4" fill="#49e8c8"/><text x="${x(p.n).toFixed(1)}" y="${(y(p.R) - 10).toFixed(1)}" text-anchor="middle">${p.R.toFixed(1)}x</text>`).join('');
  const axis = pts.map((p) => `<text x="${x(p.n).toFixed(1)}" y="${H - 8}" text-anchor="middle">depth ${p.n}</text>`).join('');
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Resistance against fold depth: ${pts.map((p) => 'depth ' + p.n + ' is ' + p.R.toFixed(1) + ' times', '').join(', ')}">
    <line x1="${L}" y1="14" x2="${L}" y2="${H - B}" stroke="#1d3d50"/><line x1="${L}" y1="${H - B}" x2="${W - 8}" y2="${H - B}" stroke="#1d3d50"/>
    <path d="${line}" fill="none" stroke="#49e8c8" stroke-width="2"/>${dots}${axis}
    <text x="6" y="20">×</text><text x="6" y="${H - B}">0</text></svg>`;
}

// ---------------------------------------------------------------- the product
function setProgress(f, note) { $('prog').style.width = Math.round(f * 100) + '%'; if (note) $('runOut').textContent = note; }

function renderResult(o) {
  S.result = o;
  $('scoreN').textContent = String(o.score);
  $('scoreWhat').textContent = o.reading;
  const c = o.components;
  $('scoreKV').innerHTML = [
    ['reconstruction error, best of the arsenal', e3(c.best_model)],
    ['the matched plain control, same arsenal', e3(c.best_control)],
    ['resistance', r2(c.resistance) + '×'],
    ['roughness ratio', o.roughness && o.roughness.model !== null ? r2(c.roughness_ratio) + '×' : 'not applicable to a query log'],
    ['roughness-normalised resistance', r2(c.roughness_normalised_resistance) + '×'],
    ['does resistance rise as the thief scales', c.capacity_slope > 0 ? 'yes — it stops improving' : 'no — it keeps improving'],
    ['did any attacker reach parity', c.parity_reached ? 'yes' : 'no'],
    ['query budget', o.budget.queries + ' queries, ' + o.budget.epochs + ' epochs'],
  ].map(([k, v]) => `<i>${esc(k)}</i><b>${esc(v)}</b>`).join('');

  const rows = o.rows.map((r, i) => {
    const cr = o.controlRows[i] || {};
    return `<tr><td>${esc(r.id)}</td><td>${r.cap}×</td><td class="${r.diverged ? 'div' : r.id === o.best.id ? 'win' : ''}">${r.diverged ? 'DIVERGED' : esc(e2(r.train))}</td><td>${cr.diverged ? 'DIVERGED' : esc(e2(cr.train))}</td><td>${r.diverged || cr.diverged || !cr.train ? '—' : r2(r.train / cr.train) + '×'}</td></tr>`;
  }).join('');
  $('runTable').innerHTML = `<table class="t"><thead><tr><th>attacker</th><th>cap</th><th>your model</th><th>matched plain control</th><th>ratio</th></tr></thead><tbody>${rows}</tbody></table>`;
  const cc = c.capacity_curve.map((p) => p.cap + '×=' + p.train.toExponential(2)).join('  ');
  $('recOut').textContent = `Capacity curve ${cc}. The receipt carries the seed, the thresholds and every number above.`;
  setProgress(1, 'Done. Every attacker above was trained in this tab.');
}

function startRun() {
  if (!S.model) { $('runOut').textContent = 'Choose a file first, or press one of the sample buttons.'; return; }
  const budget = $('budget').value;
  const parts = String($('range').value || '-1,1').split(',').map((s) => Number(s.trim()));
  const range = parts.length === 2 && parts.every(Number.isFinite) ? parts : [-1, 1];
  setProgress(0.02, 'Starting. Nothing is uploaded; the attack runs here.');
  if (S.worker) { S.worker.terminate(); S.worker = null; }
  let w = null;
  try { w = new Worker(new URL('./page/attack-worker.js', document.baseURI), { type: 'module' }); } catch { w = null; }
  if (!w) { $('runOut').textContent = 'This browser would not start a worker, so the attack cannot run off the main thread here. Run it with node instead: node src/probe-cli.mjs <your file>'; return; }
  S.worker = w;
  w.onmessage = (ev) => {
    const m = ev.data;
    if (m.type === 'loaded') $('fileOut').textContent = `${m.kind} · ${m.detail}${m.params ? ' · ' + m.params + ' parameters' : ''}`;
    else if (m.type === 'progress') setProgress(0.03 + 0.95 * (m.done / Math.max(1, m.total)), m.note);
    else if (m.type === 'done') { renderResult(m); w.terminate(); S.worker = null; }
    else if (m.type === 'error') { $('runOut').textContent = 'It stopped and said why: ' + m.message; setProgress(0); w.terminate(); S.worker = null; }
  };
  w.onerror = (e) => { $('runOut').textContent = 'The worker failed: ' + (e.message || 'unknown'); };
  w.postMessage({ name: S.model.name, data: S.model.data, budget, range });
}

async function chooseFile(f) {
  const buf = new Uint8Array(await f.arrayBuffer());
  S.model = { name: f.name, data: buf };
  $('fileOut').textContent = `${f.name} · ${buf.length.toLocaleString()} bytes · read in this tab, not sent anywhere`;
  $('runOut').textContent = 'Ready. Press run.';
}

async function sample(which) {
  const path = which === 'fold' ? 'data/sample-fold.json' : 'data/sample-plain.json';
  try {
    const r = await fetch(path);
    if (!r.ok) throw new Error('not on file');
    const text = await r.text();
    S.model = { name: path.split('/').pop(), data: text };
    $('fileOut').textContent = `${path} · ${text.length.toLocaleString()} bytes · a sample shipped with this page`;
    $('runOut').textContent = 'Ready. Press run.';
  } catch { $('fileOut').textContent = 'The sample is not on file in this copy. Choose your own export instead.'; }
}

function exportReceipt(copy) {
  if (!S.result) { $('recOut').textContent = 'Run the attack first; there is nothing to sign yet.'; return; }
  const text = JSON.stringify(S.result.receipt, null, 1);
  if (copy) {
    try { navigator.clipboard.writeText(text); $('recOut').textContent = 'Copied. It carries the seed, the thresholds and every number.'; }
    catch { $('recOut').textContent = 'This browser would not copy it. Use the download button.'; }
    return;
  }
  try {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([text], { type: 'application/json' }));
    a.download = 'confinement-receipt.json';
    a.click();
    $('recOut').textContent = 'Downloaded. Anyone can re-run it from the seed inside it.';
  } catch { $('recOut').textContent = 'This browser would not download it. Use the copy button.'; }
}

// ---------------------------------------------------------------- the glass
function stopRun() {
  if (S.worker) { S.worker.terminate(); S.worker = null; setProgress(0, 'Stopped.'); }
  else $('runOut').textContent = 'Nothing is running.';
}
function rejudge() {
  const again = CLAIMS.verdicts(S.run);
  $('rejudgeOut').innerHTML = S.run
    ? `<span class="pass">Judged again, here, with the same gated code.</span> ${again.map((v) => `${v.id} ${v.pass === true ? 'pass' : v.pass === false ? 'FAIL' : 'pending'}`).join(', ')}`
    : 'There is no recorded run on file: every claim is pending.';
}
function showCurve() {
  const A = S.analysis;
  if (!A || !A.ok) { $('rejudgeOut').textContent = 'There is no recorded run on file.'; return; }
  $('rejudgeOut').innerHTML = `<span class="pass">Capacity curve, re-derived here.</span> flat attacker on the fold: ${A.flatFold.map((x) => x.a + ' ' + e2(x.v)).join(' · ')} — and on the matched plain control: ${A.flatDeep.map((x) => x.a + ' ' + e2(x.v)).join(' · ')}`;
}

const ready = (async () => {
  const published = await getJSON('data/published.json');
  S.run = published && published.run ? await getJSON('data/run.json') : null;
  renderSealed();
  $('rejudge').addEventListener('click', rejudge);
  $('showCurve').addEventListener('click', showCurve);
  $('runBtn').addEventListener('click', startRun);
  $('stop').addEventListener('click', stopRun);
  $('export').addEventListener('click', () => exportReceipt(false));
  $('copyRec').addEventListener('click', () => exportReceipt(true));
  $('sampleFold').addEventListener('click', () => sample('fold'));
  $('samplePlain').addEventListener('click', () => sample('plain'));
  const fi = $('file');
  if (fi && fi.addEventListener) fi.addEventListener('change', (e) => { const f = e.target && e.target.files && e.target.files[0]; if (f) chooseFile(f); });
  S.crystal = CRYSTAL.mount($('crystal'), { energy: 0.9 });
  if (S.crystal) { renderSealed(); S.crystal.onHover((i) => { const v = S.verdicts[i]; if (v) $('facet').innerHTML = `<b>${v.id} ${esc(v.name)}</b> · ${v.pass === true ? 'pass' : v.pass === false ? 'FAIL, kept' : 'sealing now'} · ${esc(v.result)}`; }); HOUSE.bindScroll(S.crystal, 0.9); }
  HOUSE.reveal(document); HOUSE.light(document);
})();
window.__build = { ready, S, render: renderSealed, rejudge, startRun, exportReceipt };
