// The attack, off the main thread. It imports the kernel files themselves —
// the same bytes the gate mutates and CI runs — so the live logic is the gated
// logic. No network call, no upload: the file's bytes arrive by postMessage
// from the tab that read them.
import { loadModel } from '../kernel/load.mjs';
import { probe } from '../kernel/probe.mjs';

self.onmessage = async (ev) => {
  const { name, data, budget, range } = ev.data || {};
  try {
    const model = loadModel(name, data);
    self.postMessage({ type: 'loaded', kind: model.kind, din: model.din, detail: model.detail, params: model.params ?? null });
    const out = await probe({
      model, budget, range,
      yieldEvery: false,
      onProgress: (p) => self.postMessage({ type: 'progress', ...p }),
    });
    // a worker cannot post typed-array-backed closures: send only what the page shows
    self.postMessage({
      type: 'done',
      score: out.score, reading: out.reading, components: out.components,
      rows: out.rows, controlRows: out.controlRows,
      best: { id: out.best.id, train: out.best.train },
      bestControl: { id: out.bestControl.id, train: out.bestControl.train },
      roughness: out.roughness, budget: out.budget, din: out.din, isLog: out.isLog,
      receipt: out.receipt,
    });
  } catch (e) {
    self.postMessage({ type: 'error', message: String(e && e.message ? e.message : e) });
  }
};
