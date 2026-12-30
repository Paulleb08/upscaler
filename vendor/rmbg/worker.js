// Background removal: ISNet general-use (weights stored as int8), run by onnxruntime-web 1.22.0 on the CPU.
import * as ort from './ort.js';
const S = 1024, TOTAL = 57930577; // bytes of the three files below, for the progress bar
let session;
async function load() {
  let got = 0;
  const get = async f => {
    const r = await fetch(new URL(f, import.meta.url));
    if (!r.ok) throw new Error(`${f} : HTTP ${r.status}`);
    const chunks = [];
    for (const rd = r.body.getReader(); ;) {
      const { done, value } = await rd.read();
      if (done) break;
      chunks.push(value); got += value.length;
      postMessage({ progress: got / TOTAL });
    }
    return new Uint8Array(await new Blob(chunks).arrayBuffer());
  };
  const [wasm, a, b] = await Promise.all(['ort.wasm', 'model-0.wasm', 'model-1.wasm'].map(get));
  const model = new Uint8Array(a.length + b.length);
  model.set(a); model.set(b, a.length);
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmBinary = wasm;
  ort.env.wasm.wasmPaths = { mjs: new URL('ort-glue.js', import.meta.url).href };
  return ort.InferenceSession.create(model, { executionProviders: ['wasm'] });
}
// In: 1024×1024 RGBA pixels. Out: the subject's opacity, 0–255, one byte per pixel.
onmessage = async ({ data: { id, px } }) => {
  try {
    session ??= load();
    const s = await session.catch(e => { session = null; throw e; });
    postMessage({ progress: 1 });
    const x = new Float32Array(3 * S * S), n = S * S;
    let max = 1;
    for (let i = 0; i < px.length; i++) if (i % 4 < 3 && px[i] > max) max = px[i];
    for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) x[c * n + i] = px[i * 4 + c] / max - .5;
    const out = (await s.run({ [s.inputNames[0]]: new ort.Tensor('float32', x, [1, 3, S, S]) }))[s.outputNames[0]].data;
    let lo = Infinity, hi = -Infinity;
    for (const v of out) { if (v < lo) lo = v; if (v > hi) hi = v; }
    postMessage({ id, alpha: Uint8Array.from(out, v => (v - lo) / (hi - lo || 1) * 255) });
  } catch (e) { postMessage({ id, error: String(e?.message || e) }); }
};
