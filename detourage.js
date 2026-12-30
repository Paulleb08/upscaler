// Background editor: automatic cut-out, then lasso and brush to keep or erase areas.
// Uses $, choose, saveFile and cutDone(item, thumb) from the page; the result is item.mask (a canvas whose alpha is what stays).
// The same file serves both pages: Modification image simple and Photo esthétique.
{
document.body.insertAdjacentHTML('beforeend', `<dialog id="cutDlg" class="full" aria-labelledby="cutTitle">
  <div class="cutHead">
    <h2 id="cutTitle">Supprimer le fond</h2>
    <button id="cutClose">Annuler</button>
    <button id="cutSave">Télécharger en PNG</button>
    <button id="cutApply" class="primary">Valider</button>
    <p id="cutMsg" aria-live="polite"></p>
    <progress id="cutBar" value="0" max="1" aria-label="Chargement de l’IA"></progress>
  </div>
  <div id="cutStage" class="stage"><canvas id="cutView" width="1" height="1" role="img" aria-label="Image à détourer"></canvas></div>
  <div class="cutTools">
    <div class="seg" id="cutTool" role="group" aria-label="Outil">
      <button data-v="lasso" aria-pressed="true">Lasso</button>
      <button data-v="brush" aria-pressed="false">Pinceau</button>
      <button data-v="move" aria-pressed="false">Déplacer</button>
    </div>
    <div class="seg" id="cutAct" role="group" aria-label="Action">
      <button data-v="keep" aria-pressed="true">Garder</button>
      <button data-v="erase" aria-pressed="false">Effacer</button>
    </div>
    <button id="cutUndo">↩ Défaire</button>
    <label id="cutFitRow"><input type="checkbox" id="cutFit" checked> Suivre les bords de l’objet</label>
    <label id="cutSizeRow">Taille <input type="range" id="cutSize" min="6" max="110" value="36"></label>
    <label>Zoom <input type="range" id="cutZoom" min="1" max="6" step="0.25" value="1"></label>
    <label><input type="checkbox" id="cutGhost" checked> Voir le fond supprimé</label>
  </div>
</dialog>`);
const MAX = 2048; // shortcut: masks are edited at 2048 px at most and scaled to the output; raise if edges look soft in 4K
const dlg = $('cutDlg'), view = $('cutView'), vx = view.getContext('2d'), msg = $('cutMsg'), bar = $('cutBar');
const canvas = (w, h) => Object.assign(document.createElement('canvas'), { width: w, height: h });
let item, bitmap, base, mask, undo = [], tool = 'lasso', act = 'keep', pts = null, busy = false, session = 0, frame = 0;

let worker, jobs = 0;
const waiting = new Map();
function segment(px) {
  if (!worker) {
    worker = new Worker('vendor/rmbg/worker.js', { type: 'module' });
    worker.onmessage = ({ data: d }) => {
      if ('progress' in d) {
        window.cutProgress?.(d.progress);
        bar.value = d.progress;
        if (busy) msg.textContent = d.progress < 1 ? `Chargement de l’IA (58 Mo, une seule fois) : ${Math.round(d.progress * 100)} %`
          : 'Analyse de l’image… (de quelques secondes à une minute selon l’appareil)';
        return;
      }
      const job = waiting.get(d.id); waiting.delete(d.id);
      d.error ? job.reject(new Error(d.error)) : job.resolve(d.alpha);
    };
    worker.onerror = e => {
      for (const j of waiting.values()) j.reject(new Error(e.message || 'IA indisponible'));
      waiting.clear(); worker.terminate(); worker = null;
    };
  }
  return new Promise((resolve, reject) => {
    waiting.set(++jobs, { resolve, reject });
    worker.postMessage({ id: jobs, px });
  });
}
// Finds the main subject in one rectangle of the image; returns a canvas of that size whose alpha is the subject.
window.cut = async (x, y, w, h, gain = 1, src = base) => {
  const c = canvas(1024, 1024), g = c.getContext('2d', { willReadFrequently: true });
  g.imageSmoothingQuality = 'high';
  g.fillStyle = '#fff'; g.fillRect(0, 0, 1024, 1024);
  g.drawImage(src, x, y, w, h, 0, 0, 1024, 1024);
  const im = g.getImageData(0, 0, 1024, 1024), alpha = await segment(im.data);
  for (let i = 0; i < alpha.length; i++) im.data[i * 4 + 3] = alpha[i] * gain; // clamped to 255
  g.putImageData(im, 0, 0);
  const out = canvas(w, h), o = out.getContext('2d');
  o.imageSmoothingQuality = 'high';
  o.drawImage(c, 0, 0, w, h);
  return out;
};

function draw() {
  frame = 0;
  if (!base) return;
  const { width: w, height: h } = view;
  vx.globalCompositeOperation = 'copy'; vx.drawImage(mask, 0, 0);
  vx.globalCompositeOperation = 'source-in'; vx.drawImage(base, 0, 0);
  if ($('cutGhost').checked) { vx.globalCompositeOperation = 'destination-over'; vx.globalAlpha = .3; vx.drawImage(base, 0, 0); vx.globalAlpha = 1; }
  vx.globalCompositeOperation = 'source-over';
  if (tool === 'lasso' && pts) {
    const k = w / view.clientWidth;
    for (const [color, width] of [['#000', 5], ['#fff', 2.5]]) {
      vx.strokeStyle = color; vx.lineWidth = width * k; vx.lineJoin = 'round'; vx.stroke(outline());
    }
  }
}
const redraw = () => frame ||= requestAnimationFrame(draw);
const outline = () => { const p = new Path2D(); pts.forEach(([x, y]) => p.lineTo(x, y)); p.closePath(); return p; };

function sync() {
  for (const el of dlg.querySelectorAll('.cutTools button, #cutApply, #cutSave')) el.disabled = busy;
  $('cutUndo').disabled = busy || !undo.length;
  bar.hidden = !busy;
  $('cutFitRow').hidden = tool !== 'lasso' || act !== 'keep';
  $('cutSizeRow').hidden = tool !== 'brush';
  const d = +$('cutSize').value, r = d / 2;
  // The cursor is the brush itself, at its real size.
  view.style.cursor = busy ? 'progress' : tool === 'move' ? 'grab' : tool === 'lasso' ? 'crosshair'
    : `url("data:image/svg+xml,${encodeURIComponent(`<svg xmlns="http://www.w3.org/2000/svg" width="${d + 4}" height="${d + 4}"><circle cx="${r + 2}" cy="${r + 2}" r="${r}" fill="none" stroke="#000" stroke-width="3"/><circle cx="${r + 2}" cy="${r + 2}" r="${r}" fill="none" stroke="#fff"/></svg>`)}") ${r + 2} ${r + 2}, crosshair`;
  view.style.touchAction = tool === 'move' ? 'auto' : 'none';
  redraw();
}
function hint() {
  msg.textContent = tool === 'move' ? 'Faites défiler l’image zoomée.'
    : tool === 'lasso' ? (act === 'keep' ? 'Entourez un objet : il restera dans l’image, comme le sujet principal.' : 'Entourez une zone à supprimer.')
    : act === 'keep' ? 'Peignez ce que vous voulez récupérer.' : 'Peignez ce que vous voulez effacer.';
}
function remember() {
  const c = canvas(mask.width, mask.height);
  c.getContext('2d').drawImage(mask, 0, 0);
  undo.push(c);
  if (undo.length > 10) undo.shift();
}

window.openCutout = async it => {
  const me = ++session;
  item = it; base = mask = pts = null; undo = [];
  view.width = view.height = 1;
  $('cutZoom').value = 1; view.style.width = '';
  busy = true; bar.value = 0; msg.textContent = 'Ouverture de l’image…';
  dlg.showModal(); sync();
  try {
    const bmp = await createImageBitmap(it.file);
    if (me !== session) return bmp.close();
    bitmap = bmp;
  } catch {
    if (me === session) msg.textContent = 'Image illisible par ce navigateur. Essayez en JPEG ou PNG.', bar.hidden = true;
    return;
  }
  const k = Math.min(1, MAX / Math.max(bitmap.width, bitmap.height));
  const w = Math.max(1, Math.round(bitmap.width * k)), h = Math.max(1, Math.round(bitmap.height * k));
  base = canvas(w, h); base.getContext('2d').drawImage(bitmap, 0, 0, w, h);
  mask = canvas(w, h); view.width = w; view.height = h;
  view.style.setProperty('--ratio', w / h);
  const mx = mask.getContext('2d');
  if (it.mask) mx.drawImage(it.mask, 0, 0, w, h);
  else {
    mx.fillRect(0, 0, w, h); redraw();
    try {
      const auto = await cut(0, 0, w, h);
      if (me !== session) return;
      mx.clearRect(0, 0, w, h); mx.drawImage(auto, 0, 0);
    } catch (e) {
      console.error(e);
      if (me !== session) return;
      mx.clearRect(0, 0, w, h);
      busy = false; sync();
      msg.textContent = 'Le détourage automatique ne marche pas sur cet appareil. Entourez ou peignez vous-même ce que vous voulez garder.';
      return;
    }
  }
  busy = false; sync(); hint();
};

async function applyLasso() {
  const me = session, path = outline(), m = mask.getContext('2d');
  const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
  const x0 = Math.max(0, Math.min(...xs)), y0 = Math.max(0, Math.min(...ys));
  const x1 = Math.min(mask.width, Math.max(...xs)), y1 = Math.min(mask.height, Math.max(...ys));
  if (x1 - x0 < 4 || y1 - y0 < 4) { pts = null; return redraw(); }
  if (act === 'erase') {
    remember(); m.globalCompositeOperation = 'destination-out'; m.fill(path); m.globalCompositeOperation = 'source-over';
    pts = null; return sync();
  }
  let area = null, note = '';
  if ($('cutFit').checked) {
    busy = true; msg.textContent = 'Recherche de l’objet entouré…'; sync();
    try {
      const pad = .1 * Math.max(x1 - x0, y1 - y0);
      const x = Math.max(0, Math.floor(x0 - pad)), y = Math.max(0, Math.floor(y0 - pad));
      const w = Math.min(mask.width, Math.ceil(x1 + pad)) - x, h = Math.min(mask.height, Math.ceil(y1 + pad)) - y;
      const found = await cut(x, y, w, h, 4); // the person said this is an object: keep its faint parts too
      if (me !== session) return;
      const c = canvas(mask.width, mask.height), g = c.getContext('2d', { willReadFrequently: true });
      g.fill(path);
      const sum = () => { const d = g.getImageData(x, y, w, h).data; let s = 0; for (let i = 3; i < d.length; i += 4) s += d[i]; return s; };
      const all = sum();
      g.globalCompositeOperation = 'source-in'; g.drawImage(found, x, y);
      if (sum() > all * .1) area = c;
      else note = 'Objet non reconnu : toute la zone entourée est gardée. Affinez avec le pinceau « Effacer ».';
    } catch (e) {
      console.error(e);
      if (me !== session) return;
      note = 'L’IA n’a pas répondu : toute la zone entourée est gardée.';
    }
    busy = false;
  }
  remember();
  area ? m.drawImage(area, 0, 0) : m.fill(path);
  pts = null; sync(); hint();
  if (note) msg.textContent = note;
}

const at = e => { const r = view.getBoundingClientRect(); return [(e.clientX - r.left) * view.width / r.width, (e.clientY - r.top) * view.height / r.height]; };
function stroke(a, b) {
  const m = mask.getContext('2d');
  m.globalCompositeOperation = act === 'keep' ? 'source-over' : 'destination-out';
  m.lineCap = 'round'; m.lineWidth = $('cutSize').value * view.width / view.clientWidth;
  m.beginPath(); m.moveTo(...a); m.lineTo(...b); m.stroke();
  m.globalCompositeOperation = 'source-over';
}
view.onpointerdown = e => {
  if (busy || !base || tool === 'move' || pts || e.button) return;
  view.setPointerCapture(e.pointerId);
  pts = [at(e)];
  if (tool === 'brush') { remember(); stroke(pts[0], pts[0]); }
  redraw();
};
view.onpointermove = e => {
  if (!pts || busy) return;
  const p = at(e);
  if (tool === 'brush') stroke(pts.at(-1), p);
  pts.push(p); redraw();
};
view.onpointerup = view.onpointercancel = () => {
  if (!pts || busy) return;
  if (tool === 'lasso') return applyLasso();
  pts = null; sync();
};

$('cutTool').onclick = e => { const v = e.target.closest('button')?.dataset.v; if (v) { tool = v; choose('cutTool', v); sync(); hint(); } };
$('cutAct').onclick = e => { const v = e.target.closest('button')?.dataset.v; if (v) { act = v; choose('cutAct', v); if (tool === 'move') { tool = 'brush'; choose('cutTool', tool); } sync(); hint(); } };
$('cutSize').oninput = sync;
$('cutGhost').onchange = redraw;
$('cutZoom').oninput = e => { view.style.width = e.target.value > 1 ? `calc(var(--fit) * ${e.target.value})` : ''; };
$('cutUndo').onclick = () => { mask = undo.pop(); sync(); };
dlg.addEventListener('keydown', e => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z' && !$('cutUndo').disabled && !pts) { e.preventDefault(); $('cutUndo').click(); }
});
// Escape must not throw away retouching; the Annuler button does.
dlg.oncancel = e => { if (undo.length) e.preventDefault(); };
dlg.onclose = () => { session++; bitmap?.close(); bitmap = base = mask = pts = null; undo = []; view.width = view.height = 1; };
$('cutClose').onclick = () => dlg.close();

function compose(src, w, h) {
  const c = canvas(w, h), g = c.getContext('2d');
  g.imageSmoothingQuality = 'high';
  g.drawImage(src, 0, 0, w, h);
  g.globalCompositeOperation = 'destination-in'; g.drawImage(mask, 0, 0, w, h);
  return new Promise((ok, no) => c.toBlob(b => b ? ok(b) : no(new Error('image trop grande')), 'image/png'));
}
$('cutSave').onclick = async () => {
  try {
    await saveFile(item.file.name.replace(/\.[^.]+$/, '') + '_sans-fond.png', await compose(bitmap, bitmap.width, bitmap.height));
  } catch (e) { if (e?.code !== 'declined') msg.textContent = 'Téléchargement impossible : ' + e.message; }
};
$('cutApply').onclick = () => {
  const it = item, k = Math.min(1, 640 / Math.max(base.width, base.height));
  it.mask = mask;
  const thumb = compose(base, Math.max(1, Math.round(base.width * k)), Math.max(1, Math.round(base.height * k)));
  dlg.close();
  cutDone(it, thumb);
};
}
