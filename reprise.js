// Keeps the photos being restored, and every finished piece of them, in this browser (IndexedDB), so that the work
// carries on where it stopped when the page is closed, reloaded or paused by the phone. Works without storage too: it just forgets.
const KEEP_MS = 24 * 3600 * 1000;   // photos left behind are erased after a day
const store = (() => {
  const opening = new Promise((ok, no) => {
    const r = indexedDB.open('restauration', 1);
    r.onupgradeneeded = () => { r.result.createObjectStore('items', { keyPath: 'id' }); r.result.createObjectStore('tiles'); };
    r.onsuccess = () => ok(r.result); r.onerror = () => no(r.error);
  }).catch(e => { console.warn('Reprise indisponible', e); return null; });
  // Runs fn on both tables; resolves to its request's result, or undefined when storage fails (full, private browsing…).
  const run = async (mode, fn) => {
    const db = await opening;
    if (db) try {
      return await new Promise((ok, no) => {
        const t = db.transaction(['items', 'tiles'], mode), r = fn(t.objectStore('items'), t.objectStore('tiles'));
        t.oncomplete = () => ok(r?.result); t.onabort = t.onerror = () => no(t.error);
      });
    } catch (e) { console.warn('Reprise', e); }
  };
  const tilesOf = id => IDBKeyRange.bound([id], [id, []]);
  return {
    save: rec => run('readwrite', items => { items.put(rec); }),
    drop: id => run('readwrite', (items, tiles) => { items.delete(id); tiles.delete(tilesOf(id)); }),
    clearTiles: id => run('readwrite', (_, tiles) => { tiles.delete(tilesOf(id)); }),
    // The pieces of one pass; `key` says everything the result depends on.
    tiles: (id, key) => ({
      get: n => run('readonly', (_, tiles) => tiles.get([id, key, n])),
      put: (n, parts) => run('readwrite', (_, tiles) => { tiles.put(parts, [id, key, n]); }),
    }),
    async load() {
      const all = await run('readonly', items => items.getAll()) || [], fresh = all.filter(r => Date.now() - r.id / 1000 < KEEP_MS);
      if (!fresh.length) await run('readwrite', (items, tiles) => { items.clear(); tiles.clear(); });
      else for (const r of all) if (!fresh.includes(r)) await this.drop(r.id);
      return fresh;
    },
  };
})();
