# Modification image simple

Site statique avec deux outils : supprimer le fond d'une image, ou restaurer et agrandir des photos en 1080p, 2K, 4K ou à la résolution de l'écran.

## Restaurer et agrandir

- Les détails perdus (flou, bruit, compression) sont reconstruits par [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN), dans le navigateur (WebGPU, sinon WebGL)
- « Qualité maximale » : RealESRGAN_x4plus (17 Mo). « Rapide » : realesr-general-x4v3 (2,4 Mo)
- Dans l'artefact Claude, Claude compare plusieurs essais sur deux détails de la photo et choisit le réglage. Ailleurs, le réglage est automatique
- Comparaison avant / après, traitement par lot, téléchargement en ZIP
- Sur téléphone, le calcul est envoyé par tranches courtes avec des pauses, pour que l'écran reste fluide
- Page fermée ou mise en pause : le travail reprend où il en était au retour (photos et morceaux finis gardés 24 h au plus dans IndexedDB)

## Lancer

```sh
python3 -m http.server 8000   # puis http://localhost:8000
```

La suppression de fond a besoin de fichiers trop lourds pour ce dépôt, présents seulement dans l'artefact : `vendor/rmbg/model-0.wasm`, `model-1.wasm`, `ort.wasm`, `ort.js`, `ort-glue.js`.

## Technique

- `restauration.js` : moteur et choix du réglage. `reprise.js` : sauvegarde et reprise. `detourage.js` : suppression de fond
- `vendor/restore/*.wasm` : poids Real-ESRGAN (BSD-3-Clause) convertis en entiers (8 bits, 16 pour le petit modèle). Ce ne sont pas des programmes WebAssembly : l'extension sert à ce que l'artefact accepte de les servir
- [TensorFlow.js](https://www.tensorflow.org/js) (Apache-2.0), [pica](https://github.com/nodeca/pica) (MIT), [JSZip](https://github.com/Stuk/jszip) (MIT/GPLv3)
