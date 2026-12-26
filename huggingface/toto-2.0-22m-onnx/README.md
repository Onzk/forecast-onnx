---
license: apache-2.0
base_model: Datadog/Toto-2.0-22m
library_name: onnx
pipeline_tag: time-series-forecasting
tags:
- onnx
- onnxruntime
- time-series
- forecasting
- time-series-forecasting
- zero-shot
- nelvo
- toto
- datadog
---
# toto-2.0-22m

> **Unofficial conversion.** This is an ONNX export of [Datadog/Toto-2.0-22m](https://huggingface.co/Datadog/Toto-2.0-22m), published by
> Datadog under the Apache 2.0 license. Datadog did not produce, check or endorse this file. The original model
> remains the reference.

- **File:** `toto-2.0-22m.onnx` (109 MB), SHA-256 `44bfe9232fd7b8e4ccb00caac969ce88a146ccd250f4b31807fa2d3b9217e4e5`
- **Fidelity:** compared with the original PyTorch code on 200 test series, maximum relative
  difference 2.1e-05 (threshold set before measuring: 1e-04).
- **Source and tools:** [Onzk/forecast-onnx](https://github.com/Onzk/forecast-onnx), version `toto-2.0-22m-v1`. Used by the Nelvo DDV desktop
  application, which runs it offline with ONNX Runtime.

## Usage with ONNX Runtime

```python
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

path = hf_hub_download("iba-technology/toto-2.0-22m-onnx", "toto-2.0-22m.onnx")
session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])

series = np.sin(np.arange(1124) / 10)  # your history, most recent value last
x = np.full((1, 1024), np.nan, dtype=np.float32)  # NaN = missing or left padding
x[0, -len(series):] = series[-1024:]
out = session.run(None, {"context": x})[0]  # quantiles: (batch, 9, 96)
```

The details below are in French.

> **Conversion non officielle.** Ce fichier ONNX est une conversion du modèle **Toto 2.0** publié par
> **Datadog**. Datadog ne l'a ni produit, ni vérifié, ni approuvé. Le modèle d'origine reste
> la référence.

## Origine

| | |
|---|---|
| Modèle d'origine | [Datadog/Toto-2.0-22m](https://huggingface.co/Datadog/Toto-2.0-22m) |
| Éditeur | Datadog |
| Licence | Apache 2.0 (fichier [LICENSE](LICENSE)) |
| Commit d'origine | `685e4ae3e2be8d8998025e53dd98e7fdcb296a89` |
| Poids d'origine (`model.safetensors`), SHA-256 | `9cd503d82df3aa71747862688f47a31c1d0a4b80f898df6e046189016eaa21dd` |
| Paramètres | 21 915 584 |

## Fichier

| | |
|---|---|
| Fichier | `toto-2.0-22m.onnx` (109 Mo), pièce de la version `toto-2.0-22m-v1` |
| SHA-256 | `44bfe9232fd7b8e4ccb00caac969ce88a146ccd250f4b31807fa2d3b9217e4e5` |
| Entrée | `context` float32 ['lot', 1024] : les 1024 dernières valeurs, la plus récente en dernier ; NaN pour une valeur manquante ou pour compléter à gauche une série plus courte |
| Sortie | `quantiles` float32 ['lot', 9, 96] : 9 niveaux de quantiles (0.1 à 0.9) pour les 96 pas suivants |
| Lot | lot variable |
| Opérateurs | ONNX standard, opset 18 |

Les niveaux de quantiles, la longueur du contexte et l'horizon sont aussi écrits dans les métadonnées du fichier
(`nelvo.quantiles`, `nelvo.longueur`, `nelvo.horizon`).

## Ce que la conversion change

Exporte Toto2Model.forecast pour une série par ligne (un canal), horizon de 96 pas décodé en un seul bloc, sans cache ni retour de la médiane. Les indices int32 de certains nœuds GatherND et ScatterND sont convertis en int64 (même résultat).

Aucun poids n'a été réentraîné ni modifié en valeur.

## Vérification

Sortie ONNX (ONNX Runtime 1.32.0) comparée à la sortie du code PyTorch d'origine
(PyTorch 2.16.0+cu132) sur 200 séries d'essai variées (marche aléatoire, saison, tendance, niveaux
constants, séries avec trous) :

| Mesure | Valeur |
|---|---|
| Écart relatif maximal | 2.1e-05 |
| Écart relatif médian | 7.1e-07 |
| Seuil fixé avant la mesure | 1e-04 |

Détail dans [fidelite.json](fidelite.json). Reproduire avec le script du dépôt [Onzk/forecast-onnx](https://github.com/Onzk/forecast-onnx) : `python -I outils/exporter_toto.py --modele DOSSIER --sortie toto-2.0-22m.onnx --verifier 200`.

## Obligations pour redistribuer

Gardez avec le fichier ONNX les fichiers [LICENSE](LICENSE) et [NOTICE](NOTICE).
Signalez que le fichier a été converti. Le fichier est fourni « en l'état », sans garantie (licence Apache 2.0,
sections 7 et 8).
