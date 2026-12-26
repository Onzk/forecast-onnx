---
license: apache-2.0
base_model: theforecastingcompany/t0-gamma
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
- t0
- the-forecasting-company
---
# t0-gamma

> **Unofficial conversion.** This is an ONNX export of [theforecastingcompany/t0-gamma](https://huggingface.co/theforecastingcompany/t0-gamma), published by
> The Forecasting Company under the Apache 2.0 license. The Forecasting Company did not produce, check or endorse this file. The original model
> remains the reference.

- **File:** `t0-gamma.onnx` (1028 MB), SHA-256 `aab848babef7f358a6377a958f474cfe01a14fbe27140c6b4a8a97b0ad4859c5`
- **Fidelity:** compared with the original PyTorch code on 200 test series, maximum relative
  difference 3.9e-06 (threshold set before measuring: 1e-04).
- **Source and tools:** [Onzk/forecast-onnx](https://github.com/Onzk/forecast-onnx), version `t0-gamma-v1`. Used by the Nelvo DDV desktop
  application, which runs it offline with ONNX Runtime.

## Usage with ONNX Runtime

```python
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

path = hf_hub_download("iba-technology/t0-gamma-onnx", "t0-gamma.onnx")
session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])

series = np.sin(np.arange(1124) / 10)  # your history, most recent value last
x = np.full((1, 1024), np.nan, dtype=np.float32)  # NaN = missing or left padding
x[0, -len(series):] = series[-1024:]
out = session.run(None, {"context": x})[0]  # quantiles: (1, 9, 64)
```

The details below are in French.

> **Conversion non officielle.** Ce fichier ONNX est une conversion du modèle **t0** publié par
> **The Forecasting Company**. The Forecasting Company ne l'a ni produit, ni vérifié, ni approuvé. Le modèle d'origine reste
> la référence.

## Origine

| | |
|---|---|
| Modèle d'origine | [theforecastingcompany/t0-gamma](https://huggingface.co/theforecastingcompany/t0-gamma) |
| Éditeur | The Forecasting Company |
| Licence | Apache 2.0 (fichier [LICENSE](LICENSE)) |
| Commit d'origine | `fef67abad3eed4f227c7b536a6e8ee4e9ab1080d` |
| Poids d'origine (`model.safetensors`), SHA-256 | `1603e255629be22ea45518b502f16c55d06821c7090a1a851673e779e9c245a6` |
| Paramètres | 255 614 293 |

## Fichier

| | |
|---|---|
| Fichier | `t0-gamma.onnx` (1.03 Go), pièce de la version `t0-gamma-v1` |
| SHA-256 | `aab848babef7f358a6377a958f474cfe01a14fbe27140c6b4a8a97b0ad4859c5` |
| Entrée | `context` float32 [1, 1024] : les 1024 dernières valeurs, la plus récente en dernier ; NaN pour une valeur manquante ou pour compléter à gauche une série plus courte |
| Sortie | `quantiles` float32 [1, 9, 64] : 9 niveaux de quantiles (0.1 à 0.9) pour les 64 pas suivants |
| Lot | lot fixé à 1 (une série par appel) |
| Opérateurs | ONNX standard, opset 18 |

Les niveaux de quantiles, la longueur du contexte et l'horizon sont aussi écrits dans les métadonnées du fichier
(`nelvo.quantiles`, `nelvo.longueur`, `nelvo.horizon`).

## Ce que la conversion change

Exporte T0Forecaster.predict pour une série, sans covariables, horizon de 64 pas, lot fixé à 1. Pendant l'export seulement, deux lectures sur l'hôte du code d'origine sont remplacées par leur valeur connue : le début de la région à prévoir (toujours après les L pas du contexte) et le comptage des valeurs non finies (le remplacement par 0 est gardé).

Aucun poids n'a été réentraîné ni modifié en valeur.

## Vérification

Sortie ONNX (ONNX Runtime 1.32.0) comparée à la sortie du code PyTorch d'origine
(PyTorch 2.16.0+cu132) sur 200 séries d'essai variées (marche aléatoire, saison, tendance, niveaux
constants, séries avec trous) :

| Mesure | Valeur |
|---|---|
| Écart relatif maximal | 3.9e-06 |
| Écart relatif médian | 5.3e-07 |
| Seuil fixé avant la mesure | 1e-04 |

Détail dans [fidelite.json](fidelite.json). Reproduire avec le script du dépôt [Onzk/forecast-onnx](https://github.com/Onzk/forecast-onnx) : `python -I outils/exporter_t0.py --modele DOSSIER --sortie t0-gamma.onnx --verifier 200`.

## Obligations pour redistribuer

Gardez avec le fichier ONNX les fichiers [LICENSE](LICENSE) et [NOTICE](NOTICE).
Signalez que le fichier a été converti. Le fichier est fourni « en l'état », sans garantie (licence Apache 2.0,
sections 7 et 8).
