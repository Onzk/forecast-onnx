---
license: apache-2.0
base_model: google/timesfm-2.5-200m-pytorch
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
- timesfm
- google
---
# timesfm-2.5-200m

> **Unofficial conversion.** This is an ONNX export of [google/timesfm-2.5-200m-pytorch](https://huggingface.co/google/timesfm-2.5-200m-pytorch), published by
> Google Research under the Apache 2.0 license. Google Research did not produce, check or endorse this file. The original model
> remains the reference.

- **File:** `timesfm-2.5-200m.onnx` (816 MB), SHA-256 `71662b5b50dfd324180b9bece2c2c32ab98adf94753ae3f8c1d2434d99d578ba`
- **Fidelity:** compared with the original PyTorch code on 200 test series, maximum relative
  difference 5.9e-06 (threshold set before measuring: 1e-04).
- **Source and tools:** [Onzk/forecast-onnx](https://github.com/Onzk/forecast-onnx), version `timesfm-2.5-200m-v1`. Used by the Nelvo DDV desktop
  application, which runs it offline with ONNX Runtime.

## Usage with ONNX Runtime

```python
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

path = hf_hub_download("iba-technology/timesfm-2.5-200m-onnx", "timesfm-2.5-200m.onnx")
session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])

series = np.sin(np.arange(1124) / 10)  # your history, most recent value last
x = np.full((1, 1024), np.nan, dtype=np.float32)  # NaN = missing or left padding
x[0, -len(series):] = series[-1024:]
out = session.run(None, {"context": x})[0]  # quantiles: (batch, 9, 128)
```

The details below are in French.

> **Conversion non officielle.** Ce fichier ONNX est une conversion du modèle **TimesFM 2.5** publié par
> **Google Research**. Google Research ne l'a ni produit, ni vérifié, ni approuvé. Le modèle d'origine reste
> la référence.

## Origine

| | |
|---|---|
| Modèle d'origine | [google/timesfm-2.5-200m-pytorch](https://huggingface.co/google/timesfm-2.5-200m-pytorch) |
| Éditeur | Google Research |
| Licence | Apache 2.0 (fichier [LICENSE](LICENSE)) |
| Commit d'origine | `1d952420fba87f3c6dee4f240de0f1a0fbc790e3` |
| Poids d'origine (`model.safetensors`), SHA-256 | `2f776efe6245e42b24bc4153ffdf61810140210e4bd3b01fb21f7aa779ab6ce8` |
| Paramètres | 231 289 280 |

## Fichier

| | |
|---|---|
| Fichier | `timesfm-2.5-200m.onnx` (816 Mo), pièce de la version `timesfm-2.5-200m-v1` |
| SHA-256 | `71662b5b50dfd324180b9bece2c2c32ab98adf94753ae3f8c1d2434d99d578ba` |
| Entrée | `context` float32 ['lot', 1024] : les 1024 dernières valeurs, la plus récente en dernier ; NaN pour une valeur manquante ou pour compléter à gauche une série plus courte |
| Sortie | `quantiles` float32 ['lot', 9, 128] : 9 niveaux de quantiles (0.1 à 0.9) pour les 128 pas suivants |
| Lot | lot variable |
| Opérateurs | ONNX standard, opset 18 |

Les niveaux de quantiles, la longueur du contexte et l'horizon sont aussi écrits dans les métadonnées du fichier
(`nelvo.quantiles`, `nelvo.longueur`, `nelvo.horizon`).

## Ce que la conversion change

Exporte le passage unique du décodeur (TimesFM_2p5_200M_torch_module.decode) pour un horizon de 128 pas, normalisation RevIN comprise. Les options de TimesFM_2p5.forecast (normalisation globale des entrées, invariance au signe, correction des croisements de quantiles, positivité) ne sont pas incluses. La sortie ponctuelle (moyenne) est écartée ; les 9 quantiles sont gardés.

Aucun poids n'a été réentraîné ni modifié en valeur.

## Vérification

Sortie ONNX (ONNX Runtime 1.32.0) comparée à la sortie du code PyTorch d'origine
(PyTorch 2.16.0+cu132) sur 200 séries d'essai variées (marche aléatoire, saison, tendance, niveaux
constants, séries avec trous) :

| Mesure | Valeur |
|---|---|
| Écart relatif maximal | 5.9e-06 |
| Écart relatif médian | 5.8e-07 |
| Seuil fixé avant la mesure | 1e-04 |

Détail dans [fidelite.json](fidelite.json). Reproduire avec le script du dépôt [Onzk/forecast-onnx](https://github.com/Onzk/forecast-onnx) : `python -I outils/exporter_timesfm.py --modele DOSSIER --sortie timesfm-2.5-200m.onnx --verifier 200`.

## Obligations pour redistribuer

Gardez avec le fichier ONNX les fichiers [LICENSE](LICENSE) et [NOTICE](NOTICE).
Signalez que le fichier a été converti. Le fichier est fourni « en l'état », sans garantie (licence Apache 2.0,
sections 7 et 8).
