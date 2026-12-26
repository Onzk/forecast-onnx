---
license: apache-2.0
base_model: amazon/chronos-3-tiny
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
- chronos
- amazon
---
# chronos-3-tiny

> **Unofficial conversion.** This is an ONNX export of [amazon/chronos-3-tiny](https://huggingface.co/amazon/chronos-3-tiny), published by
> Amazon under the Apache 2.0 license. Amazon did not produce, check or endorse this file. The original model
> remains the reference.

- **File:** `chronos-3-tiny.onnx` (70 MB), SHA-256 `99e9f29c386b5b358a804654aef65a48373e62bdfa4a17eb0910d4e48c75d4f4`
- **Fidelity:** compared with the original PyTorch code on 200 test series, maximum relative
  difference 3.0e-06 (threshold set before measuring: 1e-04).
- **Source and tools:** [Onzk/forecast-onnx](https://github.com/Onzk/forecast-onnx), version `chronos-3-tiny-v1`. Used by the Nelvo DDV desktop
  application, which runs it offline with ONNX Runtime.

## Usage with ONNX Runtime

```python
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

path = hf_hub_download("iba-technology/chronos-3-tiny-onnx", "chronos-3-tiny.onnx")
session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])

series = np.sin(np.arange(1124) / 10)  # your history, most recent value last
x = np.full((1, 1024), np.nan, dtype=np.float32)  # NaN = missing or left padding
x[0, -len(series):] = series[-1024:]
out = session.run(None, {"context": x})[0]  # quantiles: (batch, 103, 16)
```

The details below are in French.

> **Conversion non officielle.** Ce fichier ONNX est une conversion du modèle **Chronos-3** publié par
> **Amazon**. Amazon ne l'a ni produit, ni vérifié, ni approuvé. Le modèle d'origine reste
> la référence.

## Origine

| | |
|---|---|
| Modèle d'origine | [amazon/chronos-3-tiny](https://huggingface.co/amazon/chronos-3-tiny) |
| Éditeur | Amazon |
| Licence | Apache 2.0 (fichier [LICENSE](LICENSE)) |
| Commit d'origine | `54f1ce6f9b179e4d276c025ba91ccb17c93df235` |
| Poids d'origine (`model.safetensors`), SHA-256 | `cb2bcc4c3fdd82bf1a76c19f1265c2eea42eb0639f010239e5f35bd9417ed582` |
| Paramètres | 24 742 254 |

## Fichier

| | |
|---|---|
| Fichier | `chronos-3-tiny.onnx` (70 Mo), pièce de la version `chronos-3-tiny-v1` |
| SHA-256 | `99e9f29c386b5b358a804654aef65a48373e62bdfa4a17eb0910d4e48c75d4f4` |
| Entrée | `context` float32 ['lot', 1024] : les 1024 dernières valeurs, la plus récente en dernier ; NaN pour une valeur manquante ou pour compléter à gauche une série plus courte |
| Sortie | `quantiles` float32 ['lot', 103, 16] : 103 niveaux de quantiles (0.001 à 0.999) pour les 16 pas suivants |
| Lot | lot variable |
| Opérateurs | ONNX standard, opset 18 |

Les niveaux de quantiles, la longueur du contexte et l'horizon sont aussi écrits dans les métadonnées du fichier
(`nelvo.quantiles`, `nelvo.longueur`, `nelvo.horizon`).

## Ce que la conversion change

Exporte le cœur du modèle (encodeur), une série par ligne, sans covariables, groupes ni texte ; contexte fixe ; un patch de sortie de 16 pas. Les quantiles sont rendus croissants par un maximum sous masque triangulaire, identique au bit près à l'opération cummax d'origine.

Aucun poids n'a été réentraîné ni modifié en valeur.

## Vérification

Sortie ONNX (ONNX Runtime 1.32.0) comparée à la sortie du code PyTorch d'origine
(PyTorch 2.16.0+cu132) sur 200 séries d'essai variées (marche aléatoire, saison, tendance, niveaux
constants, séries avec trous) :

| Mesure | Valeur |
|---|---|
| Écart relatif maximal | 3.0e-06 |
| Écart relatif médian | 7.0e-07 |
| Seuil fixé avant la mesure | 1e-04 |

Détail dans [fidelite.json](fidelite.json). Reproduire avec le script du dépôt [Onzk/forecast-onnx](https://github.com/Onzk/forecast-onnx) : `python -I outils/exporter.py --famille chronos3 --modele DOSSIER --sortie chronos-3-tiny.onnx --verifier 200`.

## Obligations pour redistribuer

Gardez avec le fichier ONNX les fichiers [LICENSE](LICENSE) et [NOTICE](NOTICE) et [TRAINING_DATA.md](TRAINING_DATA.md), qui liste les sources des données d’entraînement et leurs avis d’attribution.
Signalez que le fichier a été converti. Le fichier est fourni « en l'état », sans garantie (licence Apache 2.0,
sections 7 et 8).
