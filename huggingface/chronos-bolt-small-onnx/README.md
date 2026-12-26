---
license: apache-2.0
base_model: amazon/chronos-bolt-small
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
# chronos-bolt-small

> **Unofficial conversion.** This is an ONNX export of [amazon/chronos-bolt-small](https://huggingface.co/amazon/chronos-bolt-small), published by
> Amazon under the Apache 2.0 license. Amazon did not produce, check or endorse this file. The original model
> remains the reference.

- **File:** `chronos-bolt-small.onnx` (193 MB), SHA-256 `d6f5010ced28f6c372f4cfdeee3a0529fa3712fae9c5c75bb4475aa91b0bd45b`
- **Fidelity:** compared with the original PyTorch code on 200 test series, maximum relative
  difference 1.7e-06 (threshold set before measuring: 1e-04).
- **Source and tools:** [Onzk/forecast-onnx](https://github.com/Onzk/forecast-onnx), version `chronos-bolt-small-v1`. Used by the Nelvo DDV desktop
  application, which runs it offline with ONNX Runtime.

## Usage with ONNX Runtime

```python
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

path = hf_hub_download("iba-technology/chronos-bolt-small-onnx", "chronos-bolt-small.onnx")
session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])

series = np.sin(np.arange(2148) / 10)  # your history, most recent value last
x = np.full((1, 2048), np.nan, dtype=np.float32)  # NaN = missing or left padding
x[0, -len(series):] = series[-2048:]
out = session.run(None, {"context": x})[0]  # quantiles: (batch, 9, 64)
```

The details below are in French.

> **Conversion non officielle.** Ce fichier ONNX est une conversion du modèle **Chronos-Bolt** publié par
> **Amazon**. Amazon ne l'a ni produit, ni vérifié, ni approuvé. Le modèle d'origine reste
> la référence.

## Origine

| | |
|---|---|
| Modèle d'origine | [amazon/chronos-bolt-small](https://huggingface.co/amazon/chronos-bolt-small) |
| Éditeur | Amazon |
| Licence | Apache 2.0 (fichier [LICENSE](LICENSE)) |
| Commit d'origine | `a910a04544e1ca518777f0ebc30f0ca2a0ea08bb` |
| Poids d'origine (`model.safetensors`), SHA-256 | `06a6a19bbe74bc10a9cd193bd4bf2bf638ae07f7e0d51653ae7ab8ea968a21dd` |
| Paramètres | 47 718 016 |

## Fichier

| | |
|---|---|
| Fichier | `chronos-bolt-small.onnx` (193 Mo), pièce de la version `chronos-bolt-small-v1` |
| SHA-256 | `d6f5010ced28f6c372f4cfdeee3a0529fa3712fae9c5c75bb4475aa91b0bd45b` |
| Entrée | `context` float32 ['lot', 2048] : les 2048 dernières valeurs, la plus récente en dernier ; NaN pour une valeur manquante ou pour compléter à gauche une série plus courte |
| Sortie | `quantiles` float32 ['lot', 9, 64] : 9 niveaux de quantiles (0.1 à 0.9) pour les 64 pas suivants |
| Lot | lot variable |
| Opérateurs | ONNX standard, opset 18 |

Les niveaux de quantiles, la longueur du contexte et l'horizon sont aussi écrits dans les métadonnées du fichier
(`nelvo.quantiles`, `nelvo.longueur`, `nelvo.horizon`).

## Ce que la conversion change

Exporte le modèle complet (encodeur et décodeur T5, mise à l'échelle comprise) pour une série par ligne ; contexte fixe de 2 048 pas ; horizon de 64 pas en un passage. torch.nanmean est calculé par une somme sur les valeurs connues divisée par leur nombre (même résultat).

Aucun poids n'a été réentraîné ni modifié en valeur.

## Vérification

Sortie ONNX (ONNX Runtime 1.32.0) comparée à la sortie du code PyTorch d'origine
(PyTorch 2.16.0+cu132) sur 200 séries d'essai variées (marche aléatoire, saison, tendance, niveaux
constants, séries avec trous) :

| Mesure | Valeur |
|---|---|
| Écart relatif maximal | 1.7e-06 |
| Écart relatif médian | 2.0e-07 |
| Seuil fixé avant la mesure | 1e-04 |

Détail dans [fidelite.json](fidelite.json). Reproduire avec le script du dépôt [Onzk/forecast-onnx](https://github.com/Onzk/forecast-onnx) : `python -I outils/exporter.py --famille bolt --attention eager --longueur 2048 --modele DOSSIER --sortie chronos-bolt-small.onnx --verifier 200`.

## Obligations pour redistribuer

Gardez avec le fichier ONNX les fichiers [LICENSE](LICENSE) et [NOTICE](NOTICE).
Signalez que le fichier a été converti. Le fichier est fourni « en l'état », sans garantie (licence Apache 2.0,
sections 7 et 8).
