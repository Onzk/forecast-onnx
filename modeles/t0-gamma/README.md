# t0-gamma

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

Détail dans [fidelite.json](fidelite.json). Reproduire : `python -I outils/exporter_t0.py --modele DOSSIER --sortie t0-gamma.onnx --verifier 200`.

## Obligations pour redistribuer

Gardez avec le fichier ONNX les fichiers [LICENSE](LICENSE) et [NOTICE](NOTICE).
Signalez que le fichier a été converti. Le fichier est fourni « en l'état », sans garantie (licence Apache 2.0,
sections 7 et 8).
