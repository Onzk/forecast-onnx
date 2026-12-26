# chronos-3-small

> **Conversion non officielle.** Ce fichier ONNX est une conversion du modèle **Chronos-3** publié par
> **Amazon**. Amazon ne l'a ni produit, ni vérifié, ni approuvé. Le modèle d'origine reste
> la référence.

## Origine

| | |
|---|---|
| Modèle d'origine | [amazon/chronos-3-small](https://huggingface.co/amazon/chronos-3-small) |
| Éditeur | Amazon |
| Licence | Apache 2.0 (fichier [LICENSE](LICENSE)) |
| Commit d'origine | `970fce788f2d59b637d65c748afc6e6ee580a14c` |
| Poids d'origine (`model.safetensors`), SHA-256 | `db823149c223b1c164acac77a93ad1878589a5ba95d89d74ca56c6f2e97dd6d4` |
| Paramètres | 155 645 134 |

## Fichier

| | |
|---|---|
| Fichier | `chronos-3-small.onnx` (479 Mo), pièce de la version `chronos-3-small-v1` |
| SHA-256 | `a29a02caf39659fc49d4b02b01c1899b6c2e5689a66bdf190ce2fe29de40ef58` |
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
| Écart relatif maximal | 2.2e-06 |
| Écart relatif médian | 6.1e-07 |
| Seuil fixé avant la mesure | 1e-04 |

Détail dans [fidelite.json](fidelite.json). Reproduire : `python -I outils/exporter.py --famille chronos3 --modele DOSSIER --sortie chronos-3-small.onnx --verifier 200`.

## Obligations pour redistribuer

Gardez avec le fichier ONNX les fichiers [LICENSE](LICENSE) et [NOTICE](NOTICE) et [TRAINING_DATA.md](TRAINING_DATA.md), qui liste les sources des données d’entraînement et leurs avis d’attribution.
Signalez que le fichier a été converti. Le fichier est fourni « en l'état », sans garantie (licence Apache 2.0,
sections 7 et 8).
