# chronos-2

> **Conversion non officielle.** Ce fichier ONNX est une conversion du modèle **Chronos-2** publié par
> **Amazon**. Amazon ne l'a ni produit, ni vérifié, ni approuvé. Le modèle d'origine reste
> la référence.

## Origine

| | |
|---|---|
| Modèle d'origine | [amazon/chronos-2](https://huggingface.co/amazon/chronos-2) |
| Éditeur | Amazon |
| Licence | Apache 2.0 (fichier [LICENSE](LICENSE)) |
| Commit d'origine | `915ec4364a8c2ad819c5cbfaf17fb092943969b0` |
| Poids d'origine (`model.safetensors`), SHA-256 | `ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42` |
| Paramètres | 119 477 664 |

## Fichier

| | |
|---|---|
| Fichier | `chronos-2.onnx` (481 Mo), pièce de la version `chronos-2-v1` |
| SHA-256 | `f41f2f209bf21a19e5280579f6a7925b9fe1a8f1cacf0486f6c1f6a36422d76c` |
| Entrée | `context` float32 ['lot', 1024] : les 1024 dernières valeurs, la plus récente en dernier ; NaN pour une valeur manquante ou pour compléter à gauche une série plus courte |
| Sortie | `quantiles` float32 ['lot', 21, 16] : 21 niveaux de quantiles (0.01 à 0.99) pour les 16 pas suivants |
| Lot | lot variable |
| Opérateurs | ONNX standard, opset 18 |

Les niveaux de quantiles, la longueur du contexte et l'horizon sont aussi écrits dans les métadonnées du fichier
(`nelvo.quantiles`, `nelvo.longueur`, `nelvo.horizon`).

## Ce que la conversion change

Exporte le cœur du modèle, une série par ligne, sans covariables ni groupes ; contexte fixe ; un patch de sortie de 16 pas. Les quantiles sont rendus croissants par un maximum sous masque triangulaire, identique au bit près à cummax.

Aucun poids n'a été réentraîné ni modifié en valeur.

## Vérification

Sortie ONNX (ONNX Runtime 1.32.0) comparée à la sortie du code PyTorch d'origine
(PyTorch 2.16.0+cu132) sur 200 séries d'essai variées (marche aléatoire, saison, tendance, niveaux
constants, séries avec trous) :

| Mesure | Valeur |
|---|---|
| Écart relatif maximal | 3.5e-06 |
| Écart relatif médian | 3.3e-07 |
| Seuil fixé avant la mesure | 1e-04 |

Détail dans [fidelite.json](fidelite.json). Reproduire : `python -I outils/exporter.py --famille chronos2 --modele DOSSIER --sortie chronos-2.onnx --verifier 200`.

## Obligations pour redistribuer

Gardez avec le fichier ONNX les fichiers [LICENSE](LICENSE) et [NOTICE](NOTICE).
Signalez que le fichier a été converti. Le fichier est fourni « en l'état », sans garantie (licence Apache 2.0,
sections 7 et 8).
