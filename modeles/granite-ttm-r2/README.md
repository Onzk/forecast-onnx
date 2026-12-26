# granite-ttm-r2

> **Conversion non officielle.** Ce fichier ONNX est une conversion du modèle **Granite TinyTimeMixer R2** publié par
> **IBM**. IBM ne l'a ni produit, ni vérifié, ni approuvé. Le modèle d'origine reste
> la référence.

## Origine

| | |
|---|---|
| Modèle d'origine | [ibm-granite/granite-timeseries-ttm-r2](https://huggingface.co/ibm-granite/granite-timeseries-ttm-r2) |
| Éditeur | IBM |
| Licence | Apache 2.0 (fichier [LICENSE](LICENSE)) |
| Commit d'origine | `d6a79570cac0f33d526601cd3a0fc7c80a8f9a2f` |
| Poids d'origine (`model.safetensors`), SHA-256 | `a706726a7eb01bbcb42994b7dcb3c06ea9557898dbae8d480eb04fe8ccb89710` |
| Paramètres | 805 280 |

## Fichier

| | |
|---|---|
| Fichier | `granite-ttm-r2.onnx` (4 Mo), pièce de la version `granite-ttm-r2-v1` |
| SHA-256 | `40e77cba2d677b1851b55b6ba2327f1668f0da65700c56035afacb26ba84f7da` |
| Entrée | `context` float32 ['lot', 512] : les 512 dernières valeurs, la plus récente en dernier ; historique complet, sans valeur manquante |
| Sortie | `prevision` float32 ['lot', 96] : prévision ponctuelle des 96 pas suivants |
| Lot | lot variable |
| Opérateurs | ONNX standard, opset 18 |

Les niveaux de quantiles, la longueur du contexte et l'horizon sont aussi écrits dans les métadonnées du fichier
(`nelvo.quantiles`, `nelvo.longueur`, `nelvo.horizon`).

## Ce que la conversion change

Exporte le modèle complet (mise à l'échelle comprise) pour un canal ; contexte de 512 pas ; horizon de 96 pas. Le modèle ne gère pas les valeurs manquantes et ne donne qu'une prévision ponctuelle.

Aucun poids n'a été réentraîné ni modifié en valeur.

## Vérification

Sortie ONNX (ONNX Runtime 1.32.0) comparée à la sortie du code PyTorch d'origine
(PyTorch 2.16.0+cu132) sur 200 séries d'essai variées (marche aléatoire, saison, tendance, niveaux
constants) :

| Mesure | Valeur |
|---|---|
| Écart relatif maximal | 2.0e-06 |
| Écart relatif médian | 2.5e-07 |
| Seuil fixé avant la mesure | 1e-04 |

Détail dans [fidelite.json](fidelite.json). Reproduire : `python -I outils/exporter_ttm.py --modele DOSSIER --sortie granite-ttm-r2.onnx --verifier 200`.

## Obligations pour redistribuer

Gardez avec le fichier ONNX les fichiers [LICENSE](LICENSE) et [NOTICE](NOTICE).
Signalez que le fichier a été converti. Le fichier est fourni « en l'état », sans garantie (licence Apache 2.0,
sections 7 et 8).
