# forecast-onnx

Modèles de prévision de séries temporelles convertis au format [ONNX](https://onnx.ai/), pour les exécuter
partout où tourne [ONNX Runtime](https://onnxruntime.ai/) (C, C++, C#, Go, Java, JavaScript, Python, Rust…),
sans PyTorch ni GPU. Seuls des modèles dont la licence permet l'usage commercial sont publiés ici.

> **Conversions non officielles.** Aucun des éditeurs d'origine (Amazon, Google Research, IBM, Datadog,
> The Forecasting Company) n'a produit, vérifié, approuvé ou soutenu ces fichiers. Les noms des modèles et des
> entreprises sont des marques de leurs détenteurs, cités pour identifier l'origine de chaque modèle. Voir
> [NOTICE](NOTICE).

*English summary: unofficial ONNX conversions of commercially licensed time-series forecasting foundation models
(all Apache 2.0), each checked against the original PyTorch code before release. The original publishers did not
produce, review or endorse these files.*

## Catalogue

| Fichier | Modèle d'origine | Éditeur | Taille | Contexte | Horizon | Sortie | Valeurs manquantes | Écart max. |
|---|---|---|---|---|---|---|---|---|
| [chronos-3-tiny](modeles/chronos-3-tiny/README.md) | Chronos-3 tiny | Amazon | 70 Mo | 1024 | 16 | 103 quantiles | oui | 3e-06 |
| [chronos-3-mini](modeles/chronos-3-mini/README.md) | Chronos-3 mini | Amazon | 135 Mo | 1024 | 16 | 103 quantiles | oui | 3e-06 |
| [chronos-3-small](modeles/chronos-3-small/README.md) | Chronos-3 small | Amazon | 479 Mo | 1024 | 16 | 103 quantiles | oui | 2e-06 |
| [chronos-2](modeles/chronos-2/README.md) | Chronos-2 | Amazon | 481 Mo | 1024 | 16 | 21 quantiles | oui | 3e-06 |
| [chronos-bolt-small](modeles/chronos-bolt-small/README.md) | Chronos-Bolt small | Amazon | 193 Mo | 2048 | 64 | 9 quantiles | oui | 2e-06 |
| [timesfm-2.5-200m](modeles/timesfm-2.5-200m/README.md) | TimesFM 2.5 (200 M) | Google Research | 816 Mo | 1024 | 128 | 9 quantiles | oui | 6e-06 |
| [granite-ttm-r2](modeles/granite-ttm-r2/README.md) | Granite TinyTimeMixer R2 | IBM | 4 Mo | 512 | 96 | valeur | non | 2e-06 |
| [toto-2.0-22m](modeles/toto-2.0-22m/README.md) | Toto 2.0 (22 M) | Datadog | 109 Mo | 1024 | 96 | 9 quantiles | oui | 2e-05 |
| [t0-gamma](modeles/t0-gamma/README.md) | t0-gamma | The Forecasting Company | 1.03 Go | 1024 | 64 | 9 quantiles | oui | 4e-06 |

Tous les modèles d'origine sont sous licence Apache 2.0. Chaque dossier `modeles/<nom>/` contient la fiche du
modèle, sa licence, son avis (NOTICE), la mesure de fidélité et, pour Chronos-3, l'inventaire des données
d'entraînement. Le fichier [catalogue.json](catalogue.json) donne les mêmes informations sous forme lisible par
un programme : adresse, empreinte SHA-256, forme des entrées et sorties, niveaux de quantiles, origine.

« Écart max. » est l'écart relatif maximal entre la sortie ONNX et celle du code PyTorch d'origine, sur 200 séries
d'essai. Le seuil d'acceptation, fixé avant la mesure, est de 10⁻⁴ : un modèle qui le dépasse n'est pas publié.

## Téléchargement

Chaque fichier ONNX est une pièce de la version `<nom>-v1` :

```
https://github.com/Onzk/forecast-onnx/releases/download/<nom>-v1/<nom>.onnx
```

Vérifiez toujours l'empreinte SHA-256 indiquée dans la fiche ou dans `catalogue.json` avant d'utiliser un fichier.

## Utilisation

Tous les modèles prennent une entrée `context` float32 de forme `[lot, L]` : les `L` dernières valeurs d'une série
par ligne, la plus récente en dernier. Quand le modèle accepte des valeurs manquantes, une série plus courte que
`L` est complétée à gauche par des NaN. La sortie est `quantiles` `[lot, Q, H]` (Q niveaux de quantiles, H pas),
sauf pour Granite TTM, qui donne `prevision` `[lot, H]`. La mise à l'échelle des séries est faite dans le
graphe : les valeurs s'entrent et sortent dans leurs unités d'origine.

```python
import json, numpy as np, onnxruntime as ort

session = ort.InferenceSession("chronos-3-mini.onnx", providers=["CPUExecutionProvider"])
meta = session.get_modelmeta().custom_metadata_map
L, niveaux = int(meta["nelvo.longueur"]), json.loads(meta["nelvo.quantiles"])

serie = np.random.randn(300).cumsum().astype(np.float32)
x = np.full((1, L), np.nan, np.float32)
x[0, -len(serie):] = serie[-L:]
quantiles = session.run(None, {"context": x})[0]          # [1, Q, H]
mediane = quantiles[0, niveaux.index(0.5)]                 # H pas
```

Les fiches de chaque modèle disent ce que l'export laisse au programme appelant (par exemple, pour Chronos-3,
la moyenne symétrique et le rééchantillonnage des contextes courts faits par le pipeline Python d'origine).

## Méthode

1. Les poids sont téléchargés au commit indiqué dans la fiche, et leur empreinte est comparée à celle que publie
   Hugging Face.
2. Le modèle est exporté avec `torch.onnx` (opset 18). Les opérations sans équivalent dans ONNX Runtime sont
   remplacées par des formes équivalentes, listées dans chaque fiche (section « Ce que la conversion change »).
3. La sortie ONNX est comparée à celle du code PyTorch d'origine, non modifié, sur 200 séries variées : marche
   aléatoire, saison, tendance, niveaux constants, séries avec trous. L'export échoue au-delà de 10⁻⁴ en écart
   relatif.

Les scripts sont dans [outils/](outils), et les versions utilisées dans [outils/versions.txt](outils/versions.txt).

## Modèles écartés

- **Granite TinyTimeMixer R3** (IBM, Apache 2.0) : la bibliothèque publique granite-tsfm 0.3.12 ne charge pas
  ses poids (255 paramètres manquants, 468 inattendus). Il sera ajouté quand IBM publiera le code correspondant.
- **TimesFM 3, Moirai, TiRex (version 1), Timestral** : licences qui interdisent l'usage commercial ou ne le permettent pas
  clairement.

## Licence

Le contenu propre au dépôt (scripts, documentation, catalogue) est sous licence Apache 2.0 ([LICENSE](LICENSE)).
Chaque modèle converti reste sous la licence de son éditeur d'origine, jointe dans son dossier : gardez-la, avec
son avis (NOTICE), à chaque redistribution. Les fichiers sont fournis « en l'état », sans garantie d'aucune sorte.
