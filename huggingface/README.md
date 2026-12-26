# Publication sur Hugging Face

Chaque modèle de ce dépôt a son propre dépôt sur Hugging Face, sous le compte `iba-technology`, pour que sa fiche
déclare un seul modèle d'origine (`base_model`) et que la conversion apparaisse dans l'arbre de ce modèle
([fiches de modèle](https://huggingface.co/docs/hub/model-cards)).

| Dépôt Hugging Face | Modèle d'origine |
|---|---|
| `iba-technology/chronos-3-tiny-onnx` | `amazon/chronos-3-tiny` |
| `iba-technology/chronos-3-mini-onnx` | `amazon/chronos-3-mini` |
| `iba-technology/chronos-3-small-onnx` | `amazon/chronos-3-small` |
| `iba-technology/chronos-2-onnx` | `amazon/chronos-2` |
| `iba-technology/chronos-bolt-small-onnx` | `amazon/chronos-bolt-small` |
| `iba-technology/timesfm-2.5-200m-onnx` | `google/timesfm-2.5-200m-pytorch` |
| `iba-technology/granite-ttm-r2-onnx` | `ibm-granite/granite-timeseries-ttm-r2` |
| `iba-technology/toto-2.0-22m-onnx` | `Datadog/Toto-2.0-22m` |
| `iba-technology/t0-gamma-onnx` | `theforecastingcompany/t0-gamma` |

Les neuf identifiants d'origine ont été vérifiés sur l'API de Hugging Face le 26 décembre 2026, tous sous licence
Apache 2.0.

## Contenu de chaque dossier

- `README.md` : la fiche. En-tête YAML (`license`, `base_model`, `library_name: onnx`,
  `pipeline_tag: time-series-forecasting`, `tags`), résumé en anglais avec la mention « Unofficial conversion »,
  l'empreinte, la fidélité et un exemple ONNX Runtime, puis la fiche complète en français.
- `LICENSE`, `NOTICE`, `fidelite.json` et, pour Chronos-3, `TRAINING_DATA.md` (sources des données d'entraînement).
- Le fichier `.onnx` n'est pas suivi par git : `publier.ps1` le télécharge depuis la version GitHub et vérifie son
  empreinte avant l'envoi.

`base_model_relation` n'est pas écrit : la documentation ne donne que `adapter`, `merge`, `quantized` et `finetune`,
et aucune ne décrit un simple changement de format. Après l'envoi, regarder comment le Hub classe la conversion dans
l'arbre du modèle d'origine.

Les exemples de code des neuf fiches ont été exécutés sur les vrais fichiers ONNX (ONNX Runtime 1.32.0) le
26 décembre 2026 : chacun rend la sortie de la forme annoncée.

## Publier, sous Linux (par exemple sur un serveur)

1. Installer le client `hf` : `pip install -U huggingface_hub`
   ([documentation](https://huggingface.co/docs/huggingface_hub/guides/cli)).
2. Placer les neuf fichiers `.onnx` dans un dossier, soit directement (`DOSSIER/chronos-3-mini.onnx`), soit un
   sous-dossier par modèle (`DOSSIER/chronos-3-mini/chronos-3-mini.onnx`).
3. Depuis la racine du dépôt : `bash huggingface/publier.sh DOSSIER`.
   Le script demande la connexion (`hf auth login`), vérifie l'empreinte de chaque fichier contre `catalogue.json`,
   envoie le fichier puis la fiche, et rend le dépôt public. Un fichier dont l'empreinte diffère n'est pas envoyé.
   Pour quelques modèles seulement : `bash huggingface/publier.sh DOSSIER chronos-3-mini t0-gamma`.
4. Relancer la même commande reprend aux modèles restants : chaque modèle publié est noté dans
   `huggingface/.etat/` (non suivi par git). `--tout` renvoie aussi les modèles déjà publiés.

## Publier, sous Windows

1. Installer le client `hf` :
   `powershell -ExecutionPolicy ByPass -c "irm https://hf.co/cli/install.ps1 | iex"`
   ([documentation](https://huggingface.co/docs/huggingface_hub/guides/cli)).
2. Depuis ce dossier : `powershell -ExecutionPolicy ByPass -File .\publier.ps1`.
   Le script demande la connexion (`hf auth login`, dans le navigateur ou par jeton collé), puis envoie les neuf
   modèles l'un après l'autre (3,3 Go au total). Pour en envoyer seulement certains :
   `.\publier.ps1 -Modeles chronos-3-mini,granite-ttm-r2`.
3. Relancer le script reprend sans tout retélécharger : un fichier déjà présent et de bonne empreinte est gardé.

Pour refaire les fiches après un changement du catalogue : `python -I huggingface/fabriquer_fiches.py`, depuis la
racine du dépôt.
