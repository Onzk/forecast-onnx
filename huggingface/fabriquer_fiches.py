"""Fabrique, pour chaque modèle de catalogue.json, le dossier d'un dépôt Hugging Face : la fiche README.md
(en-tête YAML lu par le Hub, puis la fiche du modèle), LICENSE, NOTICE, fidelite.json et, s'il existe,
TRAINING_DATA.md. Le fichier .onnx n'est pas copié ici : publier.ps1 le télécharge depuis la version GitHub
et vérifie son empreinte avant l'envoi.
Usage, depuis la racine du dépôt : python -I huggingface/fabriquer_fiches.py
"""
import json
import pathlib
import shutil

COMPTE = "iba-technology"
RACINE = pathlib.Path(__file__).resolve().parent.parent
SORTIE = RACINE / "huggingface"
GITHUB = "https://github.com/Onzk/forecast-onnx"

# Mots-clés de recherche propres à chaque famille, en plus des mots communs.
FAMILLES = {
    "chronos": ["chronos", "amazon"],
    "timesfm": ["timesfm", "google"],
    "granite": ["granite", "tinytimemixer", "ttm", "ibm"],
    "toto": ["toto", "datadog"],
    "t0": ["t0", "the-forecasting-company"],
}


def nom_depot(m):
    return f"{m['nom']}-onnx"


def mots_cles(m):
    tags = ["onnx", "onnxruntime", "time-series", "forecasting", "time-series-forecasting", "zero-shot", "nelvo"]
    for prefixe, mots in FAMILLES.items():
        if m["nom"].startswith(prefixe):
            tags += mots
    return tags


def en_tete(m):
    lignes = [
        "---",
        f"license: {m['origine']['licence']}",
        f"base_model: {m['origine']['depot']}",
        "library_name: onnx",
        "pipeline_tag: time-series-forecasting",
        "tags:",
    ] + [f"- {t}" for t in mots_cles(m)] + ["---", ""]
    return "\n".join(lignes)


def exemple(m):
    entree, sortie = m["entree"], m["sortie"]
    n = m["longueur"]
    lot = "1" if entree["forme"][0] == 1 else "1  # any batch size"
    if m.get("manquants"):
        prepa = (
            f"x = np.full(({lot.split()[0]}, {n}), np.nan, dtype=np.float32)  # NaN = missing or left padding\n"
            f"x[0, -len(series):] = series[-{n}:]"
        )
    else:
        prepa = (
            f"# this model needs a full history of {n} values, without missing values\n"
            f"x = np.asarray(series[-{n}:], dtype=np.float32).reshape(1, {n})"
        )
    forme = ", ".join(str(d) if isinstance(d, int) else "batch" for d in sortie["forme"])
    return f"""```python
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

path = hf_hub_download("{COMPTE}/{nom_depot(m)}", "{m['fichier']}")
session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])

series = np.sin(np.arange({n + 100}) / 10)  # your history, most recent value last
{prepa}
out = session.run(None, {{"{entree['nom']}": x}})[0]  # {sortie['nom']}: ({forme})
```"""


def fiche(m):
    dossier = RACINE / m["fiche"]
    corps = (dossier).read_text(encoding="utf-8")
    titre, _, reste = corps.partition("\n")
    reste = reste.replace(
        "Reproduire : `python -I outils/",
        f"Reproduire avec le script du dépôt [{GITHUB.split('/', 3)[3]}]({GITHUB}) : `python -I outils/",
    )
    editeur = m["editeur"]
    origine = m["origine"]["depot"]
    taille_mo = round(m["taille"] / 1e6)
    anglais = f"""{titre}

> **Unofficial conversion.** This is an ONNX export of [{origine}](https://huggingface.co/{origine}), published by
> {editeur} under the Apache 2.0 license. {editeur} did not produce, check or endorse this file. The original model
> remains the reference.

- **File:** `{m['fichier']}` ({taille_mo} MB), SHA-256 `{m['sha256']}`
- **Fidelity:** compared with the original PyTorch code on {m['fidelite']['series']} test series, maximum relative
  difference {m['fidelite']['ecart_relatif_max']:.1e} (threshold set before measuring: {m['fidelite']['seuil']:.0e}).
- **Source and tools:** [{GITHUB.split('/', 3)[3]}]({GITHUB}), version `{m['nom']}-v1`. Used by the Nelvo DDV desktop
  application, which runs it offline with ONNX Runtime.

## Usage with ONNX Runtime

{exemple(m)}

The details below are in French.
"""
    return en_tete(m) + anglais + reste


def main():
    catalogue = json.loads((RACINE / "catalogue.json").read_text(encoding="utf-8"))
    for m in catalogue["modeles"]:
        cible = SORTIE / nom_depot(m)
        cible.mkdir(parents=True, exist_ok=True)
        (cible / "README.md").write_text(fiche(m), encoding="utf-8")
        source = (RACINE / m["fiche"]).parent
        for nom in ("LICENSE", "NOTICE", "fidelite.json", "TRAINING_DATA.md"):
            if (source / nom).exists():
                shutil.copyfile(source / nom, cible / nom)
        print(f"{COMPTE}/{nom_depot(m)}")


if __name__ == "__main__":
    main()
