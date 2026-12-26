"""Export de t0-gamma (The Forecasting Company, Apache 2.0) au format ONNX.

Exporte T0Forecaster.predict pour une série, sans covariables, sur un horizon de 64 pas : entrée
`context` float32 [1, L] (lot fixé à 1 : le code d'origine en dépend des données), NaN pour une valeur manquante ou pour compléter à gauche une série plus courte ;
sortie `quantiles` float32 [1, 9, 64], quantiles 0,1 à 0,9.

La vérification compare la sortie ONNX à T0Forecaster.predict, le code PyTorch d'origine (paquet tfc-t0), sur
des séries variées, et échoue au-delà du seuil (10⁻⁴ en écart relatif par défaut).

Usage :
  python -I exporter_t0.py --modele DOSSIER --sortie t0-gamma.onnx --verifier 200
"""
import argparse, json, os, sys, time

import numpy as np
import onnx
import onnxruntime as ort
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exporter import reparer_where, series_essai  # noqa: E402

HORIZON = 64
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


class Coeur(torch.nn.Module):
    def __init__(self, modele):
        super().__init__()
        self.modele = modele

    def forward(self, context):
        sortie = self.modele.predict(context, horizon=HORIZON, quantile_levels=QUANTILES)
        return sortie.quantiles.permute(0, 2, 1)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--modele", required=True)
    a.add_argument("--sortie", required=True)
    a.add_argument("--longueur", type=int, default=1024)
    a.add_argument("--verifier", type=int, default=0)
    a.add_argument("--rapport")
    a.add_argument("--seuil", type=float, default=1e-4)
    a.add_argument("--nom", default="t0-gamma")
    o = a.parse_args()
    from t0 import T0Forecaster
    modele = T0Forecaster.from_pretrained(o.modele).eval()
    coeur = Coeur(modele).eval()
    # le lot dépend des données dans le code d'origine : l'export le fixe à 1 (une série par appel)
    exemple = torch.randn(1, o.longueur).cumsum(-1)
    # Patcher.context_end lit le masque sur l'hôte (bool(...)) pour trouver le début de la région à prévoir : ici
    # elle commence toujours après les L pas du contexte, ce que le paquet prévoit de passer dans un graphe
    # compilé. Remplacé pendant l'export seulement ; la vérification utilise le code d'origine.
    from t0.patcher import Patcher
    import t0.forecaster as tf
    origine, origine_san = Patcher.context_end, tf.sanitize_predictions
    Patcher.context_end = lambda self, series: o.longueur
    # sanitize_predictions compte les valeurs non finies sur l'hôte pour les journaliser ; même remplacement par 0
    # sans ce compte.
    tf.sanitize_predictions = lambda p: torch.where(torch.isfinite(p.float()), p.float(), torch.zeros_like(p.float()))
    t0 = time.time()
    torch.onnx.export(coeur, (exemple,), o.sortie + ".brut.onnx", input_names=["context"], output_names=["quantiles"], opset_version=18, dynamo=True)
    Patcher.context_end, tf.sanitize_predictions = origine, origine_san
    m, n = reparer_where(onnx.load(o.sortie + ".brut.onnx"))
    meta = {"nelvo.quantiles": json.dumps(QUANTILES), "nelvo.longueur": str(o.longueur), "nelvo.horizon": str(HORIZON),
            "nelvo.famille": "t0", "nelvo.source": "theforecastingcompany/t0-gamma", "nelvo.licence": "Apache-2.0",
            "forecast-onnx.nom": o.nom, "forecast-onnx.officiel": "non"}
    m.metadata_props.extend([onnx.StringStringEntryProto(key=k, value=v) for k, v in meta.items()])
    onnx.save(m, o.sortie, save_as_external_data=False)
    print(f"export en {time.time() - t0:.1f} s, {n} nœuds réparés")
    if not o.verifier:
        return
    s = ort.InferenceSession(o.sortie, providers=["CPUExecutionProvider"])
    g = np.random.default_rng(1)
    ecarts, relatifs, t_onnx, t_torch = [], [], 0.0, 0.0
    for x in series_essai(g, o.verifier, [24, 60, 128, 300, 700, 1500]):
        xx = np.full((1, o.longueur), np.nan, np.float32)
        x = x[-o.longueur:]
        xx[0, -len(x):] = x
        t1 = time.perf_counter()
        y = s.run(None, {"context": xx})[0]
        t_onnx += time.perf_counter() - t1
        t1 = time.perf_counter()
        with torch.no_grad():
            r = coeur(torch.from_numpy(xx)).numpy()
        t_torch += time.perf_counter() - t1
        e = np.abs(y - r)
        ecarts.append(float(np.nanmax(e)))
        relatifs.append(float(np.nanmax(e)) / (float(np.nanmax(np.abs(r))) or 1.0))
    res = {"series": o.verifier, "ecart_absolu_max": max(ecarts), "ecart_relatif_max": max(relatifs), "ecart_relatif_median": float(np.median(relatifs)),
           "ms_par_serie_onnx": 1000 * t_onnx / o.verifier, "ms_par_serie_torch": 1000 * t_torch / o.verifier, "noeuds_repares": n,
           "onnxruntime": ort.__version__, "torch": torch.__version__, "modele": o.modele, "famille": "t0", "longueur": o.longueur,
           "horizon": HORIZON, "seuil": o.seuil}
    print(json.dumps(res, indent=1))
    if o.rapport:
        json.dump(res, open(o.rapport, "w"), indent=1)
    if res["ecart_relatif_max"] > o.seuil:
        sys.exit("écart trop grand entre ONNX et PyTorch")


if __name__ == "__main__":
    main()
