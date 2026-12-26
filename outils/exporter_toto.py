"""Export de Toto 2.0 (Datadog, Apache 2.0) au format ONNX.

Exporte Toto2Model.forecast pour une série par ligne (un seul canal), un horizon de 96 pas décodé en un seul bloc
(sans cache ni retour de la médiane) : entrée `context` float32 [lot, L], NaN pour une valeur manquante ou pour
compléter à gauche une série plus courte ; sortie `quantiles` float32 [lot, 9, 96], quantiles 0,1 à 0,9.
La mise à l'échelle causale par patch fait partie du graphe.

La vérification compare la sortie ONNX à Toto2Model.forecast, le code PyTorch d'origine (paquet toto-2), sur des
séries variées, et échoue au-delà du seuil (10⁻⁴ en écart relatif par défaut).

Usage :
  python -I exporter_toto.py --modele DOSSIER --sortie toto-2.0-22m.onnx --verifier 200
"""
import argparse, json, os, sys, time

import numpy as np
import onnx
import onnxruntime as ort
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exporter import reparer_where, series_essai  # noqa: E402

HORIZON = 96
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


class Coeur(torch.nn.Module):
    def __init__(self, modele):
        super().__init__()
        self.modele = modele

    def forward(self, context):
        cible = context.unsqueeze(1)
        masque = ~torch.isnan(cible)
        cible = torch.where(masque, cible, torch.zeros_like(cible))
        ids = torch.zeros(cible.shape[0], 1, dtype=torch.long)
        q = self.modele.forecast({"target": cible, "target_mask": masque, "series_ids": ids}, horizon=HORIZON,
                                 decode_block_size=768, has_missing_values=True)
        return q[:, :, 0, :].permute(1, 0, 2)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--modele", required=True)
    a.add_argument("--sortie", required=True)
    a.add_argument("--longueur", type=int, default=1024)
    a.add_argument("--verifier", type=int, default=0)
    a.add_argument("--rapport")
    a.add_argument("--seuil", type=float, default=1e-4)
    a.add_argument("--nom", default="toto-2.0-22m")
    o = a.parse_args()
    from toto2 import Toto2Model
    modele = Toto2Model.from_pretrained(o.modele).eval()
    knots = [float(k) for k in modele.output_head.knots]
    if knots != QUANTILES:
        sys.exit(f"niveaux de quantiles inattendus : {knots}")
    coeur = Coeur(modele).eval()
    exemple = torch.randn(4, o.longueur).cumsum(-1)
    t0 = time.time()
    torch.onnx.export(coeur, (exemple,), o.sortie + ".brut.onnx", input_names=["context"], output_names=["quantiles"], opset_version=18, dynamo=True,
                      dynamic_shapes=({0: torch.export.Dim("lot", min=1, max=4096)},))
    m, n = reparer_where(onnx.load(o.sortie + ".brut.onnx"))
    meta = {"nelvo.quantiles": json.dumps(QUANTILES), "nelvo.longueur": str(o.longueur), "nelvo.horizon": str(HORIZON),
            "nelvo.famille": "toto2", "nelvo.source": "Datadog/" + o.nom.replace("toto", "Toto"), "nelvo.licence": "Apache-2.0",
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
           "onnxruntime": ort.__version__, "torch": torch.__version__, "modele": o.modele, "famille": "toto2", "longueur": o.longueur,
           "horizon": HORIZON, "seuil": o.seuil}
    print(json.dumps(res, indent=1))
    if o.rapport:
        json.dump(res, open(o.rapport, "w"), indent=1)
    if res["ecart_relatif_max"] > o.seuil:
        sys.exit("écart trop grand entre ONNX et PyTorch")


if __name__ == "__main__":
    main()
