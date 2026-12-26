"""Export de TimesFM 2.5 (Google Research, 200 M de paramètres, Apache 2.0) au format ONNX.

Exporte le passage unique du décodeur pour un horizon de 128 pas (un patch de sortie, sans décodage
autorégressif) : entrée `context` float32 [lot, L] (L multiple de 32), NaN pour une valeur manquante ou pour
compléter à gauche une série plus courte ; sortie `quantiles` float32 [lot, 9, 128], quantiles 0,1 à 0,9.
La normalisation (statistiques glissantes par patch, RevIN) fait partie du graphe. Les options de
TimesFM_2p5.forecast (normalisation globale des entrées, invariance au signe, correction des croisements de
quantiles, positivité) ne sont pas incluses : le programme qui appelle le modèle peut les ajouter.

La vérification compare la sortie ONNX à TimesFM_2p5_200M_torch_module.decode, le code PyTorch d'origine, sur
des séries variées, et échoue au-delà du seuil (10⁻⁴ en écart relatif par défaut).

Usage :
  python -I exporter_timesfm.py --modele DOSSIER --sortie timesfm-2.5-200m.onnx --verifier 200
"""
import argparse, json, os, sys, time

import numpy as np
import onnx
import onnxruntime as ort
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exporter import reparer_where, series_essai  # noqa: E402

HORIZON = 128
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


class Coeur(torch.nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, context):
        masques = torch.isnan(context)
        entrees = torch.where(masques, torch.zeros_like(context), context)
        sorties, _, _ = self.module.decode(HORIZON, entrees, masques)
        # [lot, patchs, 128, 10] : dernier patch ; indice 0 = prévision ponctuelle, 1 à 9 = quantiles 0,1 à 0,9
        return sorties[:, -1, :, 1:].permute(0, 2, 1)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--modele", required=True, help="dossier contenant model.safetensors")
    a.add_argument("--sortie", required=True)
    a.add_argument("--longueur", type=int, default=1024)
    a.add_argument("--verifier", type=int, default=0)
    a.add_argument("--rapport")
    a.add_argument("--seuil", type=float, default=1e-4)
    a.add_argument("--nom", default="timesfm-2.5-200m")
    o = a.parse_args()
    if o.longueur % 32:
        sys.exit("la longueur doit être un multiple de 32")
    from timesfm.timesfm_2p5.timesfm_2p5_torch import TimesFM_2p5_200M_torch_module
    torch.manual_seed(0)
    module = TimesFM_2p5_200M_torch_module()
    module.load_checkpoint(os.path.join(o.modele, "model.safetensors"))
    module = module.to("cpu").eval()
    module.device = torch.device("cpu")
    coeur = Coeur(module).eval()
    exemple = torch.randn(4, o.longueur).cumsum(-1)
    t0 = time.time()
    torch.onnx.export(coeur, (exemple,), o.sortie + ".brut.onnx", input_names=["context"], output_names=["quantiles"], opset_version=18, dynamo=True,
                      dynamic_shapes=({0: torch.export.Dim("lot", min=1, max=4096)},))
    m, n = reparer_where(onnx.load(o.sortie + ".brut.onnx"))
    meta = {"nelvo.quantiles": json.dumps(QUANTILES), "nelvo.longueur": str(o.longueur), "nelvo.horizon": str(HORIZON),
            "nelvo.famille": "timesfm2.5", "nelvo.source": "google/timesfm-2.5-200m-pytorch", "nelvo.licence": "Apache-2.0",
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
           "onnxruntime": ort.__version__, "torch": torch.__version__, "modele": o.modele, "famille": "timesfm2.5", "longueur": o.longueur,
           "horizon": HORIZON, "seuil": o.seuil}
    print(json.dumps(res, indent=1))
    if o.rapport:
        json.dump(res, open(o.rapport, "w"), indent=1)
    if res["ecart_relatif_max"] > o.seuil:
        sys.exit("écart trop grand entre ONNX et PyTorch")


if __name__ == "__main__":
    main()
