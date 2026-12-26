"""Export de Granite TinyTimeMixer R2 (IBM, Apache 2.0) au format ONNX.

Modèle de 805 280 paramètres, contexte de 512 pas, horizon de 96 pas, une série par ligne (le modèle est publié
pour un canal). Entrée `context` float32 [lot, 512], historique complet sans valeur manquante (le modèle n'en
accepte pas) ; sortie `prevision` float32 [lot, 96], prévision ponctuelle (le modèle n'est pas probabiliste).
La mise à l'échelle (moyenne et écart type de la série) fait partie du graphe.

La vérification compare la sortie ONNX au modèle PyTorch d'origine (granite-tsfm) sur des séries variées sans
trou, et échoue au-delà du seuil (10⁻⁴ en écart relatif par défaut).

Usage :
  python -I exporter_ttm.py --modele DOSSIER --sortie granite-ttm-r2.onnx --verifier 200
"""
import argparse, json, os, sys, time

import numpy as np
import onnx
import onnxruntime as ort
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exporter import reparer_where, series_essai  # noqa: E402


class Coeur(torch.nn.Module):
    def __init__(self, modele):
        super().__init__()
        self.modele = modele

    def forward(self, context):
        return self.modele(past_values=context.unsqueeze(-1)).prediction_outputs[..., 0]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--modele", required=True)
    a.add_argument("--sortie", required=True)
    a.add_argument("--verifier", type=int, default=0)
    a.add_argument("--rapport")
    a.add_argument("--seuil", type=float, default=1e-4)
    a.add_argument("--nom", default="granite-ttm-r2")
    o = a.parse_args()
    from tsfm_public import TinyTimeMixerForPrediction
    modele, info = TinyTimeMixerForPrediction.from_pretrained(o.modele, output_loading_info=True)
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys")):
        sys.exit(f"les poids ne correspondent pas à l'architecture : {info}")
    modele = modele.eval()
    L, H = modele.config.context_length, modele.config.prediction_length
    coeur = Coeur(modele).eval()
    exemple = torch.randn(4, L).cumsum(-1)
    t0 = time.time()
    torch.onnx.export(coeur, (exemple,), o.sortie + ".brut.onnx", input_names=["context"], output_names=["prevision"], opset_version=18, dynamo=True,
                      dynamic_shapes=({0: torch.export.Dim("lot", min=1, max=4096)},))
    m, n = reparer_where(onnx.load(o.sortie + ".brut.onnx"))
    meta = {"nelvo.longueur": str(L), "nelvo.horizon": str(H), "nelvo.famille": "ttm-r2", "nelvo.manquants": "non",
            "nelvo.source": "ibm-granite/granite-timeseries-ttm-r2", "nelvo.licence": "Apache-2.0",
            "forecast-onnx.nom": o.nom, "forecast-onnx.officiel": "non"}
    m.metadata_props.extend([onnx.StringStringEntryProto(key=k, value=v) for k, v in meta.items()])
    onnx.save(m, o.sortie, save_as_external_data=False)
    print(f"export en {time.time() - t0:.1f} s, {n} nœuds réparés")
    if not o.verifier:
        return
    s = ort.InferenceSession(o.sortie, providers=["CPUExecutionProvider"])
    g = np.random.default_rng(1)
    ecarts, relatifs, t_onnx, t_torch, k = [], [], 0.0, 0.0, 0
    for x in series_essai(g, o.verifier * 3, [L, 700, 1500]):
        if len(x) < L or np.isnan(x[-L:]).any():
            continue
        k += 1
        xx = x[-L:][None, :].astype(np.float32)
        t1 = time.perf_counter()
        y = s.run(None, {"context": xx})[0]
        t_onnx += time.perf_counter() - t1
        t1 = time.perf_counter()
        with torch.no_grad():
            r = coeur(torch.from_numpy(xx)).numpy()
        t_torch += time.perf_counter() - t1
        e = np.abs(y - r)
        ecarts.append(float(e.max()))
        relatifs.append(float(e.max()) / (float(np.abs(r).max()) or 1.0))
        if k == o.verifier:
            break
    res = {"series": k, "ecart_absolu_max": max(ecarts), "ecart_relatif_max": max(relatifs), "ecart_relatif_median": float(np.median(relatifs)),
           "ms_par_serie_onnx": 1000 * t_onnx / k, "ms_par_serie_torch": 1000 * t_torch / k, "noeuds_repares": n,
           "onnxruntime": ort.__version__, "torch": torch.__version__, "modele": o.modele, "famille": "ttm-r2", "longueur": L, "horizon": H, "seuil": o.seuil}
    print(json.dumps(res, indent=1))
    if o.rapport:
        json.dump(res, open(o.rapport, "w"), indent=1)
    if res["ecart_relatif_max"] > o.seuil:
        sys.exit("écart trop grand entre ONNX et PyTorch")


if __name__ == "__main__":
    main()
