"""Export des modèles Chronos d'Amazon (Chronos-3, Chronos-2, Chronos-Bolt ; Apache 2.0) au format ONNX.

Exporte le cœur du modèle : une série par ligne, sans covariables ni groupes, sur un contexte de longueur fixe ;
une série plus courte est complétée à gauche par des NaN (valeur manquante), comme le fait le pipeline Python quand
il groupe des séries de longueurs différentes. Entrée `context` float32 [lot, L] ; sortie `quantiles` float32
[lot, Q, H]. Les niveaux de quantiles, L et H sont écrits dans les métadonnées du fichier.

Deux contournements, vérifiés numériquement par --verifier :
- cummax (rendre les quantiles monotones) n'a pas d'équivalent ONNX : remplacé à l'export par un maximum sous
  masque triangulaire, identique au bit près ;
- ONNX Runtime n'implémente pas Where sur des booléens : chaque Where booléen est réécrit en Cast → Where → Cast.

La vérification compare la sortie ONNX à la sortie du modèle PyTorch d'origine sur des séries variées (marche
aléatoire, saison, tendance, niveaux constants, trous) et échoue au-delà de 10⁻⁴ en écart relatif.

Usage :
  python -I exporter.py --modele DOSSIER_OU_DEPOT --famille chronos3 --sortie chronos-3-mini.onnx --verifier 200
"""
import argparse, collections, json, sys, time

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper

_V = collections.namedtuple("V", "values")


def cummax_triangle(self, dim):
    dim = dim % self.dim()
    Q = self.shape[dim]
    x = self.movedim(dim, -1)
    tri = torch.tril(torch.ones(Q, Q, dtype=torch.bool))
    y = torch.where(tri, x.unsqueeze(-2), torch.tensor(float("-inf"), dtype=x.dtype)).amax(-1)
    return _V(y.movedim(-1, dim))


_nanmean, _tnanmean, _cummax = torch.nanmean, torch.Tensor.nanmean, torch.Tensor.cummax


def nanmean_onnx(x, dim=None, keepdim=False, *args, **kwargs):
    """torch.nanmean sans opérateur dédié (l'ancien exportateur ne le connaît pas) : même résultat, calculé par
    une somme sur les valeurs connues divisée par leur nombre."""
    connus = ~torch.isnan(x)
    somme = torch.where(connus, x, torch.zeros_like(x))
    if dim is None:
        return somme.sum() / connus.sum()
    return somme.sum(dim=dim, keepdim=keepdim) / connus.sum(dim=dim, keepdim=keepdim).to(x.dtype)


class Coeur(torch.nn.Module):
    def __init__(self, modele, patchs, famille):
        super().__init__()
        self.modele, self.patchs, self.famille = modele, patchs, famille

    def forward(self, context):
        if self.famille == "bolt":
            return self.modele(context=context).quantile_preds
        return self.modele(context=context, num_output_patches=self.patchs).quantile_preds


def reparer_where(m):
    m = onnx.shape_inference.infer_shapes(m)
    types = {v.name: v.type.tensor_type.elem_type for v in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output)}
    for t in m.graph.initializer:
        types[t.name] = t.data_type
    noeuds, n = [], 0
    for nd in m.graph.node:
        if nd.op_type == "Einsum" and any(types.get(i) == TensorProto.BOOL for i in nd.input):
            # ONNX Runtime refuse Einsum sur des booléens : calcul en float32, résultat reconverti en booléen (> 0)
            entrees = []
            for k, i in enumerate(nd.input):
                if types.get(i) == TensorProto.BOOL:
                    c = f"{nd.name}_f{k}"
                    noeuds.append(helper.make_node("Cast", [i], [c], to=TensorProto.FLOAT, name=c))
                    entrees.append(c)
                else:
                    entrees.append(i)
            sortie = nd.output[0]
            if types.get(sortie) == TensorProto.BOOL:
                f, z = nd.name + "_sf", nd.name + "_zero"
                noeuds += [helper.make_node("Einsum", entrees, [f], name=nd.name, equation=helper.get_attribute_value(nd.attribute[0])),
                           helper.make_node("Constant", [], [z], value=helper.make_tensor(z, TensorProto.FLOAT, [], [0.0]), name=z),
                           helper.make_node("Greater", [f, z], [sortie], name=nd.name + "_gt")]
            else:
                noeuds.append(helper.make_node("Einsum", entrees, [sortie], name=nd.name, equation=helper.get_attribute_value(nd.attribute[0])))
            n += 1
        elif nd.op_type in ("GatherND", "ScatterND") and types.get(nd.input[1]) == TensorProto.INT32:
            # indices en int32 : ONNX Runtime veut des int64 ; même résultat
            c = nd.name + "_idx64"
            entrees = list(nd.input)
            entrees[1] = c
            noeuds += [helper.make_node("Cast", [nd.input[1]], [c], to=TensorProto.INT64, name=c),
                       helper.make_node(nd.op_type, entrees, list(nd.output), name=nd.name, **{a.name: helper.get_attribute_value(a) for a in nd.attribute})]
            n += 1
        elif nd.op_type == "Gather" and types.get(nd.input[1]) in (TensorProto.FLOAT, TensorProto.DOUBLE):
            # indices en flottants (identifiant de jeton créé par torch.zeros) : conversion en entiers, même résultat
            c = nd.name + "_idx64"
            noeuds += [helper.make_node("Cast", [nd.input[1]], [c], to=TensorProto.INT64, name=c),
                       helper.make_node("Gather", [nd.input[0], c], list(nd.output), name=nd.name, **{a.name: helper.get_attribute_value(a) for a in nd.attribute})]
            n += 1
        elif nd.op_type == "Where" and types.get(nd.output[0]) == TensorProto.BOOL:
            ca, cb, o = nd.name + "_a8", nd.name + "_b8", nd.name + "_o8"
            noeuds += [helper.make_node("Cast", [nd.input[1]], [ca], to=TensorProto.UINT8, name=ca),
                       helper.make_node("Cast", [nd.input[2]], [cb], to=TensorProto.UINT8, name=cb),
                       helper.make_node("Where", [nd.input[0], ca, cb], [o], name=nd.name),
                       helper.make_node("Cast", [o], [nd.output[0]], to=TensorProto.BOOL, name=o + "_b")]
            n += 1
        else:
            noeuds.append(nd)
    del m.graph.node[:]
    m.graph.node.extend(noeuds)
    return m, n


def series_essai(g, n, longueurs):
    """Des séries variées : marche aléatoire, saison, tendance, niveaux constants, trous."""
    out = []
    for i in range(n):
        L = int(g.choice(longueurs))
        t = np.arange(L)
        genre = i % 5
        if genre == 0:
            x = g.normal(size=L).cumsum()
        elif genre == 1:
            x = 10 + 3 * np.sin(2 * np.pi * t / 12) + g.normal(scale=0.5, size=L)
        elif genre == 2:
            x = 50 + 0.8 * t + g.normal(scale=2, size=L)
        elif genre == 3:
            x = np.full(L, 7.0) + (g.random(L) < 0.1) * g.normal(scale=3, size=L)
        else:
            x = np.exp(g.normal(size=L).cumsum() * 0.05) * 100
            x[g.random(L) < 0.08] = np.nan
        out.append(x.astype(np.float32))
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--modele")
    a.add_argument("--famille", choices=["chronos3", "chronos2", "bolt"], default="chronos3")
    a.add_argument("--nom", help="identifiant écrit dans les métadonnées, par exemple chronos-3-mini")
    a.add_argument("--seuil", type=float, default=1e-4)
    a.add_argument("--attention", help="implémentation de l'attention à charger (eager pour les modèles T5)")
    a.add_argument("--torchscript", action="store_true", help="ancien exportateur (TorchScript), pour les modèles T5 comme Chronos-Bolt")
    a.add_argument("--aleatoire", help="config.json : poids au hasard, pour vérifier l'export sans le modèle")
    a.add_argument("--sortie", required=True)
    a.add_argument("--patchs", type=int, default=1)
    a.add_argument("--longueur", type=int, default=1024, help="longueur fixe du contexte, multiple de 16")
    a.add_argument("--verifier", type=int, default=0)
    a.add_argument("--rapport", help="fichier JSON des mesures de fidélité")
    o = a.parse_args()
    torch.manual_seed(0)
    if o.aleatoire:
        import chronos.chronos3  # noqa: F401 (enregistre la configuration)
        from chronos.chronos3.model import Chronos3Model
        from transformers import AutoConfig
        cfg = json.load(open(o.aleatoire))
        cfg = AutoConfig.for_model(**{k: v for k, v in cfg.items() if k not in ("architectures", "transformers_version", "dtype")})
        modele = Chronos3Model(cfg).eval()
        quantiles = list(getattr(cfg, "chronos_config", {}).get("quantiles", [])) if isinstance(getattr(cfg, "chronos_config", None), dict) else []
    else:
        from chronos import BaseChronosPipeline
        extra = {"attn_implementation": o.attention} if o.attention else {}
        pipe = BaseChronosPipeline.from_pretrained(o.modele, device_map="cpu", dtype=torch.float32, **extra)
        modele, quantiles = pipe.model.eval(), [float(q) for q in pipe.quantiles]
    coeur = Coeur(modele, o.patchs, o.famille)
    exemple = torch.randn(4, o.longueur).cumsum(-1)
    with torch.no_grad():
        attendu = coeur(exemple)
    torch.Tensor.cummax = cummax_triangle
    if o.famille == "bolt":
        torch.nanmean, torch.Tensor.nanmean = nanmean_onnx, nanmean_onnx
    with torch.no_grad():
        ecart_tri = float((coeur(exemple) - attendu).abs().max())
    t0 = time.time()
    if o.torchscript:
        torch.onnx.export(coeur, (exemple,), o.sortie + ".brut.onnx", input_names=["context"], output_names=["quantiles"], opset_version=18, dynamo=False,
                          dynamic_axes={"context": {0: "lot"}, "quantiles": {0: "lot"}})
    else:
        torch.onnx.export(coeur, (exemple,), o.sortie + ".brut.onnx", input_names=["context"], output_names=["quantiles"], opset_version=18, dynamo=True,
                          dynamic_shapes=({0: torch.export.Dim("lot", min=1, max=4096)},))
    # la vérification se fait contre le modèle d'origine, sans les remplacements faits pour l'export
    torch.Tensor.cummax, torch.nanmean, torch.Tensor.nanmean = _cummax, _nanmean, _tnanmean
    m, n = reparer_where(onnx.load(o.sortie + ".brut.onnx"))
    H = int(attendu.shape[-1])
    meta = {"nelvo.quantiles": json.dumps(quantiles), "nelvo.patchs": str(o.patchs), "nelvo.longueur": str(o.longueur),
            "nelvo.horizon": str(H), "nelvo.famille": o.famille, "nelvo.source": o.modele or "poids au hasard",
            "nelvo.licence": "Apache-2.0", "forecast-onnx.nom": o.nom or "", "forecast-onnx.officiel": "non"}
    m.metadata_props.extend([onnx.StringStringEntryProto(key=k, value=v) for k, v in meta.items()])
    onnx.save(m, o.sortie, save_as_external_data=False)
    print(f"export en {time.time() - t0:.1f} s, {n} Where booléens réparés, écart du cummax triangulaire {ecart_tri:g}")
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
        echelle = float(np.nanmax(np.abs(r))) or 1.0
        relatifs.append(float(np.nanmax(e)) / echelle)
    res = {"series": o.verifier, "ecart_absolu_max": max(ecarts), "ecart_relatif_max": max(relatifs), "ecart_relatif_median": float(np.median(relatifs)),
           "ms_par_serie_onnx": 1000 * t_onnx / o.verifier, "ms_par_serie_torch": 1000 * t_torch / o.verifier, "where_repares": n, "ecart_cummax": ecart_tri,
           "onnxruntime": ort.__version__, "torch": torch.__version__, "modele": o.modele or "poids au hasard", "famille": o.famille, "longueur": o.longueur, "horizon": H, "seuil": o.seuil}
    print(json.dumps(res, indent=1))
    if o.rapport:
        json.dump(res, open(o.rapport, "w"), indent=1)
    if res["ecart_relatif_max"] > o.seuil:
        sys.exit("écart trop grand entre ONNX et PyTorch")


if __name__ == "__main__":
    main()
