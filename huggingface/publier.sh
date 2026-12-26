#!/usr/bin/env bash
# Publie chaque modèle ONNX du catalogue dans son propre dépôt Hugging Face (un dépôt par modèle).
#
# Pour chaque modèle, le script :
#   1. cherche le fichier .onnx dans DOSSIER (DOSSIER/<fichier>.onnx ou DOSSIER/<nom>/<fichier>.onnx) ; s'il est
#      livré en morceaux (DOSSIER/<fichier>.onnx.part00, part01...), il le recolle d'abord ;
#   2. vérifie son empreinte SHA-256 contre catalogue.json ; si elle diffère, le modèle n'est pas envoyé ;
#   3. envoie le fichier .onnx, puis la fiche (README.md, LICENSE, NOTICE, fidelite.json, TRAINING_DATA.md),
#      avec « hf upload », qui crée le dépôt s'il n'existe pas ;
#   4. rend le dépôt public avec « hf repos settings ... --public ».
# Un modèle publié est noté dans huggingface/.etat/ : relancer le script reprend aux modèles restants
# (option --tout pour tout renvoyer).
# Aucune clé n'est écrite dans ce script : la connexion se fait avec « hf auth login », de façon interactive.
#
# Prérequis : bash, python3, sha256sum et le client hf
#   (pip install -U huggingface_hub, qui fournit la commande hf).
# Usage, depuis la racine du dépôt forecast-onnx :
#   bash huggingface/publier.sh DOSSIER                      # les neuf modèles
#   bash huggingface/publier.sh DOSSIER chronos-3-mini t0-gamma
#   bash huggingface/publier.sh --tout DOSSIER               # renvoie aussi les modèles déjà publiés
set -euo pipefail

COMPTE="${COMPTE_HF:-iba-technology}"
ICI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CATALOGUE="$ICI/../catalogue.json"
ETAT="$ICI/.etat"

tout=0
if [[ "${1:-}" == "--tout" ]]; then tout=1; shift; fi
if [[ $# -lt 1 ]]; then
  sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
  exit 2
fi
dossier="$(cd "$1" && pwd)"
shift
choix=("$@")

for outil in python3 sha256sum hf; do
  if ! command -v "$outil" >/dev/null 2>&1; then
    echo "Outil introuvable : $outil" >&2
    [[ "$outil" == hf ]] && echo "Installez-le avec : pip install -U huggingface_hub" >&2
    exit 1
  fi
done

echo "Connexion à Hugging Face (le compte $COMPTE doit avoir le droit d'écrire) :"
hf auth login
mkdir -p "$ETAT"

echecs=()
# une ligne par modèle : nom, fichier, empreinte, dépôt d'origine
while IFS=$'\t' read -r nom fichier attendu origine; do
  if [[ ${#choix[@]} -gt 0 ]] && [[ ! " ${choix[*]} " == *" $nom "* ]]; then continue; fi
  depot="$COMPTE/$nom-onnx"
  fiche="$ICI/$nom-onnx"
  echo
  echo "== $depot"
  if [[ $tout -eq 0 && -f "$ETAT/$nom" ]] && [[ "$(cat "$ETAT/$nom")" == "$attendu" ]]; then
    echo "Déjà publié (supprimez $ETAT/$nom ou utilisez --tout pour le renvoyer)."
    continue
  fi
  if [[ ! -f "$fiche/README.md" ]]; then
    echo "Fiche absente : $fiche/README.md" >&2; echecs+=("$nom"); continue
  fi
  chemin=""
  for essai in "$dossier/$fichier" "$dossier/$nom/$fichier"; do
    if [[ -f "$essai" ]]; then chemin="$essai"; break; fi
  done
  if [[ -z "$chemin" ]] && compgen -G "$dossier/$fichier.part*" >/dev/null; then
    # fichier livré en morceaux (fichier.onnx.part00, part01...) : on le recolle dans l'ordre
    echo "Recollage des morceaux de $fichier..."
    cat "$dossier/$fichier".part* > "$dossier/$fichier.recolle"
    mv "$dossier/$fichier.recolle" "$dossier/$fichier"
    chemin="$dossier/$fichier"
  fi
  if [[ -z "$chemin" ]]; then
    echo "Fichier introuvable : $dossier/$fichier" >&2; echecs+=("$nom"); continue
  fi
  obtenu="$(sha256sum "$chemin" | cut -d' ' -f1)"
  if [[ "$obtenu" != "$attendu" ]]; then
    echo "Empreinte différente pour $chemin : attendu $attendu, obtenu $obtenu. Rien n'est envoyé." >&2
    echecs+=("$nom"); continue
  fi
  echo "Empreinte SHA-256 vérifiée : $attendu"
  message="Conversion ONNX non officielle de $origine, version $nom-v1"
  if hf upload "$depot" "$chemin" "$fichier" --commit-message "$message (fichier)" \
     && hf upload "$depot" "$fiche" . --commit-message "$message (fiche, licence et avis)" \
     && hf repos settings "$depot" --public; then
    echo "$attendu" > "$ETAT/$nom"
    echo "Publié : https://huggingface.co/$depot"
  else
    echo "Envoi interrompu pour $depot : relancez le script pour reprendre." >&2
    echecs+=("$nom")
  fi
done < <(python3 -I -c '
import json, sys
for m in json.load(open(sys.argv[1], encoding="utf-8"))["modeles"]:
    print("\t".join([m["nom"], m["fichier"], m["sha256"], m["origine"]["depot"]]))
' "$CATALOGUE")

echo
if [[ ${#echecs[@]} -gt 0 ]]; then
  echo "Non publiés : ${echecs[*]}. Relancez le script après correction ; les modèles déjà publiés sont sautés." >&2
  exit 1
fi
echo "Terminé."
