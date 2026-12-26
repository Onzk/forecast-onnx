<#
Publie chaque modèle ONNX du catalogue dans son propre dépôt Hugging Face (un dépôt par modèle).
Pour chaque modèle, le script :
  1. télécharge le fichier .onnx depuis la version GitHub de forecast-onnx (sauf s'il est déjà là) ;
  2. vérifie son empreinte SHA-256 contre catalogue.json, et s'arrête si elle diffère ;
  3. envoie le dossier du modèle (fiche, LICENSE, NOTICE, fidelite.json, TRAINING_DATA.md, fichier .onnx)
     avec « hf upload », qui crée le dépôt s'il n'existe pas ;
  4. rend le dépôt public avec « hf repos settings ... --public ».
Aucune clé n'est écrite dans ce script : la connexion se fait avec « hf auth login », de façon interactive.

Prérequis : le client hf, installé par exemple avec
  powershell -ExecutionPolicy ByPass -c "irm https://hf.co/cli/install.ps1 | iex"
Usage, depuis le dossier huggingface du dépôt forecast-onnx :
  powershell -ExecutionPolicy ByPass -File .\publier.ps1
  powershell -ExecutionPolicy ByPass -File .\publier.ps1 -Modeles chronos-3-mini,granite-ttm-r2
#>
param(
    [string]$Compte = "iba-technology",
    [string[]]$Modeles = @()
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"  # téléchargements bien plus rapides sous Windows PowerShell 5.1

if (-not (Get-Command hf -ErrorAction SilentlyContinue)) {
    Write-Host "Le client hf est introuvable. Installez-le avec :"
    Write-Host '  powershell -ExecutionPolicy ByPass -c "irm https://hf.co/cli/install.ps1 | iex"'
    exit 1
}

$catalogue = Get-Content -Raw -Encoding UTF8 (Join-Path $PSScriptRoot "..\catalogue.json") | ConvertFrom-Json

Write-Host "Connexion a Hugging Face (le compte $Compte doit avoir le droit d'ecrire) :"
hf auth login
if ($LASTEXITCODE -ne 0) { throw "La connexion a Hugging Face a echoue." }

foreach ($m in $catalogue.modeles) {
    if ($Modeles.Count -gt 0 -and -not ($Modeles -contains $m.nom)) { continue }
    $depot = "$Compte/$($m.nom)-onnx"
    $dossier = Join-Path $PSScriptRoot "$($m.nom)-onnx"
    if (-not (Test-Path (Join-Path $dossier "README.md"))) { throw "Fiche absente : $dossier\README.md" }
    $fichier = Join-Path $dossier $m.fichier

    Write-Host ""
    Write-Host "== $depot"
    $attendu = $m.sha256.ToLowerInvariant()
    $bon = $false
    if (Test-Path $fichier) {
        $bon = ((Get-FileHash -Algorithm SHA256 $fichier).Hash.ToLowerInvariant() -eq $attendu)
    }
    if (-not $bon) {
        Write-Host "Telechargement de $($m.fichier) ($([math]::Round($m.taille / 1MB)) Mo)..."
        Invoke-WebRequest -Uri $m.url -OutFile $fichier -UseBasicParsing
        $obtenu = (Get-FileHash -Algorithm SHA256 $fichier).Hash.ToLowerInvariant()
        if ($obtenu -ne $attendu) {
            Remove-Item $fichier
            throw "Empreinte differente pour $($m.fichier) : attendu $attendu, obtenu $obtenu. Rien n'est envoye."
        }
    }
    Write-Host "Empreinte SHA-256 verifiee : $attendu"

    hf upload $depot $dossier . --commit-message "Conversion ONNX non officielle de $($m.origine.depot), version $($m.nom)-v1"
    if ($LASTEXITCODE -ne 0) { throw "Envoi refuse pour $depot." }
    hf repos settings $depot --public
    if ($LASTEXITCODE -ne 0) { throw "Le depot $depot n'a pas pu etre rendu public." }
    Write-Host "Publie : https://huggingface.co/$depot"
}

Write-Host ""
Write-Host "Termine. Les fichiers .onnx telecharges restent dans les dossiers ; ils ne sont pas suivis par git."
