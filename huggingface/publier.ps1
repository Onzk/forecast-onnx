<#
Publie chaque modèle ONNX du catalogue dans son propre dépôt Hugging Face (un dépôt par modèle).
Pour chaque modèle, le script :
  1. prend le fichier .onnx dans le dossier -Source s'il y est, sinon le télécharge depuis la version GitHub de
     forecast-onnx avec curl.exe (fourni avec Windows 10 et 11), avec reprise et plusieurs essais ; un fichier
     déjà présent et de bonne empreinte n'est pas retéléchargé ;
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
  powershell -ExecutionPolicy ByPass -File .\publier.ps1 -Source D:\onnx   (dossier où sont déjà les .onnx)
#>
param(
    [string]$Compte = "iba-technology",
    [string[]]$Modeles = @(),
    [string]$Source = ""
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

function Get-Empreinte([string]$Chemin) {
    return (Get-FileHash -Algorithm SHA256 $Chemin).Hash.ToLowerInvariant()
}

if (-not (Get-Command curl.exe -ErrorAction SilentlyContinue)) {
    Write-Host "curl.exe est introuvable (il est fourni avec Windows 10 version 1803 et suivantes)."
    exit 1
}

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
    $bon = (Test-Path $fichier) -and ((Get-Empreinte $fichier) -eq $attendu)

    if (-not $bon -and $Source -ne "") {
        $local = Join-Path $Source $m.fichier
        if ((Test-Path $local) -and ((Get-Empreinte $local) -eq $attendu)) {
            Write-Host "Copie depuis $local"
            Copy-Item $local $fichier -Force
            $bon = $true
        } elseif (Test-Path $local) {
            Write-Host "$local a une autre empreinte : il est ignore."
        }
    }

    $essai = 0
    while (-not $bon -and $essai -lt 5) {
        $essai++
        Write-Host "Telechargement de $($m.fichier) ($([math]::Round($m.taille / 1MB)) Mo), essai $essai sur 5..."
        # -L suit la redirection de GitHub, -C - reprend un fichier partiel, --retry relance les coupures.
        & curl.exe -L --fail --retry 5 --retry-delay 5 -C - -o $fichier $m.url
        $code = $LASTEXITCODE
        if ($code -ne 0) {
            Write-Host "curl.exe s'est arrete (code $code) ; nouvel essai, a partir de ce qui est deja recu."
            # reprise impossible (code 33) ou fichier deja a sa taille mais faux : on repart de zero
            if ((Test-Path $fichier) -and (($code -eq 33) -or ((Get-Item $fichier).Length -ge $m.taille))) {
                Remove-Item $fichier
            }
            Start-Sleep -Seconds 5
            continue
        }
        if ((Get-Empreinte $fichier) -eq $attendu) {
            $bon = $true
        } else {
            Write-Host "Empreinte differente apres le telechargement : le fichier est efface et retelecharge."
            Remove-Item $fichier
        }
    }
    if (-not $bon) {
        throw "Impossible d'obtenir $($m.fichier) avec la bonne empreinte ($attendu). Rien n'est envoye pour $depot."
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
