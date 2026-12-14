# Auto-test de FooocusR (`--self-test`)

L'auto-test vérifie en une commande que votre build fonctionne sur votre machine :
détection du GPU, petit calcul sur le GPU comparé au CPU, puis une courte génération d'image.
Il ne démarre ni l'API ni l'interface web.

## 1. Télécharger le bon zip

Sur la page GitHub du projet, onglet **Releases**, prenez la dernière **pre-release**
(`vX.Y.N`, N = numéro du build) et téléchargez l'archive adaptée :

| Fichier | Pour qui |
|---|---|
| `fooocusr-windows-x64.zip` | CPU uniquement (lent, sert de référence) |
| `fooocusr-windows-x64-cuda12.zip` | GPU NVIDIA, CUDA **12.x** (driver ≥ 550 recommandé) |
| `fooocusr-windows-x64-cuda13.zip` | GPU NVIDIA, CUDA **13.x** (driver très récent requis) |

Les builds CUDA ciblent les GPU **Turing (RTX 20xx, Quadro RTX, T4) ou plus récents** (sm_75).
Un GPU plus ancien (GTX 10xx, Volta...) produira l'erreur `no kernel image is available`.

Dézippez dans un dossier, par exemple `C:\fooocusr\`.

## 2. Driver NVIDIA

Les zips CUDA **contiennent les DLL du runtime CUDA** (`cudart`, `cublas`, `cublasLt`, `curand`,
`nvrtc`) à côté de `fooocusr.exe` : il n'est **pas nécessaire** d'installer le CUDA Toolkit.
Gardez ces DLL dans le même dossier que l'exe.

Il faut seulement un **driver NVIDIA** assez récent pour la version de CUDA du zip
(`nvidia-smi` affiche en haut à droite la version CUDA maximale supportée par le driver) :

- zip `cuda12` → driver supportant CUDA **12.4** ou plus (driver ≥ 550)
- zip `cuda13` → driver supportant CUDA **13.5** ou plus

La licence NVIDIA de ces DLL est fournie dans `docs/NVIDIA-CUDA-LICENSE.txt`.

## 3. Placer les poids

Indiquez le dossier des modèles avec `--models-dir` (ou `models_dir` dans `config.json`).
Arborescence attendue (format safetensors) :

Stable Diffusion 1.5 / 2.1 (`"sd_version": "v1.5"` ou `"v2.1"`) :

```
models\
  unet.safetensors
  vae.safetensors
  clip\tokenizer.json
  clip\model.safetensors
```

SDXL / SDXL Turbo (`"sd_version": "xl"` ou `"xl_turbo"`) : même chose **plus** le second encodeur :

```
  clip2\tokenizer.json
  clip2\model.safetensors
```

La version se règle dans `config.json` (créé au premier lancement dans le dossier courant).
Sans poids, l'auto-test vérifie quand même le GPU (code de sortie 2).

## 4. Lancer l'auto-test

Dans un terminal (PowerShell) ouvert dans le dossier de `fooocusr.exe` :

```powershell
.\fooocusr.exe --self-test --models-dir C:\chemin\vers\models
```

Options :

- `--self-test-steps N` : nombre d'étapes (défaut 8) ;
- `--self-test-size N` : taille carrée en pixels, multiple de 64 (défaut : 512 pour v1.5 /
  xl_turbo, 768 pour v2.1, 1024 pour xl).

Le test utilise une graine fixe (1234). Pour plus de détails, ajoutez `$env:RUST_LOG="info"`.

Codes de sortie (`echo $LASTEXITCODE`) :

| Code | Signification |
|---|---|
| 0 | Tout est OK (GPU + génération + image valide) |
| 1 | Échec (GPU inutilisable, calcul faux, génération en erreur, image noire/NaN/constante) |
| 2 | GPU OK mais poids absents : génération non testée |

## 5. Ce qu'il faut renvoyer

À côté de `fooocusr.exe`, l'auto-test écrit :

- `selftest-report.txt` : **le rapport à renvoyer** (version, build CUDA, GPU détecté, temps
  de chargement, temps par étape, résultat) ;
- `selftest.png` : l'image générée (une pomme rouge sur une table), à joindre si possible.

Merci d'ajouter aussi la sortie de `nvidia-smi` (modèle du GPU, version du driver) et, en cas
d'échec, tout le texte affiché dans le terminal.

## Erreurs fréquentes

- **DLL introuvable (`cublas64_13.dll`, `curand64_10.dll`, `nvrtc`...)** : les DLL fournies dans
  le zip ont été déplacées ou supprimées — elles doivent rester à côté de `fooocusr.exe`
  (les pre-releases jusqu'à v0.1.0-pre.15 ne les incluaient pas).
- **`no kernel image is available`** : GPU antérieur à Ampere (non supporté par ces builds).
- **Erreur de driver / `CUDA_ERROR_INSUFFICIENT_DRIVER`** : mettre à jour le driver NVIDIA.
- **Mémoire insuffisante (`out of memory`)** : réduire `--self-test-size` (ex. 512 pour SDXL).
