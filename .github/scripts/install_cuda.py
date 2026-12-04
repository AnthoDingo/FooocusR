#!/usr/bin/env python3
"""Installe un CUDA toolkit minimal à partir des archives "redist" officielles NVIDIA.

Fonctionne pour CUDA 12.x et 13.x (l'action Jimver/cuda-toolkit ne couvre pas
toutes les versions récentes, et CUDA 13.5 n'a pas d'installeur réseau Windows).

Usage : install_cuda.py <version> <dossier_destination> [plateforme]
Exemple : install_cuda.py 13.5.0 C:\\cuda windows-x86_64
"""
import json
import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile
import tarfile

BASE = "https://developer.download.nvidia.com/compute/cuda/redist/"

# Paquets nécessaires à candle (kernels nvcc + cudarc : driver, nvrtc, cublas, curand).
# cuda_cccl (12.x) / cccl (13.x) fournit libcu++ (nv/target), inclus par cuda_fp16.h.
# cuda_crt et libnvvm ne sont des paquets séparés qu'à partir de CUDA 13.
PACKAGES = ["cuda_nvcc", "cuda_cccl", "cccl", "cuda_cudart", "cuda_nvrtc", "libcublas", "libcurand", "cuda_crt", "libnvvm"]


def fetch(url, dest):
    print(f"  GET {url}", flush=True)
    with urllib.request.urlopen(url) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)


def extract(archive, tmp):
    if archive.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            z.extractall(tmp)
    else:
        with tarfile.open(archive) as t:
            t.extractall(tmp)
    # Chaque archive contient un unique dossier "<paquet>-<plateforme>-<version>-archive"
    (top,) = [d for d in os.listdir(tmp) if os.path.isdir(os.path.join(tmp, d))]
    return os.path.join(tmp, top)


def main():
    version, dest = sys.argv[1], sys.argv[2]
    platform = sys.argv[3] if len(sys.argv) > 3 else "windows-x86_64"
    with urllib.request.urlopen(f"{BASE}redistrib_{version}.json") as r:
        manifest = json.load(r)

    os.makedirs(dest, exist_ok=True)
    for name in PACKAGES:
        entry = manifest.get(name, {}).get(platform)
        if entry is None:
            print(f"- {name}: absent de CUDA {version} ({platform}), ignoré")
            continue
        print(f"- {name} {manifest[name]['version']}")
        with tempfile.TemporaryDirectory() as tmp:
            archive = os.path.join(tmp, os.path.basename(entry["relative_path"]))
            fetch(BASE + entry["relative_path"], archive)
            out = os.path.join(tmp, "x")
            root = extract(archive, out)
            # Fusionne bin/, include/, lib/, nvvm/... dans le dossier de destination
            shutil.copytree(root, dest, dirs_exist_ok=True)

    for required in ["include/cuda.h", "include/cublas_v2.h", "include/curand.h", "include/nvrtc.h", "include/nv/target"]:
        if not os.path.isfile(os.path.join(dest, required)):
            sys.exit(f"Installation incomplète : {required} manquant")
    print(f"CUDA {version} installé dans {dest}")


if __name__ == "__main__":
    main()
