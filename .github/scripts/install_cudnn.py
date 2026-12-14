#!/usr/bin/env python3
"""Installe cuDNN (archive "redist" officielle NVIDIA) dans un dossier CUDA existant.

cudarc 0.19 (candle 0.11) ne connaît que cuDNN 8.9, 9.10 et 9.21 : on prend 9.21,
qui existe pour CUDA 12 et CUDA 13. En-têtes -> include/, .lib -> lib/x64/, DLL -> bin/.

Usage : install_cudnn.py <version_cudnn> <version_cuda> <dossier_cuda> [plateforme]
Exemple : install_cudnn.py 9.21.1 13.5.0 C:\\cuda\\13.5.0 windows-x86_64
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile

BASE = "https://developer.download.nvidia.com/compute/cudnn/redist/"


def main():
    version, cuda, dest = sys.argv[1], sys.argv[2], sys.argv[3]
    platform = sys.argv[4] if len(sys.argv) > 4 else "windows-x86_64"
    with urllib.request.urlopen(f"{BASE}redistrib_{version}.json") as r:
        manifest = json.load(r)
    variant = "cuda" + cuda.split(".")[0]
    entry = manifest["cudnn"][platform][variant]
    print(f"- cudnn {manifest['cudnn']['version']} ({variant})", flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        archive = os.path.join(tmp, "cudnn.zip")
        print(f"  GET {BASE + entry['relative_path']}", flush=True)
        h = hashlib.sha256()
        with urllib.request.urlopen(BASE + entry["relative_path"]) as r, open(archive, "wb") as f:
            while chunk := r.read(1 << 20):
                h.update(chunk)
                f.write(chunk)
        if h.hexdigest() != entry["sha256"]:
            sys.exit("cuDNN : somme SHA-256 incorrecte")
        out = os.path.join(tmp, "x")
        with zipfile.ZipFile(archive) as z:
            z.extractall(out)

        for sub in ["include", "lib/x64", "bin"]:
            os.makedirs(os.path.join(dest, sub), exist_ok=True)
        for root, _, files in os.walk(out):
            for name in files:
                src = os.path.join(root, name)
                low = name.lower()
                if low.endswith(".h"):
                    shutil.copy2(src, os.path.join(dest, "include", name))
                elif low.endswith(".lib"):
                    shutil.copy2(src, os.path.join(dest, "lib", "x64", name))
                elif low.endswith(".dll"):
                    shutil.copy2(src, os.path.join(dest, "bin", name))
                elif low == "license":
                    shutil.copy2(src, os.path.join(dest, "CUDNN_LICENSE"))

    for required in ["include/cudnn.h", "include/cudnn_version.h", "lib/x64/cudnn.lib"]:
        if not os.path.isfile(os.path.join(dest, required)):
            sys.exit(f"Installation cuDNN incomplète : {required} manquant")
    print(f"cuDNN {version} installé dans {dest}")


if __name__ == "__main__":
    main()
