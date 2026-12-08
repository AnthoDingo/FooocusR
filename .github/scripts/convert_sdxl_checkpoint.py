"""Convert a single-file SDXL checkpoint (A1111/ComfyUI format, e.g. Juggernaut XL)
into the layout FooocusR reads.

Usage: python convert_sdxl_checkpoint.py <checkpoint.safetensors> <output-dir> [shard-size-MB]

Writes (all f16):
  unet-00001.safetensors, unet-00002.safetensors, ...   UNet split in shards
  clip/model.safetensors + clip/tokenizer.json           CLIP ViT-L text encoder
  clip2/model.safetensors + clip2/tokenizer.json         OpenCLIP bigG (with text_projection)
  vae.safetensors                                        madebyollin/sdxl-vae-fp16-fix

The checkpoint file is deleted once loaded, to fit on a CI runner disk.
"""
import os
import shutil
import sys
from pathlib import Path

import torch
from diffusers import StableDiffusionXLPipeline
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file


def f16(state):
    return {k: v.detach().to(torch.float16).contiguous() for k, v in state.items()}


def save_sharded(state, out: Path, prefix: str, max_bytes: int) -> None:
    shard, size, index = {}, 0, 1
    for k in sorted(state):
        t = state[k]
        n = t.numel() * t.element_size()
        if shard and size + n > max_bytes:
            save_file(shard, str(out / f"{prefix}-{index:05d}.safetensors"))
            shard, size, index = {}, 0, index + 1
        shard[k] = t
        size += n
    if shard:
        save_file(shard, str(out / f"{prefix}-{index:05d}.safetensors"))


def main(ckpt: str, out_dir: str, shard_mb: int = 1500) -> None:
    out = Path(out_dir)
    (out / "clip").mkdir(parents=True, exist_ok=True)
    (out / "clip2").mkdir(parents=True, exist_ok=True)

    pipe = StableDiffusionXLPipeline.from_single_file(ckpt, torch_dtype=torch.float16)
    os.remove(ckpt)

    save_sharded(f16(pipe.unet.state_dict()), out, "unet", shard_mb * 1024 * 1024)
    pipe.unet = None
    save_file(f16(pipe.text_encoder.state_dict()), str(out / "clip" / "model.safetensors"))
    state2 = f16(pipe.text_encoder_2.state_dict())
    assert "text_projection.weight" in state2, "text_encoder_2 has no text_projection"
    save_file(state2, str(out / "clip2" / "model.safetensors"))

    shutil.copy(hf_hub_download("openai/clip-vit-large-patch14", "tokenizer.json"), out / "clip" / "tokenizer.json")
    shutil.copy(
        hf_hub_download("laion/CLIP-ViT-bigG-14-laion2B-39B-b160k", "tokenizer.json"), out / "clip2" / "tokenizer.json"
    )
    # VAE numerically stable in f16 (the original SDXL VAE overflows to NaN).
    shutil.copy(
        hf_hub_download("madebyollin/sdxl-vae-fp16-fix", "diffusion_pytorch_model.safetensors"), out / "vae.safetensors"
    )
    for p in sorted(out.rglob("*")):
        if p.is_file():
            print(f"{p.relative_to(out)}  {p.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1500)
