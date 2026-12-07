"""Convert a Helsinki-NLP opus-mt (Marian) model to the files FooocusR reads.

Usage: python convert_marian.py <hf-model-id> <output-dir>

Writes model.safetensors, config.json, tokenizer-source.json and
tokenizer-target.json (HF `tokenizers` Unigram models built from the
SentencePiece files and vocab.json), then checks the tokenizers against the
reference (slow) MarianTokenizer.
"""
import json
import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import save_file
from sentencepiece import sentencepiece_model_pb2 as pb
from tokenizers import Regex, Tokenizer, decoders, normalizers, pre_tokenizers
from tokenizers.models import Unigram
from transformers import MarianMTModel, MarianTokenizer


def build_tokenizer(spm_path: Path, vocab: dict) -> Tokenizer:
    proto = pb.ModelProto()
    proto.ParseFromString(spm_path.read_bytes())
    size = max(vocab.values()) + 1
    pieces = [("<NIL>", -100.0)] * size
    for p in proto.pieces:
        if p.piece in vocab:
            pieces[vocab[p.piece]] = (p.piece, p.score)
    for special in ("</s>", "<unk>", "<pad>"):
        if special in vocab:
            pieces[vocab[special]] = (special, 0.0)
    tok = Tokenizer(Unigram(pieces, unk_id=vocab["<unk>"], byte_fallback=False))
    norm = [normalizers.Replace(Regex(" {2,}"), " ")]
    if proto.normalizer_spec.precompiled_charsmap:
        norm.insert(0, normalizers.Precompiled(proto.normalizer_spec.precompiled_charsmap))
    tok.normalizer = normalizers.Sequence(norm)
    tok.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always")
    tok.decoder = decoders.Metaspace(replacement="▁", prepend_scheme="always")
    return tok


def legacy_metaspace(path: Path) -> None:
    """Rewrite Metaspace in the older form also read by tokenizers 0.15 (Rust)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in ("pre_tokenizer", "decoder"):
        data[key] = {"type": "Metaspace", "replacement": "\u2581", "add_prefix_space": True}
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def main(model_id: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    src = Path(snapshot_download(model_id, allow_patterns=["*.json", "*.spm", "*.bin", "*.safetensors", "README.md"]))
    vocab = json.loads((src / "vocab.json").read_text(encoding="utf-8"))

    model = MarianMTModel.from_pretrained(src)
    state = model.state_dict()
    # Embeddings tied to model.shared (FooocusR/candle only reads model.shared): drop the copies.
    if "model.shared.weight" in state:
        for k in ("lm_head.weight", "model.encoder.embed_tokens.weight", "model.decoder.embed_tokens.weight"):
            state.pop(k, None)
    # f16 halves the download; weights are converted back to f32 when loaded.
    state = {k: v.detach().to(torch.float16).clone().contiguous() for k, v in state.items()}
    save_file(state, str(out / "model.safetensors"))
    (out / "config.json").write_text((src / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
    if (src / "README.md").exists():
        (out / "README.md").write_text((src / "README.md").read_text(encoding="utf-8"), encoding="utf-8")

    source = build_tokenizer(src / "source.spm", vocab)
    target = build_tokenizer(src / "target.spm", vocab)
    for tok, name in ((source, "tokenizer-source.json"), (target, "tokenizer-target.json")):
        tok.save(str(out / name))
        legacy_metaspace(out / name)

    # Check against the reference tokenizer (source side, without the final </s>).
    ref = MarianTokenizer.from_pretrained(src)
    samples = ["un carlin sur un canapé rouge, lumière douce", "Ein Hund läuft am Strand", "una casa en la montaña",
               "un gatto nero", "um cão a correr na praia", "kot na czerwonej kanapie", "a pug on a sofa"]
    for s in samples:
        want = ref(s)["input_ids"][:-1]
        got = Tokenizer.from_file(str(out / "tokenizer-source.json")).encode(s).ids
        assert got == want, f"tokenizer mismatch for {s!r}: {got} != {want}"
    print(f"converted {model_id} -> {out} ({len(state)} tensors, tokenizers verified)")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
