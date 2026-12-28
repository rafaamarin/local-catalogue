"""Create a tiny deterministic 768-dim local Hugging Face model for offline tests & CI smoke."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def create_tiny_embed_model(out_dir: Path) -> Path:
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)
    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
        "what": 4,
        "figure": 5,
        "sample": 6,
        "note": 7,
        "17": 8,
        "percent": 9,
        "catalog": 10,
        "local": 11,
        "example": 12,
        "passage": 13,
        "text": 14,
        "query": 15,
        "title": 16,
        "none": 17,
        "task": 18,
        "question": 19,
        "answering": 20,
    }
    tok_backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok_backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )
    tokenizer.save_pretrained(out_dir)

    config = BertConfig(
        vocab_size=len(vocab),
        hidden_size=768,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=512,
    )
    model = BertModel(config)
    model.eval()
    model.save_pretrained(out_dir)
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create a tiny 768-dim local embedding model")
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args(argv)
    created = create_tiny_embed_model(args.out_dir)
    print(json.dumps({"ok": True, "model_dir": str(created)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
