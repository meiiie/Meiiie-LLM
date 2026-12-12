"""@poteto Layer-3 Tokenizer Contract Tests: prevent silent Split(pattern=str) bugs forever."""
from __future__ import annotations

import unicodedata

from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

REGEX_1D_CLEAN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def test_split_uses_explicit_regex_and_preserves_single_digit_and_lossless_nfc() -> None:
    """Lock the Rust tokenizers Split(Regex(...)) invariant so raw str patterns never silently merge punctuation."""
    tok = Tokenizer(models.BPE(byte_fallback=False))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(pattern=Regex(REGEX_1D_CLEAN), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    corpus = [
        "ê mà thật không đó ba, năm 2026 rồi đi rửa xe thì nên đi bộ hay đi xe?",
        "def foo(x: int) -> int:\n    return x + 12345\n",
    ] * 20
    trainer = trainers.BpeTrainer(
        vocab_size=350,
        min_frequency=2,
        special_tokens=["<|pad|>", "<|eos|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(corpus, trainer)

    # 1. Exact lossless NFC roundtrip on Vietnamese slang and Python code
    for sample in corpus[:2]:
        enc = tok.encode(sample)
        assert tok.decode(enc.ids) == unicodedata.normalize("NFC", sample)
    # 2. Single-digit invariant: multi-digit numbers MUST never merge into a single token
    num_toks = tok.encode("202612345").tokens
    assert all(len(t) == 1 for t in num_toks), f"Multi-digit merge leaked: {num_toks}"
    # 3. No token may cross a newline (\u010a) together with ASCII alphabetic code identifiers
    assert not any(len(t) > 1 and "\u010a" in t and any(c.isascii() and c.isalpha() for c in t) for t in tok.get_vocab())
