"""Model presets and configuration for Meiiie v2."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class MeiiieConfig:
    vocab_size: int = 32768
    d_model: int = 768
    n_layers: int = 16
    n_heads: int = 12
    n_kv_heads: int = 4
    ffn_hidden: int = 2048
    max_seq_len: int = 2048
    rope_theta: float = 100_000.0
    rms_norm_eps: float = 1e-6
    tie_embeddings: bool = True
    eos_token_id: int = 3

    # 2025-2026 small/medium LLM architectural upgrades (all cleanly toggleable for A/B)
    use_smear_gate: bool = True
    use_canon: bool = True
    canon_kernel_size: int = 4
    use_engram: bool = True
    engram_buckets: int = 8192
    engram_dim: int = 128
    use_attnres: bool = True
    attnres_block_size: int = 4
    use_value_residual: bool = True
    use_qk_norm: bool = True
    use_role_embed: bool = False  # Zero-Init Instructional Segment Embedding (ISE, +6 KB at d=2048)
    fused_projections: bool = False  # Fuse Q+K+V and Gate+Up into 2 wide GEMMs (-43% matmul launches)
    mlp_type: str = "swiglu"  # "swiglu" or "relu2"
    num_loops: int = 1        # >=2 activates looped middle stack (Ouro / GLM-5.4 style)
    logit_softcap: float = 30.0
    z_loss_weight: float = 1e-4
    init_std: float = 0.02

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("head_dim (d_model // n_heads) must be even for RoPE")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if self.mlp_type not in {"swiglu", "relu2"}:
            raise ValueError("mlp_type must be 'swiglu' or 'relu2'")
        if self.num_loops < 1:
            raise ValueError("num_loops must be >= 1")
        if self.attnres_block_size < 1:
            raise ValueError("attnres_block_size must be >= 1")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> MeiiieConfig:
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


PRESETS: dict[str, dict] = {
    # Fast CPU verification & controlled A/B ablation proxy (~2.5M params)
    "meiiie-micro": dict(
        vocab_size=512,
        d_model=192,
        n_layers=6,
        n_heads=6,
        n_kv_heads=2,
        ffn_hidden=512,
        max_seq_len=256,
        engram_buckets=1024,
        engram_dim=64,
        attnres_block_size=2,
    ),
    # Tiny Vietnamese-first pilot (~60M params, fits Kaggle 2xT4 easily)
    "meiiie-60m": dict(
        vocab_size=16384,
        d_model=640,
        n_layers=12,
        n_heads=8,
        n_kv_heads=2,
        ffn_hidden=1728,
        max_seq_len=1024,
        engram_buckets=8192,
        engram_dim=128,
        attnres_block_size=3,
    ),
    # Ablation & validation tier (~160M params)
    "meiiie-160m": dict(
        vocab_size=32768,
        d_model=768,
        n_layers=18,
        n_heads=12,
        n_kv_heads=4,
        ffn_hidden=2176,
        max_seq_len=2048,
        engram_buckets=16384,
        engram_dim=128,
        attnres_block_size=3,
    ),
    # Recommended primary Vietnamese & literature tier (~500M params)
    "meiiie-500m": dict(
        vocab_size=32768,
        d_model=1152,
        n_layers=28,
        n_heads=16,
        n_kv_heads=4,
        ffn_hidden=3200,
        max_seq_len=2048,
        engram_buckets=32768,
        engram_dim=192,
        attnres_block_size=4,
    ),
    # Flagship Vietnamese & literature tier (~1.0B params)
    "meiiie-1b": dict(
        vocab_size=32768,
        d_model=1664,
        n_layers=28,
        n_heads=16,
        n_kv_heads=4,
        ffn_hidden=4608,
        max_seq_len=2048,
        engram_buckets=65536,
        engram_dim=256,
        attnres_block_size=4,
    ),
    # Half-depth growth seed for Meiiie-1B v4 (~550M, 10L x 2048, head_dim=128, exact 2x depth-growth twin)
    "meiiie-550m-v4": dict(
        vocab_size=32768,
        d_model=2048,
        n_layers=10,
        n_heads=16,
        n_kv_heads=4,
        ffn_hidden=5632,
        max_seq_len=2048,
        engram_buckets=65536,
        engram_dim=256,
        attnres_block_size=4,
        fused_projections=True,
    ),
    # Blackwell/FlashAttention-4 hardware-aligned 1B v4 (~991M, head_dim=128, all dims % 256 == 0, fused QKV/GateUp)
    "meiiie-1b-v4": dict(
        vocab_size=32768,
        d_model=2048,
        n_layers=20,
        n_heads=16,
        n_kv_heads=4,
        ffn_hidden=5632,
        max_seq_len=2048,
        engram_buckets=65536,
        engram_dim=256,
        attnres_block_size=4,
        fused_projections=True,
    ),
}


def get_preset(name: str, **overrides) -> MeiiieConfig:
    if name not in PRESETS:
        raise KeyError(f"Unknown preset '{name}'. Available: {sorted(PRESETS)}")
    params = dict(PRESETS[name])
    params.update(overrides)
    return MeiiieConfig(**params)
