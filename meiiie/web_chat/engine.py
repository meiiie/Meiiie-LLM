"""Multi-model registry, exact BPE token counting, and KV-cache streaming engine for Meiiie Web Chat."""

from __future__ import annotations

from collections import OrderedDict
import contextlib
from dataclasses import asdict, dataclass
import gc
import os
from pathlib import Path
import re
import threading
import time
from typing import Iterator, Sequence

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from meiiie.chat_format import (
    compute_role_ids,
    encode_messages_with_roles,
    format_messages_prompt,
    get_stop_token_ids,
    trim_messages_for_budget,
)
from meiiie.config import MeiiieConfig
from meiiie.eval_suite_v2 import DEFAULT_TOKENIZER
from meiiie.fact_edit_layer import FactBank, last_user_text, prefill as fact_prefill
from meiiie.model import MeiiieV2, build_rope_cache
from meiiie.prosody import check_luc_bat
from meiiie.web_chat.safety_guard import (
    check_sensitive_messages,
    check_sensitive_text,
    needs_stream_lookahead,
    safety_guard_enabled,
)

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_FACT_BANK = ROOT_DIR / "assets" / "fact_banks" / "vn_geo_2026_sft_v5.pt"

# Vocative / companion-preposition tail detector preventing the assistant from addressing
# the user by the assistant's own name (e.g. "Chào bạn Meiiie" or "trò chuyện cùng Meiiie")
# while keeping self-reference ("Mình là Meiiie") 100% unblocked.
_SELF_GREETING_VOCATIVE_RE = re.compile(
    r"(?:^|[\s,!.?])(?:chào(?:\s+(?:bạn|cậu|anh|chị|em|mọi\s+người|buổi\s+(?:sáng|trưa|chiều|tối)))?"
    r"|xin\s+chào|hello|hi|trò\s+chuyện\s+(?:cùng|với)|nói\s+chuyện\s+(?:cùng|với)|gặp|cùng|với)[\s,!:]*$",
    re.IGNORECASE,
)


def _compute_self_name_starter_ids(tok: Tokenizer) -> tuple[int, ...]:
    """Return token IDs that begin 'Meiiie' without overlapping normal Vietnamese pronouns like 'Mình'."""
    protected: set[int] = set()
    for safe in (" Mình", "Mình", " mình", "mình", " Mọi", "Mọi"):
        ids = tok.encode(safe, add_special_tokens=False).ids
        if ids:
            protected.add(int(ids[0]))
    banned: set[int] = set()
    for cand in (" Meiiie", " meiiie", "Meiiie", "meiiie", " Mei", " mei"):
        ids = tok.encode(cand, add_special_tokens=False).ids
        if ids and int(ids[0]) not in protected:
            banned.add(int(ids[0]))
    return tuple(sorted(banned))


def _compute_non_word_token_ids(tok: Tokenizer) -> frozenset[int]:
    """Return vocab IDs whose decoded text contains zero letters/digits (pure punctuation, quotes, whitespace)."""
    non_words: set[int] = set()
    vocab_size = int(tok.get_vocab_size())
    for tid in range(vocab_size):
        piece = tok.decode([tid], skip_special_tokens=True)
        if not any(ch.isalnum() for ch in piece):
            non_words.add(tid)
    return frozenset(non_words)


_PUNCT_SPAM_TAIL_RE = re.compile(r"(['\"`.,;:!?~^*_=\-/\\|])\1{3,}\s*$")


def _detect_degeneration_loop(text: str, generated_ids: Sequence[int]) -> tuple[bool, str]:
    """Deterministic circuit-breaker for punctuation spam (e.g. '''''') or stuck token/phrase loops."""
    if _PUNCT_SPAM_TAIL_RE.search(text):
        cleaned = _PUNCT_SPAM_TAIL_RE.sub("", text).rstrip()
        return True, cleaned
    n = len(generated_ids)
    if n >= 5 and len(set(generated_ids[-5:])) == 1:
        return True, text.rstrip()
    for span in (2, 3, 4, 6):
        if n >= span * 3:
            a = generated_ids[-span * 3 : -span * 2]
            b = generated_ids[-span * 2 : -span]
            c = generated_ids[-span:]
            if list(a) == list(b) == list(c):
                return True, text.rstrip()
    return False, text


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    short_name: str
    tier: str                 # "free" | "plus" | "local"
    tier_label: str
    tagline: str
    params_label: str
    speed_label: str
    checkpoint_path: str | None
    fact_bank_path: str | None = None
    available: bool = True
    is_default: bool = False
    status_label: str = "Sẵn sàng"
    size_mb: float = 0.0

    def to_public_dict(self) -> dict:
        d = asdict(self)
        d["has_fact_bank"] = bool(self.fact_bank_path)
        d.pop("checkpoint_path", None)
        d.pop("fact_bank_path", None)
        return d


@dataclass(frozen=True)
class WritingModeSpec:
    id: str
    label: str
    short_label: str
    description: str
    temperature: float
    top_p: float
    min_p: float
    repetition_penalty: float
    max_new_tokens: int
    eos_taper_steps: int = 0
    eos_taper_penalty: float = 0.0
    raw_domain_tag: str | None = None   # None = multi-turn <|hoithoai|> chat


WRITING_MODES: dict[str, WritingModeSpec] = {
    "chat": WritingModeSpec(
        id="chat",
        label="Trò chuyện",
        short_label="Trò chuyện",
        description="Hỏi đáp đậm chất tiếng Việt, sâu sắc, ấm áp và không bị cắt ngắn.",
        temperature=0.66,
        top_p=0.94,
        min_p=0.06,
        repetition_penalty=1.12,
        max_new_tokens=1536,
        eos_taper_steps=84,
        eos_taper_penalty=2.0,
    ),
    "poem": WritingModeSpec(
        id="poem",
        label="Làm thơ lục bát",
        short_label="Thơ lục bát",
        description="Sáng tác và tự động kiểm tra niêm luật, vần điệu lục bát.",
        temperature=0.68,
        top_p=0.92,
        min_p=0.05,
        repetition_penalty=1.11,
        max_new_tokens=1024,
        eos_taper_steps=0,
        eos_taper_penalty=0.0,
    ),
    "essay": WritingModeSpec(
        id="essay",
        label="Viết tản văn",
        short_label="Tản văn",
        description="Gợi cảm xúc, lời chúc, thư tay và đoạn văn giàu hình ảnh Việt.",
        temperature=0.70,
        top_p=0.94,
        min_p=0.06,
        repetition_penalty=1.12,
        max_new_tokens=1792,
        eos_taper_steps=120,
        eos_taper_penalty=2.4,
    ),
    "continue": WritingModeSpec(
        id="continue",
        label="Viết tiếp đoạn văn",
        short_label="Viết tiếp",
        description="Viết nối tiếp trực tiếp từ câu mở đầu của bạn theo văn phong tản văn.",
        temperature=0.72,
        top_p=0.94,
        min_p=0.06,
        repetition_penalty=1.12,
        max_new_tokens=1792,
        eos_taper_steps=120,
        eos_taper_penalty=2.4,
        raw_domain_tag="<|tanvan|>",
    ),
}


STARTER_PROMPTS: list[dict[str, str]] = [
    {
        "title": "Trò chuyện & giải thích",
        "prompt": "Giải thích dễ hiểu vì sao trời mưa mùa hạ thường có mùi đất rất đặc trưng.",
        "mode": "chat",
        "hint": "Gần gũi · Dễ hiểu",
    },
    {
        "title": "Làm thơ lục bát",
        "prompt": "Viết giúp mình 4 câu thơ lục bát về buổi chiều mưa nhỏ bên hiên nhà.",
        "mode": "poem",
        "hint": "Tự kiểm tra vần luật",
    },
    {
        "title": "Lời chúc & tản văn",
        "prompt": "Viết một lời chúc sinh nhật ấm áp, chân thành gửi tặng người bạn thân lâu ngày chưa gặp.",
        "mode": "essay",
        "hint": "Ấm áp · Tự nhiên",
    },
    {
        "title": "Viết tiếp văn xuôi",
        "prompt": "Chiều cuối thu, cơn mưa vừa dứt trên con ngõ nhỏ, mùi hoa sữa thoang thoảng qua khung cửa gỗ,",
        "mode": "continue",
        "hint": "Đồng sáng tác",
    },
]


def _first_existing(candidates: Sequence[Path]) -> Path | None:
    for p in candidates:
        if p.exists() and p.is_file():
            return p
    return None


def _size_mb(path: Path | None) -> float:
    if path is None or not path.exists():
        return 0.0
    return round(path.stat().st_size / (1024 * 1024), 1)


def discover_models(
    root_dir: Path = ROOT_DIR,
    extra_checkpoint: Path | None = None,
    fact_bank_path: Path | None = DEFAULT_FACT_BANK,
) -> list[ModelSpec]:
    """Auto-discover local Meiiie checkpoints and assemble a consumer-friendly catalog."""
    runs = root_dir / "runs"
    fb_path = str(fact_bank_path) if (fact_bank_path and fact_bank_path.exists()) else None
    models: list[ModelSpec] = []

    if extra_checkpoint and extra_checkpoint.exists():
        models.append(
            ModelSpec(
                id="meiiie-custom",
                name="Meiiie Tùy Chọn",
                short_name="Tùy chọn",
                tier="free",
                tier_label="Miễn phí",
                tagline=f"Checkpoint chỉ định trực tiếp: {extra_checkpoint.name}",
                params_label="Local",
                speed_label="Cục bộ",
                checkpoint_path=str(extra_checkpoint),
                fact_bank_path=fb_path,
                available=True,
                is_default=True,
                size_mb=_size_mb(extra_checkpoint),
            )
        )

    # Incoming Stage 5 (1.96B tokens + SFT v6.5 + RLVR v2) — auto-unlocks once local!
    stage5_ckpt = _first_existing(
        [
            runs / "meiiie_160m_v2_stage5" / "meiiie_stage5_sft_v65_compact_fp16.pt",
            runs / "meiiie_160m_v2_stage5" / "meiiie_stage5_sft_v65.pt",
            runs / "meiiie_160m_v2_stage5" / "meiiie_stage5_rlvr.pt",
            runs / "meiiie_160m_v2_stage5" / "meiiie_stage5_simpo.pt",
            runs / "meiiie_160m_v2_stage5" / "meiiie_sft_v65_compact_fp16.pt",
        ]
    )
    if stage5_ckpt is not None:
        models.append(
            ModelSpec(
                id="meiiie-160m-v2-5",
                name="Meiiie 160M v2.5",
                short_name="160M v2.5",
                tier="free",
                tier_label="Mới · Miễn phí",
                tagline="Thế hệ 1,96 tỷ token giàu sách văn học, tính toán từng bước và thơ lục bát.",
                params_label="147M",
                speed_label="Cân bằng",
                checkpoint_path=str(stage5_ckpt),
                available=True,
                is_default=(len(models) == 0),
                size_mb=_size_mb(stage5_ckpt),
            )
        )

    # Primary Free consumer model: Compact FP16 (280 MB, lossless vs FP32 on CPU!)
    ckpt_160m_fp16 = _first_existing(
        [
            runs / "meiiie_160m_v2_a100" / "meiiie_sft_v5_compact_fp16.pt",
            runs / "meiiie_160m_v2_a100" / "meiiie_sft_v5.pt",
            runs / "meiiie_160m_v2_a100" / "meiiie_simpo.pt",
        ]
    )
    if ckpt_160m_fp16 is not None:
        models.append(
            ModelSpec(
                id="meiiie-160m-free",
                name="Meiiie 160M",
                short_name="160M",
                tier="free",
                tier_label="Miễn phí",
                tagline="Cân bằng nhất cho trò chuyện tự nhiên, viết lách và thơ ca tiếng Việt.",
                params_label="147M",
                speed_label="Cân bằng",
                checkpoint_path=str(ckpt_160m_fp16),
                available=True,
                is_default=(len(models) == 0),
                size_mb=_size_mb(ckpt_160m_fp16),
            )
        )

    # Full FP32 SFT v5 paired with verified 2026 Vietnamese Fact Bank
    ckpt_160m_full = runs / "meiiie_160m_v2_a100" / "meiiie_sft_v5.pt"
    if ckpt_160m_full.exists() and fb_path:
        models.append(
            ModelSpec(
                id="meiiie-160m-fact",
                name="Meiiie 160M · Tra Cứu 2026",
                short_name="160M · 2026",
                tier="free",
                tier_label="Miễn phí · Có nguồn",
                tagline="Tích hợp sổ dữ kiện Việt Nam 2026 (sáp nhập tỉnh thành, địa lý) kèm nguồn đối chiếu.",
                params_label="147M",
                speed_label="Chuẩn xác",
                checkpoint_path=str(ckpt_160m_full),
                fact_bank_path=fb_path,
                available=True,
                is_default=(len(models) == 0),
                size_mb=_size_mb(ckpt_160m_full),
            )
        )

    # Lightweight INT8 model (141 MB)
    ckpt_160m_int8 = runs / "meiiie_160m_v2_a100" / "meiiie_sft_v5_compact_int8.pt"
    if ckpt_160m_int8.exists():
        models.append(
            ModelSpec(
                id="meiiie-160m-lite",
                name="Meiiie 160M Gọn",
                short_name="160M Gọn",
                tier="free",
                tier_label="Miễn phí · Nhẹ RAM",
                tagline="Bản nén INT8 chỉ 141 MB, nhẹ máy và phù hợp thiết bị cấu hình vừa.",
                params_label="147M · INT8",
                speed_label="Nhẹ máy",
                checkpoint_path=str(ckpt_160m_int8),
                available=True,
                is_default=(len(models) == 0),
                size_mb=_size_mb(ckpt_160m_int8),
            )
        )

    # Fast 60M model
    ckpt_60m = _first_existing(
        [
            runs / "meiiie_60m_v2_a100" / "meiiie_simpo.pt",
            runs / "meiiie_60m_v2_a100" / "meiiie_sft.pt",
        ]
    )
    if ckpt_60m is not None:
        models.append(
            ModelSpec(
                id="meiiie-60m-fast",
                name="Meiiie 60M Nhanh",
                short_name="60M Nhanh",
                tier="free",
                tier_label="Miễn phí · Nhanh",
                tagline="Phản hồi nhanh gấp đôi cho các câu hỏi ngắn và trò chuyện nhẹ nhàng.",
                params_label="60M",
                speed_label="Rất nhanh",
                checkpoint_path=str(ckpt_60m),
                available=True,
                is_default=(len(models) == 0),
                size_mb=_size_mb(ckpt_60m),
            )
        )

    # Next-generation 350M v3 (auto-unlocks once trained & saved locally)
    ckpt_350m = _first_existing(
        [
            runs / "meiiie_350m_v3" / "meiiie_350m_v3_stage6b_sft_v10_compact_fp16.pt",
            runs / "meiiie_350m_v3" / "meiiie_350m_v3_stage6a_sft_v8_compact_fp16.pt",
            runs / "meiiie_350m_v3" / "meiiie_350m_v3_sft_v7_compact_fp16.pt",
            runs / "meiiie_350m_v3" / "meiiie_350m_v3_sft_v65_compact_fp16.pt",
            runs / "meiiie_350m_v3" / "meiiie_sft.pt",
            runs / "meiiie_350m_v3" / "latest.pt",
        ]
    )
    is_stage6b = ckpt_350m is not None and "stage6b" in ckpt_350m.name
    is_stage6a = ckpt_350m is not None and "stage6a" in ckpt_350m.name
    spec_350m = ModelSpec(
        id="meiiie-350m-v3",
        name=(
            "Meiiie 350M v3 · Chặng 6B (SFT v10)"
            if is_stage6b
            else ("Meiiie 350M v3 · Chặng 6A (SFT v8.2)" if is_stage6a else "Meiiie 350M v3 (SFT v7)")
        ),
        short_name="350M v3 · 6B" if is_stage6b else ("350M v3 · 6A" if is_stage6a else "350M v3"),
        tier="free" if ckpt_350m else "plus",
        tier_label=(
            "Mới nhất · 5,46B tok"
            if is_stage6b
            else ("Mới nhất · 4B tok" if is_stage6a else ("Mới nhất · Miễn phí" if ckpt_350m else "Sắp ra mắt"))
        ),
        tagline=(
            "Bản Chặng 6B mới nhất (5,46B token sạch + SFT v10 Lõi Khôn & Duyên Ngầm, 86,7% đa lượt đáp ngắn, 0 giả danh)."
            if is_stage6b
            else (
                "Bản Chặng 6A mới nhất (3,96B token sạch + SFT v8.2 gỡ nút tắt, tăng 5x đa lượt đáp ngắn)."
                if is_stage6a
                else "Mô hình 48 tầng + Engram-65k kèm SFT v7 chống khóa lặp (0/30 echo) và kỷ lục Held-Out 7/25."
            )
        ),
        params_label="351M · FP16",
        speed_label="Chuyên sâu",
        checkpoint_path=str(ckpt_350m) if ckpt_350m else None,
        available=ckpt_350m is not None,
        is_default=ckpt_350m is not None,
        status_label="Sẵn sàng" if ckpt_350m else "Đang huấn luyện",
        size_mb=_size_mb(ckpt_350m),
    )
    # If 350M v3 is locally available, place it first and promote it to the single default model
    if ckpt_350m is not None:
        models = [spec_350m] + [
            ModelSpec(**{**asdict(m), "is_default": False})
            for m in models
        ]
    else:
        models.append(spec_350m)

    # Flagship Meiiie Ngo 1.2 (25B tokens + SFT v12b + CISPO v2b, compact BF16)
    ckpt_1b_final = _first_existing(
        [
            runs / "meiiie_1b_v4_final.pt",
            runs / "meiiie_1b_v4" / "meiiie_1b_v4_cispo_v2b_bf16.pt",
        ]
    )
    if ckpt_1b_final is not None:
        spec_1b_final = ModelSpec(
            id="meiiie-1b-v4",
            name="Meiiie Ngo 1.2 · 25B (CISPO v2b)",
            short_name="Meiiie Ngo 1.2",
            tier="free",
            tier_label="Chủ lực · 25B tok",
            tagline="Mô hình thuần Việt 991M tham số huấn luyện từ con số 0 qua 25 tỷ token + SFT v12b + CISPO v2b.",
            params_label="991M · BF16",
            speed_label="Chủ lực 1B",
            checkpoint_path=str(ckpt_1b_final),
            available=True,
            is_default=True,
            status_label="Sẵn sàng",
            size_mb=_size_mb(ckpt_1b_final),
        )
        models = [spec_1b_final] + [
            ModelSpec(**{**asdict(m), "is_default": False})
            for m in models
        ]

    # Preview Meiiie-1B v4 [beta] base pretrain checkpoint (auto-unlocks on GPU when weights are present)
    ckpt_1b_v4 = _first_existing(
        [
            runs / "meiiie_1b_v4" / "meiiie_1b_v4_step5500_beta_bf16.pt",
            runs / "meiiie_1b_v4" / "latest.pt",
        ]
    )
    if ckpt_1b_v4 is not None:
        spec_1b_beta = ModelSpec(
            id="meiiie-1b-v4-beta",
            name="Meiiie 1B v4 [beta] (Chưa luyện hội thoại)",
            short_name="Meiiie 1B v4 [beta] · Chưa luyện hội thoại",
            tier="free",
            tier_label="[beta] · 1,44B tok",
            tagline="[beta] Checkpoint pretrain nền 991M tham số (mốc step 5,500 · 1,44 tỷ token · chưa luyện hội thoại SFT). Nên thử viết tiếp văn xuôi hoặc tản văn tiếng Việt.",
            params_label="991M · BF16",
            speed_label="Blackwell GPU [beta]",
            checkpoint_path=str(ckpt_1b_v4),
            available=True,
            is_default=(ckpt_350m is None),
            status_label="Beta · Pretrain nền",
            size_mb=_size_mb(ckpt_1b_v4),
        )
        models = [spec_1b_beta] + models

    if models and not any(m.is_default and m.available for m in models):
        for idx, m in enumerate(models):
            if m.available:
                models[idx] = ModelSpec(**{**asdict(m), "is_default": True})
                break
    return models


def _load_checkpoint_model(path: Path, device: torch.device) -> tuple[MeiiieV2, int]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if "compact" in ckpt:
        step = int(ckpt.get("step", 0))
        kind = ckpt.get("kind")
        cpu_dtype = os.environ.get("MEIIIE_CPU_DTYPE", "").strip().lower()
        # Low-RAM in-place loader for fp16/bf16 compact checkpoints (zero quant_bench/psutil import; ~1.1 GB RAM in BF16!)
        if device.type == "cpu" and kind in {"fp16", "bf16", "bf16-native"}:
            cfg = MeiiieConfig(**ckpt["config"])
            with torch.device("meta"):
                model = MeiiieV2(cfg)
            model.rope_cos, model.rope_sin = build_rope_cache(cfg.max_seq_len, cfg.head_dim, cfg.rope_theta)
            st = ckpt["state"]
            del ckpt
            use_bf16 = cpu_dtype == "bf16" or (cpu_dtype == "" and kind == "bf16-native")
            use_int8 = cpu_dtype in {"int8", "int8-body"}
            target = torch.bfloat16 if use_bf16 else torch.float32
            new_st: dict[str, torch.Tensor] = {}
            for k in list(st.keys()):
                w = st.pop(k)
                new_st[k] = w.to(target) if w.is_floating_point() else w
            if model.cfg.tie_embeddings:
                new_st["lm_head.weight"] = new_st["embed.weight"]
            model.load_state_dict(new_st, assign=True)
            del new_st, st
            if use_bf16:
                model.bfloat16()
            elif use_int8:
                # Dynamic INT8 on transformer block Linear layers only; keep embed & lm_head in FP32
                # for crisp Vietnamese token logits while halving weight bandwidth & RAM on CPU!
                model.layers = torch.ao.quantization.quantize_dynamic(
                    model.layers, {torch.nn.Linear}, dtype=torch.qint8
                )
            gc.collect()
            return model.eval(), step

        from meiiie.quant_bench import load_compact_payload

        model = load_compact_payload(ckpt)
        if device.type != "cpu" and ckpt["kind"] in {"dynamic", "int8", "int4-native"}:
            model = model.to("cpu")
        else:
            model = model.to(device)
        del ckpt
        gc.collect()
        return model.eval(), step

    step = int(ckpt.get("step", 0))
    if device.type == "cpu" and all(w.dtype == torch.float32 for w in ckpt["model"].values()):
        from meiiie.quant_bench import load_fp32_payload

        return load_fp32_payload(ckpt).eval(), step

    cfg = MeiiieConfig(**ckpt["config"])
    model = MeiiieV2(cfg)
    model.load_state_dict(ckpt["model"])
    del ckpt
    if device.type == "cuda":
        model = model.to(device=device, dtype=torch.bfloat16)
    else:
        model = model.to(device)
    gc.collect()
    return model.eval(), step


class _LoadedModel:
    def __init__(self, spec: ModelSpec, model: MeiiieV2, step: int, fact_bank: FactBank | None) -> None:
        self.spec = spec
        self.model = model
        self.step = step
        self.fact_bank = fact_bank


class MeiiieChatEngine:
    """Thread-safe lazy-loaded inference engine supporting real KV-cache streaming."""

    def __init__(
        self,
        *,
        models: Sequence[ModelSpec] | None = None,
        tokenizer_path: Path = DEFAULT_TOKENIZER,
        max_loaded_models: int = 2,
        cpu_threads: int = 4,
        device: torch.device | None = None,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cpu" and cpu_threads > 0:
            try:
                torch.set_num_threads(cpu_threads)
            except RuntimeError:
                pass
        self.tokenizer_path = Path(tokenizer_path)
        self.tok = Tokenizer.from_file(str(self.tokenizer_path))
        self.eos_id = int(self.tok.token_to_id("<eos>") or 3)
        self.stop_ids = set(get_stop_token_ids(self.tok))
        self._self_name_starter_ids = _compute_self_name_starter_ids(self.tok)
        self._non_word_ids = _compute_non_word_token_ids(self.tok)
        self.models_list: list[ModelSpec] = list(models) if models is not None else discover_models()
        self.models_by_id: dict[str, ModelSpec] = {m.id: m for m in self.models_list}
        self.max_loaded_models = max(1, max_loaded_models)
        self._cache: OrderedDict[str, _LoadedModel] = OrderedDict()
        self._load_lock = threading.RLock()
        self._infer_lock = threading.Lock()

    def default_model_id(self) -> str:
        for m in self.models_list:
            if m.is_default and m.available:
                return m.id
        for m in self.models_list:
            if m.available:
                return m.id
        return self.models_list[0].id if self.models_list else ""

    def list_models(self) -> list[dict]:
        out = []
        with self._load_lock:
            loaded_ids = set(self._cache.keys())
        for m in self.models_list:
            d = m.to_public_dict()
            d["loaded"] = m.id in loaded_ids
            out.append(d)
        return out

    def list_modes(self) -> list[dict]:
        return [asdict(mode) for mode in WRITING_MODES.values()]

    def get_model_spec(self, model_id: str | None) -> ModelSpec:
        if model_id and model_id in self.models_by_id:
            return self.models_by_id[model_id]
        fallback = self.default_model_id()
        if fallback in self.models_by_id:
            return self.models_by_id[fallback]
        raise ValueError("Không tìm thấy mô hình Meiiie khả dụng trên máy.")

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self.tok.encode(text, add_special_tokens=False).ids)

    def _get_loaded(self, spec: ModelSpec) -> _LoadedModel:
        if not spec.available or not spec.checkpoint_path:
            raise ValueError(f"Mô hình {spec.name} chưa sẵn sàng trên máy cục bộ.")
        with self._load_lock:
            if spec.id in self._cache:
                self._cache.move_to_end(spec.id)
                return self._cache[spec.id]
            path = Path(spec.checkpoint_path)
            if not path.exists():
                raise FileNotFoundError(f"Không tìm thấy checkpoint: {path}")
            model, step = _load_checkpoint_model(path, self.device)
            fact_bank: FactBank | None = None
            if spec.fact_bank_path and Path(spec.fact_bank_path).exists():
                try:
                    fact_bank = FactBank.load(Path(spec.fact_bank_path), path, self.tokenizer_path)
                except ValueError:
                    fact_bank = None
            loaded = _LoadedModel(spec=spec, model=model, step=step, fact_bank=fact_bank)
            self._cache[spec.id] = loaded
            while len(self._cache) > self.max_loaded_models:
                self._cache.popitem(last=False)
            return loaded

    def build_prompt(
        self,
        messages: Sequence[dict[str, str]],
        mode_id: str,
        max_seq_len: int,
        max_new_tokens: int,
    ) -> str:
        mode = WRITING_MODES.get(mode_id, WRITING_MODES["chat"])
        if mode.raw_domain_tag:
            latest = ""
            for m in reversed(messages):
                if m.get("role") == "user" and m.get("content", "").strip():
                    latest = m["content"].strip()
                    break
            return f"{mode.raw_domain_tag}{latest}"
        budget = max(128, max_seq_len - min(max(128, max_new_tokens), max(256, max_seq_len // 2)) - 4)
        trimmed = trim_messages_for_budget(messages, self.tok, max_prompt_tokens=budget)
        return format_messages_prompt(trimmed, add_generation_prompt=True)

    @staticmethod
    def _sample_next_token(
        logits: torch.Tensor,
        *,
        generated_ids: list[int],
        temperature: float,
        top_p: float,
        repetition_penalty: float,
        min_p: float = 0.0,
        eos_taper_steps: int = 0,
        eos_taper_penalty: float = 0.0,
        stop_ids: Sequence[int] = (),
        non_word_ids: frozenset[int] = frozenset(),
        prev_assistant_ids: Sequence[int] = (),
        banned_next_ids: Sequence[int] = (),
    ) -> int:
        scores = logits[0, -1, :].float().clone()
        if banned_next_ids:
            for tid in banned_next_ids:
                if 0 <= int(tid) < scores.numel():
                    scores[int(tid)] = float("-inf")
        # Prevent consecutive punctuation/symbol spam (e.g. '''''' or .....) mathematically
        if non_word_ids and len(generated_ids) >= 2 and generated_ids[-1] == generated_ids[-2]:
            last_tid = int(generated_ids[-1])
            if last_tid in non_word_ids and 0 <= last_tid < scores.numel():
                scores[last_tid] = float("-inf")
        if repetition_penalty != 1.0 and generated_ids:
            # Sliding window (160 tokens) prevents looping without starving long rich essays
            recent_ids = generated_ids[-160:]
            seen = torch.tensor(sorted(set(recent_ids)), dtype=torch.long, device=scores.device)
            vals = scores[seen]
            scores[seen] = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
            # Linear frequency penalty over last 48 tokens (heavier for pure punctuation/quotes)
            tail48 = generated_ids[-48:]
            counts: dict[int, int] = {}
            for tid in tail48:
                counts[int(tid)] = counts.get(int(tid), 0) + 1
            for tid, cnt in counts.items():
                if cnt >= 2 and 0 <= tid < scores.numel():
                    alpha = 1.25 if tid in non_word_ids else 0.14
                    scores[tid] -= alpha * (cnt - 1)
        # Smart Content-Gated Early-EOS Taper: ONLY discourage premature EOS when a genuine word token
        # competes to continue the thought AND the model is not >82% certain the reply is already finished.
        if eos_taper_steps > 0 and eos_taper_penalty > 0.0 and stop_ids:
            step = len(generated_ids)
            if step < eos_taper_steps:
                valid_stops = [int(sid) for sid in stop_ids if 0 <= int(sid) < scores.numel()]
                if valid_stops:
                    top_v, top_i = torch.topk(scores, k=min(12, int(scores.numel())))
                    top_p_raw = F.softmax(top_v, dim=-1)
                    stop_set = set(valid_stops)
                    p_eos = sum(float(top_p_raw[j]) for j in range(len(top_i)) if int(top_i[j]) in stop_set)
                    best_non_stop = next((int(idx) for idx in top_i.tolist() if idx not in stop_set), -1)
                    if best_non_stop >= 0 and (best_non_stop not in non_word_ids) and p_eos < 0.82:
                        rem = 1.0 - (step / float(eos_taper_steps))
                        pen = eos_taper_penalty * rem
                        for sid in valid_stops:
                            scores[sid] -= pen
        # Anti-echo-lock guard: if current reply matches the exact start of the previous
        # assistant turn (for >= 2 tokens), strongly penalize continuing the verbatim copy.
        if prev_assistant_ids:
            pos = len(generated_ids)
            if pos == 0 and len(prev_assistant_ids) >= 4:
                tid = int(prev_assistant_ids[0])
                if 0 <= tid < scores.numel():
                    scores[tid] = scores[tid] / 1.35 if scores[tid] > 0 else scores[tid] * 1.35
            elif 1 <= pos < len(prev_assistant_ids) and list(generated_ids) == list(prev_assistant_ids[:pos]):
                tid = int(prev_assistant_ids[pos])
                if 0 <= tid < scores.numel():
                    scores[tid] = scores[tid] / 2.5 if scores[tid] > 0 else scores[tid] * 2.5
            # Cross-turn 4-gram anti-echo damper: prevents attention induction heads from pasting
            # a full sentence from ANY earlier assistant turn in the session verbatim!
            if pos >= 3 and len(prev_assistant_ids) >= 4:
                t0, t1, t2 = int(generated_ids[-3]), int(generated_ids[-2]), int(generated_ids[-1])
                for j in range(len(prev_assistant_ids) - 3):
                    if (
                        int(prev_assistant_ids[j]) == t0
                        and int(prev_assistant_ids[j + 1]) == t1
                        and int(prev_assistant_ids[j + 2]) == t2
                    ):
                        nxt_id = int(prev_assistant_ids[j + 3])
                        if 0 <= nxt_id < scores.numel():
                            scores[nxt_id] -= 5.5
        if temperature <= 0.0:
            return int(torch.argmax(scores).item())
        scaled = scores / temperature
        if 0.0 < top_p < 1.0 or min_p > 0.0:
            # Top-k pre-filter avoids sorting all 32,768 vocab logits on CPU every token (~250x faster).
            k = min(160, int(scaled.numel()))
            top_vals, top_idx = torch.topk(scaled, k=k, largest=True, sorted=True)
            sorted_probs = F.softmax(top_vals, dim=-1)
            if min_p > 0.0:
                thresh = sorted_probs[0] * min_p
                keep_minp = sorted_probs >= thresh
                keep_minp[0] = True
                sorted_probs = sorted_probs.masked_fill(~keep_minp, 0.0)
            if 0.0 < top_p < 1.0:
                cum = torch.cumsum(sorted_probs, dim=-1)
                remove = (cum - sorted_probs) > top_p
                remove[0] = False
                sorted_probs = sorted_probs.masked_fill(remove, 0.0)
            total = sorted_probs.sum()
            if total > 0:
                sorted_probs = sorted_probs / total
                picked = int(torch.multinomial(sorted_probs, num_samples=1).item())
                return int(top_idx[picked].item())
            return int(top_idx[0].item())
        probs = F.softmax(scaled, dim=-1)
        return int(torch.multinomial(probs, num_samples=1).item())

    @staticmethod
    def _inspect_prosody(text: str, mode_id: str) -> dict | None:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if mode_id != "poem" and len(lines) < 2:
            return None
        if len(lines) < 2:
            return None
        try:
            res = check_luc_bat(text)
        except Exception:
            return None
        if res.lines < 2:
            return None
        return {
            "lines": res.lines,
            "couplets": res.couplets,
            "compliant": bool(res.compliant),
            "violations": len(res.violations),
            "rhymes_chinh": res.rhymes_chinh,
            "rhymes_thong": res.rhymes_thong,
        }

    def stream_reply(
        self,
        *,
        messages: Sequence[dict[str, str]],
        model_id: str,
        mode_id: str = "chat",
        max_new_tokens: int | None = None,
        fact_bank_enabled: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[dict]:
        """Yield incremental {'type': 'delta'|'done', ...} dicts using KV-cache decoding."""
        t0 = time.perf_counter()
        blocked_in, in_cat, in_refusal = check_sensitive_messages(messages)
        if blocked_in and in_refusal:
            yield {"type": "delta", "text": in_refusal}
            dt = max(time.perf_counter() - t0, 1e-6)
            yield {
                "type": "done",
                "content": in_refusal,
                "prompt_tokens": sum(self.count_tokens(str(m.get("content") or "")) for m in messages),
                "completion_tokens": self.count_tokens(in_refusal),
                "latency_ms": int(dt * 1000),
                "tokens_per_sec": 0.0,
                "stop_reason": "safety_guard",
                "metadata": {
                    "fact_edit": None,
                    "luc_bat": None,
                    "safety_guard": {"triggered": True, "stage": "input", "category": in_cat},
                },
            }
            return

        spec = self.get_model_spec(model_id)
        mode = WRITING_MODES.get(mode_id, WRITING_MODES["chat"])
        loaded = self._get_loaded(spec)
        model = loaded.model
        model_device = next(model.parameters(), torch.empty(0)).device

        ctx_ceiling = max(256, int(model.cfg.max_seq_len) - 16)
        limit = (
            min(mode.max_new_tokens, ctx_ceiling)
            if max_new_tokens is None
            else max(16, min(int(max_new_tokens), ctx_ceiling))
        )
        prompt_role_list: list[int] | None = None
        if spec.id == "meiiie-1b-v4-beta":
            user_msgs = [str(m.get("content") or "").strip() for m in messages if m.get("role") == "user"]
            raw_u = user_msgs[-1] if user_msgs else ""
            prompt_text = f"<|tanvan|>{raw_u}" if mode.id in {"essay", "continue"} else raw_u
            prompt_ids = self.tok.encode(prompt_text, add_special_tokens=False).ids or [self.eos_id]
        elif mode.raw_domain_tag is None:
            budget = max(128, model.cfg.max_seq_len - min(max(128, limit), max(256, model.cfg.max_seq_len // 2)) - 4)
            trimmed = trim_messages_for_budget(messages, self.tok, max_prompt_tokens=budget)
            prompt_ids, prompt_role_list = encode_messages_with_roles(self.tok, trimmed, add_generation_prompt=True)
            if not prompt_ids:
                prompt_ids, prompt_role_list = [self.eos_id], [1]
        else:
            prompt_text = self.build_prompt(messages, mode.id, model.cfg.max_seq_len, limit)
            prompt_ids = self.tok.encode(prompt_text, add_special_tokens=False).ids or [self.eos_id]
        if len(prompt_ids) >= model.cfg.max_seq_len:
            keep = model.cfg.max_seq_len - 16
            prompt_ids = prompt_ids[-keep:]
            if prompt_role_list is not None:
                prompt_role_list = prompt_role_list[-keep:]
        prompt_tokens = len(prompt_ids)

        generated_ids: list[int] = []
        emitted_text = ""
        stop_reason = "length"
        fact_trace: dict = {"triggered": False}
        safety_meta: dict | None = None
        guard_on = safety_guard_enabled()
        max_lookahead_chars = 28 if guard_on else 0
        amp_ctx = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if model_device.type == "cuda"
            else contextlib.nullcontext()
        )

        with self._infer_lock, torch.inference_mode(), amp_ctx:
            x = torch.tensor([prompt_ids], dtype=torch.long, device=model_device)
            past_kv = None
            logits = None

            # Optional zero-overhead Fact-Bank check (reuses exact prefill cache when not triggered!)
            if (
                fact_bank_enabled
                and loaded.fact_bank is not None
                and mode.raw_domain_tag is None
                and model.cfg.num_loops == 1
                and x.size(1) < model.cfg.max_seq_len
            ):
                user_turn = last_user_text(prompt_ids, self.tok)
                candidates = loaded.fact_bank.candidates(user_turn) if user_turn else []
                if candidates:
                    logits, past_kv, hidden = fact_prefill(model, x)
                    record, fact_trace = loaded.fact_bank.select(loaded.fact_bank.rank(hidden[0], candidates))
                    if record is not None:
                        ans_ids = list(record.answer_ids[:limit])
                        for tid in ans_ids:
                            if cancel_event is not None and cancel_event.is_set():
                                stop_reason = "cancelled"
                                break
                            if int(tid) in self.stop_ids:
                                stop_reason = "stop"
                                break
                            generated_ids.append(int(tid))
                            decoded = self.tok.decode(generated_ids).rstrip("\ufffd")
                            if len(decoded) > len(emitted_text):
                                delta = decoded[len(emitted_text) :]
                                emitted_text = decoded
                                yield {"type": "delta", "text": delta}
                        final_text = self.tok.decode(generated_ids).strip()
                        if len(final_text) > len(emitted_text):
                            yield {"type": "delta", "text": final_text[len(emitted_text) :]}
                        dt = max(time.perf_counter() - t0, 1e-6)
                        fact_trace["complete"] = True
                        yield {
                            "type": "done",
                            "content": final_text,
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": len(generated_ids),
                            "latency_ms": int(dt * 1000),
                            "tokens_per_sec": round(len(generated_ids) / dt, 1),
                            "stop_reason": stop_reason,
                            "metadata": {
                                "fact_edit": fact_trace,
                                "luc_bat": self._inspect_prosody(final_text, mode.id),
                            },
                        }
                        return

            # Collect recent assistant turns (newest first, separated by -1) for cross-turn anti-echo damping
            prev_assistant_ids: list[int] = []
            seen_asst = 0
            for m in reversed(messages):
                if m.get("role") == "assistant" and m.get("content", "").strip():
                    ids_m = self.tok.encode(m["content"].strip(), add_special_tokens=False).ids
                    if ids_m:
                        if prev_assistant_ids:
                            prev_assistant_ids.append(-1)
                        prev_assistant_ids.extend(ids_m)
                        seen_asst += 1
                        if seen_asst >= 6:
                            break

            seq_len = int(x.size(1))
            use_kv = model.cfg.num_loops == 1
            seq = x if not use_kv else None
            use_ise = model.role_embed is not None
            prompt_role_ids = (
                torch.tensor(
                    [prompt_role_list if prompt_role_list is not None else compute_role_ids(prompt_ids, self.tok)],
                    dtype=torch.long,
                    device=model_device,
                )
                if use_ise
                else None
            )
            step_role_id = (
                torch.full((1, 1), 2 if mode.raw_domain_tag is None else 1, dtype=torch.long, device=model_device)
                if use_ise
                else None
            )
            next_buf = torch.empty((1, 1), dtype=torch.long, device=model_device)
            for step in range(limit):
                if cancel_event is not None and cancel_event.is_set():
                    stop_reason = "cancelled"
                    break

                if use_kv and seq_len < model.cfg.max_seq_len:
                    if step == 0 and logits is not None and past_kv is not None:
                        step_logits = logits
                    else:
                        chunk = x if past_kv is None else next_buf
                        r_chunk = prompt_role_ids if past_kv is None else step_role_id
                        step_logits, past_kv = model.forward_step(
                            chunk, past_kv, role_ids=r_chunk, respect_doc_boundaries=False, last_token_only=True
                        )
                else:
                    if seq is None:
                        seq = torch.tensor([prompt_ids + generated_ids], dtype=torch.long, device=model_device)
                    past_kv = None
                    ctx = seq[:, -model.cfg.max_seq_len :]
                    r_ctx = (
                        torch.tensor([compute_role_ids(ctx[0].tolist(), self.tok)], dtype=torch.long, device=model_device)
                        if use_ise
                        else None
                    )
                    step_logits = model(ctx, role_ids=r_ctx, respect_doc_boundaries=False, last_token_only=True)["logits"]

                banned_ids: tuple[int, ...] = ()
                if mode.raw_domain_tag is None and self._self_name_starter_ids:
                    if step == 0:
                        banned_ids = self._self_name_starter_ids
                    elif step < 18 and generated_ids:
                        if _SELF_GREETING_VOCATIVE_RE.search(self.tok.decode(generated_ids)):
                            banned_ids = self._self_name_starter_ids
                next_id = self._sample_next_token(
                    step_logits,
                    generated_ids=generated_ids,
                    temperature=mode.temperature,
                    top_p=mode.top_p,
                    repetition_penalty=mode.repetition_penalty,
                    min_p=mode.min_p,
                    eos_taper_steps=mode.eos_taper_steps,
                    eos_taper_penalty=mode.eos_taper_penalty,
                    stop_ids=tuple(self.stop_ids),
                    non_word_ids=self._non_word_ids,
                    prev_assistant_ids=prev_assistant_ids,
                    banned_next_ids=banned_ids,
                )
                if next_id in self.stop_ids:
                    stop_reason = "stop"
                    break

                generated_ids.append(next_id)
                seq_len += 1
                next_buf[0, 0] = next_id
                if seq is not None:
                    seq = torch.cat([seq, next_buf], dim=1)

                # UTF-8 safe incremental emit + hard degeneration loop breaker
                decoded = self.tok.decode(generated_ids)
                safe_decoded = decoded.rstrip("\ufffd")
                degen, cleaned_decoded = _detect_degeneration_loop(safe_decoded, generated_ids)
                if degen:
                    generated_ids.pop()
                    stop_reason = "stop"
                    safe_decoded = cleaned_decoded
                    break
                if guard_on:
                    blocked_out, out_cat, out_refusal = check_sensitive_text(safe_decoded)
                    if blocked_out and out_refusal:
                        stop_reason = "safety_guard"
                        safety_meta = {"triggered": True, "stage": "output", "category": out_cat}
                        emitted_text = out_refusal
                        yield {"type": "delta", "text": out_refusal}
                        dt = max(time.perf_counter() - t0, 1e-6)
                        yield {
                            "type": "done",
                            "content": out_refusal,
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": len(generated_ids),
                            "latency_ms": int(dt * 1000),
                            "tokens_per_sec": round(len(generated_ids) / dt, 1),
                            "stop_reason": stop_reason,
                            "metadata": {
                                "fact_edit": None,
                                "luc_bat": None,
                                "safety_guard": safety_meta,
                            },
                        }
                        return
                hold = max_lookahead_chars if (max_lookahead_chars and needs_stream_lookahead(safe_decoded)) else 0
                emit_limit = max(0, len(safe_decoded) - hold)
                if emit_limit > len(emitted_text):
                    delta = safe_decoded[len(emitted_text) : emit_limit]
                    emitted_text = safe_decoded[:emit_limit]
                    yield {"type": "delta", "text": delta}

        raw_final = self.tok.decode(generated_ids).rstrip("\ufffd")
        final_text = raw_final.strip()
        if guard_on:
            blocked_fin, fin_cat, fin_refusal = check_sensitive_text(final_text)
            if blocked_fin and fin_refusal:
                final_text = fin_refusal
                raw_final = fin_refusal
                stop_reason = "safety_guard"
                safety_meta = {"triggered": True, "stage": "output", "category": fin_cat}
                emitted_text = ""
        if len(raw_final) > len(emitted_text):
            yield {"type": "delta", "text": raw_final[len(emitted_text) :]}
        dt = max(time.perf_counter() - t0, 1e-6)
        yield {
            "type": "done",
            "content": final_text,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": len(generated_ids),
            "latency_ms": int(dt * 1000),
            "tokens_per_sec": round(len(generated_ids) / dt, 1),
            "stop_reason": stop_reason,
            "metadata": {
                "fact_edit": fact_trace if fact_trace.get("triggered") else None,
                "luc_bat": self._inspect_prosody(final_text, mode.id) if safety_meta is None else None,
                "safety_guard": safety_meta,
            },
        }
