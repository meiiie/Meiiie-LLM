"""Meiiie 2 (v5) Unified-Mind 10-Token Control Schema & O(1) Streaming `<|nghi|>` Parser.

Applies @poteto's Layer-1 Codebase Shape principle ("make illegal states unrepresentable"):
1. Permanently abolishes legacy CTRL-style domain tags (`<|vanhoc|>`, `<|tanvan|>`, `<|tho|>`,
   `<|hoithoai|>`, `<|kienthuc|>`, `<|english|>`) from Meiiie 2 (v5) pretraining and chat.
   Every frontier late-2026 model (Claude 5.5/Fable 5.2, DeepSeek-V4.1, LFM3, Inkling 2, Qwen4,
   MiniMax-M4, Nanbeige 4.3) uses 0 pretraining domain tags to preserve a single Shared Conceptual
   Space and prevent syntactic-domain spurious correlations / fossilization.
2. Locks exact 10 pure-ASCII 1-ID structural special tokens (`0..9`):
   - Pretraining: `<|pad|>`, `<|unk|>`, `<|bos|>`, `<|eos|>`
   - Unified Chat & Adaptive Thinking: `<|hethong|>`, `<|nguoidung|>`, `<|meiiie|>`,
     `<|nghi|>`, `<|/nghi|>`, `<|het|>`
3. Supports LFM3 / DeepSeek-V4.1 / Claude 5.5 Adaptive Dual-Mode prefill:
   - `enable_thinking=True`  -> ends with `<|meiiie|><|nghi|>`
   - `enable_thinking=False` -> ends with `<|meiiie|><|nghi|><|/nghi|>` (instant reply)
4. Implements `V5StreamThoughtFilter`: an O(1) integer-ID streaming state machine with zero
   regex, zero UTF-8 split corruption, and exact batch-vs-stream parity.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

LEGACY_BANNED_DOMAIN_TAGS: tuple[str, ...] = (
    "<|vanhoc|>",
    "<|tanvan|>",
    "<|tho|>",
    "<|hoithoai|>",
    "<|kienthuc|>",
    "<|english|>",
)


@dataclass(frozen=True)
class V5SpecialTokens:
    """Immutable 10-token structural control schema for Meiiie 2 (v5)."""

    pad_id: int = 0
    unk_id: int = 1
    bos_id: int = 2
    eos_id: int = 3
    system_id: int = 4
    user_id: int = 5
    assistant_id: int = 6
    think_start_id: int = 7
    think_end_id: int = 8
    eot_id: int = 9

    pad_tok: str = "<|pad|>"
    unk_tok: str = "<|unk|>"
    bos_tok: str = "<|bos|>"
    eos_tok: str = "<|eos|>"
    system_tok: str = "<|hethong|>"
    user_tok: str = "<|nguoidung|>"
    assistant_tok: str = "<|meiiie|>"
    think_start_tok: str = "<|nghi|>"
    think_end_tok: str = "<|/nghi|>"
    eot_tok: str = "<|het|>"

    def __post_init__(self) -> None:
        toks = self.ordered_tokens()
        ids = self.ordered_ids()
        if len(set(toks)) != 10 or len(set(ids)) != 10:
            raise ValueError("V5SpecialTokens must define 10 distinct IDs and tokens")
        for tok in toks:
            if not tok.isascii():
                raise ValueError(f"Control token must be pure ASCII (NFC/NFD-invariant): {tok!r}")
            if not (tok.startswith("<|") and tok.endswith("|>")):
                raise ValueError(f"Control token must use <|...|> delimiter: {tok!r}")
            if tok in LEGACY_BANNED_DOMAIN_TAGS:
                raise ValueError(f"Legacy CTRL domain tag is forbidden in v5: {tok!r}")

    def ordered_tokens(self) -> tuple[str, ...]:
        return (
            self.pad_tok,
            self.unk_tok,
            self.bos_tok,
            self.eos_tok,
            self.system_tok,
            self.user_tok,
            self.assistant_tok,
            self.think_start_tok,
            self.think_end_tok,
            self.eot_tok,
        )

    def ordered_ids(self) -> tuple[int, ...]:
        return (
            self.pad_id,
            self.unk_id,
            self.bos_id,
            self.eos_id,
            self.system_id,
            self.user_id,
            self.assistant_id,
            self.think_start_id,
            self.think_end_id,
            self.eot_id,
        )

    def stop_ids(self) -> tuple[int, int]:
        return (self.eos_id, self.eot_id)

    def control_id_set(self) -> frozenset[int]:
        return frozenset(self.ordered_ids())


V5_TOKENS = V5SpecialTokens()


def assert_no_legacy_domain_tags(text: str, *, context: str = "v5_stream") -> None:
    """Fail loudly if any legacy CTRL domain tag leaks into a Meiiie 2 (v5) stream."""
    for tag in LEGACY_BANNED_DOMAIN_TAGS:
        if tag in text:
            raise ValueError(
                f"Forbidden legacy domain tag {tag!r} detected in {context}. "
                "Meiiie 2 (v5) enforces 0 domain tags (Unified Mind architecture)."
            )


def format_v5_pretrain_document(text: str, *, tokens: V5SpecialTokens = V5_TOKENS) -> str:
    """Wrap raw pretraining prose with pure `<|bos|>...<|eos|>` and 0 domain tags."""
    clean = str(text or "").strip()
    if not clean:
        raise ValueError("Pretraining document must be non-empty")
    assert_no_legacy_domain_tags(clean, context="v5_pretrain")
    return f"{tokens.bos_tok}{clean}{tokens.eos_tok}"


def format_v5_chat_prompt(
    messages: Sequence[dict[str, str]],
    *,
    system_prompt: str | None = None,
    silent_memory_facts: Sequence[str] = (),
    add_generation_prompt: bool = True,
    enable_thinking: bool = True,
    tokens: V5SpecialTokens = V5_TOKENS,
) -> str:
    """Format a multi-turn conversation in Meiiie 2 (v5) Unified-Mind schema (0 domain tags).

    Implements:
    - Poke + Claude Fable 5.2 Silent Substantive Memory injection inside `<|hethong|>`
      (concise factual context only; never narrated back to the user).
    - LFM3 / DeepSeek-V4.1 / Claude 5.5 Adaptive Dual-Mode prefill:
      * `enable_thinking=True`  -> opens `<|meiiie|><|nghi|>`
      * `enable_thinking=False` -> prefills empty `<|meiiie|><|nghi|><|/nghi|>`
    """
    parts: list[str] = [tokens.bos_tok]

    sys_chunks: list[str] = []
    if system_prompt and system_prompt.strip():
        assert_no_legacy_domain_tags(system_prompt, context="v5_system")
        sys_chunks.append(system_prompt.strip())
    clean_mem = [f.strip() for f in silent_memory_facts if f and f.strip()]
    if clean_mem:
        for f in clean_mem:
            assert_no_legacy_domain_tags(f, context="v5_memory")
        # Concise silent context block (Poke + Fable 5.2 rule: apply silently only when substantive)
        sys_chunks.append("Bối cảnh nền (chỉ dùng ngầm khi thật sự làm thay đổi câu trả lời): " + "; ".join(clean_mem))
    if sys_chunks:
        parts.append(f"{tokens.system_tok}" + "\n".join(sys_chunks) + f"{tokens.eot_tok}")

    for msg in messages:
        role = str(msg.get("role", "")).strip().lower()
        content = str(msg.get("content", "")).strip()
        if not content:
            continue
        assert_no_legacy_domain_tags(content, context=f"v5_msg_{role}")
        if role == "user":
            parts.append(f"{tokens.user_tok}{content}{tokens.eot_tok}")
        elif role == "assistant":
            nghi = str(msg.get("nghi", "")).strip()
            if nghi:
                parts.append(
                    f"{tokens.assistant_tok}{tokens.think_start_tok}{nghi}"
                    f"{tokens.think_end_tok}{content}{tokens.eot_tok}"
                )
            else:
                parts.append(
                    f"{tokens.assistant_tok}{tokens.think_start_tok}{tokens.think_end_tok}"
                    f"{content}{tokens.eot_tok}"
                )
        elif role == "system":
            parts.append(f"{tokens.system_tok}{content}{tokens.eot_tok}")
        else:
            raise ValueError(f"Unsupported chat role in v5 schema: {role!r}")

    if add_generation_prompt:
        if enable_thinking:
            parts.append(f"{tokens.assistant_tok}{tokens.think_start_tok}")
        else:
            parts.append(f"{tokens.assistant_tok}{tokens.think_start_tok}{tokens.think_end_tok}")

    return "".join(parts)


class V5StreamThoughtFilter:
    """O(1) integer-ID streaming state machine separating `<|nghi|>` from user-visible spoken IDs.

    Guarantees:
    - Zero regex, zero partial-UTF8 tag leakage.
    - Exact parity between token-by-token streaming and batch decoding.
    - Safely suppresses stray/repeated control IDs and stops cleanly on `<|het|>` or `<|eos|>`.
    """

    def __init__(self, *, starts_in_thought: bool = True, tokens: V5SpecialTokens = V5_TOKENS) -> None:
        self.tokens = tokens
        self.in_thought = bool(starts_in_thought)
        self.finished = False
        self.thought_ids: list[int] = []
        self.spoken_ids: list[int] = []

    def push(self, token_id: int) -> tuple[str, int | None]:
        """Consume one generated token ID in O(1) time.

        Returns `(channel, emitted_id)` where channel is one of:
        - `"thought"`: internal `<|nghi|>` token (hidden from end-user UI)
        - `"spoken"`: user-visible assistant reply token
        - `"control"`: control boundary transition (nothing emitted)
        - `"stop"`: end-of-turn / end-of-sequence reached
        """
        tid = int(token_id)
        if self.finished:
            return ("stop", None)
        if tid in self.tokens.stop_ids():
            self.finished = True
            return ("stop", None)
        if tid == self.tokens.think_start_id:
            self.in_thought = True
            return ("control", None)
        if tid == self.tokens.think_end_id:
            self.in_thought = False
            return ("control", None)
        if tid in self.tokens.control_id_set():
            # Never leak raw system/user/pad/bos control tokens into either visible stream
            return ("control", None)
        if self.in_thought:
            self.thought_ids.append(tid)
            return ("thought", tid)
        self.spoken_ids.append(tid)
        return ("spoken", tid)

    def push_many(self, token_ids: Sequence[int]) -> tuple[list[int], list[int]]:
        """Process a full sequence and return `(thought_ids, spoken_ids)`."""
        for tid in token_ids:
            ch, _ = self.push(tid)
            if ch == "stop":
                break
        return (list(self.thought_ids), list(self.spoken_ids))
