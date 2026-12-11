"""Unified multi-turn `messages[]` chat serializer for Meiiie v2.

Single source of truth shared identically by:
- `meiiie/post_train.py` (multi-turn assistant-only SFT encoding & loss masking)
- `meiiie/chat_studio.py` (live multi-turn web serving with automatic history trimming)
- `meiiie/bench_vn.py` (multi-turn memory / correction evaluation)

Canonical token format:
    <|hoithoai|><|user|>...<|end|><|assistant|>...<|end|><|user|>...<|end|><|assistant|>...<|end|><eos>

Generation stops cleanly on EITHER `<|end|>` OR `<eos>` (100% compatible with both
legacy single-turn `<eos>` checkpoints and new multi-turn `<|end|>` checkpoints).
"""

from __future__ import annotations

from typing import Sequence

USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"
END_TOKEN = "<|end|>"


def get_stop_token_ids(tok) -> tuple[int, ...]:
    """Return canonical assistant stop token IDs: (<eos>, <|end|>) deduplicated."""
    out: list[int] = []
    for special in ("<eos>", "<|end|>"):
        tid = tok.token_to_id(special)
        if tid is not None and int(tid) not in out:
            out.append(int(tid))
    return tuple(out) if out else (3,)


def format_messages_prompt(
    messages: Sequence[dict[str, str]],
    domain_tag: str = "<|hoithoai|>",
    add_generation_prompt: bool = True,
) -> str:
    """Serialize a list of {'role': 'user'|'assistant', 'content': str} turns."""
    parts = [domain_tag]
    for msg in messages:
        role = msg.get("role", "").strip().lower()
        content = msg.get("content", "").strip()
        if not content:
            continue
        if role == "user":
            parts.append(f"<|user|>{content}<|end|>")
        elif role == "assistant":
            parts.append(f"<|assistant|>{content}<|end|>")
    if add_generation_prompt:
        parts.append("<|assistant|>")
    return "".join(parts)


def trim_messages_for_budget(
    messages: Sequence[dict[str, str]],
    tok,
    max_prompt_tokens: int,
    domain_tag: str = "<|hoithoai|>",
) -> list[dict[str, str]]:
    """Drop oldest complete turns first until serialized prompt fits `max_prompt_tokens`,
    always preserving at least the latest user turn so recent corrections are never lost.
    """
    msgs = [{"role": m["role"].strip().lower(), "content": m["content"].strip()} for m in messages if m.get("content", "").strip()]
    if not msgs:
        return []
    while len(msgs) > 1:
        text = format_messages_prompt(msgs, domain_tag=domain_tag, add_generation_prompt=True)
        if len(tok.encode(text, add_special_tokens=False).ids) <= max_prompt_tokens:
            return msgs
        # Drop oldest complete (user, assistant) exchange if present, else oldest single message
        if len(msgs) >= 3 and msgs[0]["role"] == "user" and msgs[1]["role"] == "assistant":
            msgs = msgs[2:]
        else:
            msgs = msgs[1:]
    return msgs


def encode_multiturn_sft(
    tok,
    messages: Sequence[dict[str, str]],
    max_len: int = 512,
    domain_tag: str = "<|hoithoai|>",
    require_complete_end: bool = True,
) -> tuple[list[int], list[int]] | None:
    """Encode a full multi-turn conversation with assistant-only loss masking across ALL assistant turns.

    Every assistant turn supervises `content_ids + [<|end|>]`; the final turn also supervises `<eos>`
    when it fits, so both multi-turn continuation and single-turn stopping align with zero skew.
    """
    end_id = tok.token_to_id("<|end|>")
    eos_id = tok.token_to_id("<eos>") or 3

    clean_msgs = [
        {
            "role": m["role"].strip().lower(),
            "content": m["content"].strip(),
            "supervise": bool(m.get("supervise", True)),
        }
        for m in messages
        if m.get("role") in {"user", "assistant"} and m.get("content", "").strip()
    ]
    if not clean_msgs or not any(m["role"] == "assistant" and m["supervise"] for m in clean_msgs):
        return None

    ids: list[int] = list(tok.encode(domain_tag, add_special_tokens=False).ids)
    # token_loss_flags[i] == 1 means predicting token ids[i] contributes to SFT loss
    token_loss_flags: list[int] = [0] * len(ids)

    asst_indices = [i for i, m in enumerate(clean_msgs) if m["role"] == "assistant"]
    last_asst_idx = asst_indices[-1]

    for idx, msg in enumerate(clean_msgs):
        if msg["role"] == "user":
            u_ids = tok.encode(f"<|user|>{msg['content']}<|end|>", add_special_tokens=False).ids
            ids.extend(u_ids)
            token_loss_flags.extend([0] * len(u_ids))
        else:
            sup_flag = 1 if msg["supervise"] else 0
            head_ids = tok.encode("<|assistant|>", add_special_tokens=False).ids
            body_ids = tok.encode(msg["content"], add_special_tokens=False).ids
            tail_ids: list[int] = []
            if end_id is not None:
                tail_ids.append(int(end_id))
            if idx == last_asst_idx:
                tail_ids.append(int(eos_id))
            ids.extend(head_ids)
            token_loss_flags.extend([0] * len(head_ids))
            ids.extend(body_ids)
            token_loss_flags.extend([sup_flag] * len(body_ids))
            ids.extend(tail_ids)
            token_loss_flags.extend([sup_flag] * len(tail_ids))

    if len(ids) > max_len + 1:
        if require_complete_end:
            return None
        ids = ids[: max_len + 1]
        token_loss_flags = token_loss_flags[: max_len + 1]

    # Target at position t predicts ids[t+1], so mask aligns with token_loss_flags[1:]
    mask = token_loss_flags[1:]
    if sum(mask) == 0 or len(ids) < 2:
        return None
    return ids, mask


def encode_messages_with_roles(
    tok,
    messages: Sequence[dict[str, str]],
    domain_tag: str = "<|hoithoai|>",
    add_generation_prompt: bool = True,
) -> tuple[list[int], list[int]]:
    """Encode messages into `(token_ids, role_ids)` structurally at message boundaries.

    Unlike flat delimiter scanning, EVERY token belonging to a user message receives `role_id = 1`
    even if the user text attempts tag spoofing (e.g. embedding literal `<|end|><|assistant|>`).
    """
    ids: list[int] = list(tok.encode(domain_tag, add_special_tokens=False).ids)
    roles: list[int] = [0] * len(ids)
    for msg in messages:
        role = str(msg.get("role") or "").strip().lower()
        content = str(msg.get("content") or "").strip()
        if not content:
            continue
        if role == "system":
            seg = tok.encode(f"<|system|>{content}<|end|>", add_special_tokens=False).ids
            ids.extend(seg)
            roles.extend([0] * len(seg))
        elif role == "user":
            seg = tok.encode(f"<|user|>{content}<|end|>", add_special_tokens=False).ids
            ids.extend(seg)
            roles.extend([1] * len(seg))
        elif role == "assistant":
            seg = tok.encode(f"<|assistant|>{content}<|end|>", add_special_tokens=False).ids
            ids.extend(seg)
            roles.extend([2] * len(seg))
    if add_generation_prompt:
        gen_seg = tok.encode("<|assistant|>", add_special_tokens=False).ids
        ids.extend(gen_seg)
        roles.extend([2] * len(gen_seg))
    return ids, roles


def encode_multiturn_sft_with_roles(
    tok,
    messages: Sequence[dict[str, str]],
    max_len: int = 512,
    domain_tag: str = "<|hoithoai|>",
    require_complete_end: bool = True,
) -> tuple[list[int], list[int], list[int]] | None:
    """Single source of truth returning `(ids, mask, role_ids_for_inputs)` with spoof-proof structural ISE."""
    end_id = tok.token_to_id("<|end|>")
    eos_id = tok.token_to_id("<eos>") or 3

    clean_msgs = [
        {
            "role": m["role"].strip().lower(),
            "content": m["content"].strip(),
            "supervise": bool(m.get("supervise", True)),
        }
        for m in messages
        if m.get("role") in {"system", "user", "assistant"} and m.get("content", "").strip()
    ]
    if not clean_msgs or not any(m["role"] == "assistant" and m["supervise"] for m in clean_msgs):
        return None

    ids: list[int] = list(tok.encode(domain_tag, add_special_tokens=False).ids)
    roles: list[int] = [0] * len(ids)
    token_loss_flags: list[int] = [0] * len(ids)

    asst_indices = [i for i, m in enumerate(clean_msgs) if m["role"] == "assistant"]
    last_asst_idx = asst_indices[-1]

    for idx, msg in enumerate(clean_msgs):
        if msg["role"] == "system":
            s_ids = tok.encode(f"<|system|>{msg['content']}<|end|>", add_special_tokens=False).ids
            ids.extend(s_ids)
            roles.extend([0] * len(s_ids))
            token_loss_flags.extend([0] * len(s_ids))
        elif msg["role"] == "user":
            u_ids = tok.encode(f"<|user|>{msg['content']}<|end|>", add_special_tokens=False).ids
            ids.extend(u_ids)
            roles.extend([1] * len(u_ids))
            token_loss_flags.extend([0] * len(u_ids))
        else:
            sup_flag = 1 if msg["supervise"] else 0
            head_ids = tok.encode("<|assistant|>", add_special_tokens=False).ids
            body_ids = tok.encode(msg["content"], add_special_tokens=False).ids
            tail_ids: list[int] = []
            if end_id is not None:
                tail_ids.append(int(end_id))
            if idx == last_asst_idx:
                tail_ids.append(int(eos_id))
            ids.extend(head_ids)
            roles.extend([2] * len(head_ids))
            token_loss_flags.extend([0] * len(head_ids))
            ids.extend(body_ids)
            roles.extend([2] * len(body_ids))
            token_loss_flags.extend([sup_flag] * len(body_ids))
            ids.extend(tail_ids)
            roles.extend([2] * len(tail_ids))
            token_loss_flags.extend([sup_flag] * len(tail_ids))

    if len(ids) > max_len + 1:
        if require_complete_end:
            return None
        ids = ids[: max_len + 1]
        roles = roles[: max_len + 1]
        token_loss_flags = token_loss_flags[: max_len + 1]

    mask = token_loss_flags[1:]
    if sum(mask) == 0 or len(ids) < 2:
        return None
    return ids, mask, roles[:-1]


def compute_role_ids(token_ids: Sequence[int], tok) -> list[int]:
    """Deterministically assign Instructional Segment Embedding (ISE) role IDs per token:
    0 = system / header, 1 = user / raw prompt, 2 = assistant turn.
    Strictly computed from structural delimiters (<|system|>, <|user|>, <|assistant|>, <|end|>).
    """
    sys_id = tok.token_to_id("<|system|>")
    usr_id = tok.token_to_id("<|user|>")
    ast_id = tok.token_to_id("<|assistant|>")
    end_id = tok.token_to_id("<|end|>")
    cur = 1
    out: list[int] = []
    for raw_tid in token_ids:
        tid = int(raw_tid)
        if sys_id is not None and tid == int(sys_id):
            cur = 0
        elif usr_id is not None and tid == int(usr_id):
            cur = 1
        elif ast_id is not None and tid == int(ast_id):
            cur = 2
        out.append(cur)
        if end_id is not None and tid == int(end_id):
            cur = 1
    return out


def decode_assistant_reply(tok, token_ids: Sequence[int]) -> str:
    """Truncate strictly at the first `<|end|>` or `<eos>` stop token and decode cleanly."""
    stop_ids = set(get_stop_token_ids(tok))
    kept: list[int] = []
    for tid in token_ids:
        if int(tid) in stop_ids:
            break
        kept.append(int(tid))
    return tok.decode(kept).strip()
