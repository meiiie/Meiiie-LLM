"""True iteration-level continuous-batching CUDA inference engine for MeiiieV2.

Designed to saturate an A100 80 GB (or Blackwell) GPU for multi-user public web chat
with zero serial queue lock:
- Preallocates static BF16 KV caches ([S, max_cache_len, n_kv, hd] flat-scatterable)
  and Canon/Smear/Engram state pools for MAX_SLOTS concurrent streaming users.
- Captures native torch.cuda.CUDAGraph() buckets per (batch_bucket, kv_window) in <3s,
  eliminating 100% of Python per-layer dispatch overhead across all 20 layers.
- Transfers logits[:B_real] in ONE bulk sync per batch step instead of B stalls.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
import threading
import time
from typing import Any, Callable, Sequence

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
from meiiie.model import MeiiieV2
from meiiie.prosody import check_luc_bat
from meiiie.web_chat.engine import (
    WRITING_MODES,
    _SELF_GREETING_VOCATIVE_RE,
    _compute_non_word_token_ids,
    _compute_self_name_starter_ids,
    _detect_degeneration_loop,
)
from meiiie.web_chat.safety_guard import (
    check_sensitive_messages,
    check_sensitive_text,
    needs_stream_lookahead,
    safety_guard_enabled,
)

BATCH_BUCKETS = (1, 2, 4, 8, 16, 24, 32)
KV_WINDOW_BUCKETS = (128, 256, 512, 1024, 2048, 4096)


def _apply_rope_batched(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply per-batch-item RoPE where x is [B, H, 1, D] and cos/sin are [B, 1, 1, D/2]."""
    d2 = x.shape[-1] // 2
    x1 = x[..., :d2]
    x2 = x[..., d2:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def _pick_bucket(n: int, buckets: tuple[int, ...], cap: int) -> int:
    for b in buckets:
        if b >= n and b <= cap:
            return b
    return min(cap, max(n, 1))


@dataclass
class _CapturedGraph:
    graph: torch.cuda.CUDAGraph
    in_slots: torch.Tensor
    in_toks: torch.Tensor
    in_pos: torch.Tensor
    out_logits: torch.Tensor


@dataclass
class _ActiveSlot:
    slot_id: int
    req_id: str
    mode_id: str
    temperature: float
    top_p: float
    min_p: float
    repetition_penalty: float
    max_new_tokens: int
    eos_taper_steps: int
    eos_taper_penalty: float
    raw_domain_tag: str | None
    prompt_tokens: int
    prev_assistant_ids: list[int]
    cancel_event: threading.Event | None
    emit: Callable[[dict[str, Any]], None]
    t0: float
    pos: int
    guard_on: bool
    max_lookahead_chars: int
    generated_ids: list[int] = field(default_factory=list)
    emitted_text: str = ""
    pending_text: str = ""
    step: int = 0
    next_token_id: int = 0
    done: bool = False
    stop_reason: str = "length"
    safety_meta: dict[str, Any] | None = None


@dataclass
class _PendingRequest:
    req_id: str
    messages: list[dict[str, str]]
    mode_id: str
    max_new_tokens: int | None
    cancel_event: threading.Event | None
    emit: Callable[[dict[str, Any]], None]
    t0: float


class BatchedMeiiieGPUEngine:
    """Continuous-batching CUDA-Graphed serving engine for Meiiie-1B v4 (MeiiieV2)."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        tokenizer_path: str | Path = DEFAULT_TOKENIZER,
        *,
        device: str = "cuda",
        max_slots: int = 24,
        max_cache_len: int = 2048,
        use_cuda_graphs: bool = True,
        compile_decode: bool = False,
        compile_mode: str = "reduce-overhead",
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.tokenizer_path = Path(tokenizer_path)
        self.device = torch.device(device)
        self.dtype = torch.bfloat16 if (self.device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        self.max_slots = max(1, int(max_slots))
        self.scratch_slot = self.max_slots
        self.total_pool_slots = self.max_slots + 1

        self.tok = Tokenizer.from_file(str(self.tokenizer_path))
        self.eos_id = self.tok.token_to_id("<|eos|>")
        if self.eos_id is None:
            self.eos_id = 0
        self.stop_ids = get_stop_token_ids(self.tok)
        self._self_name_starter_ids = _compute_self_name_starter_ids(self.tok)
        self._non_word_ids = _compute_non_word_token_ids(self.tok)

        ckpt = torch.load(str(self.checkpoint_path), map_location="cpu", weights_only=False)
        cfg_dict = ckpt.get("config") or ckpt.get("model_config")
        cfg = cfg_dict if isinstance(cfg_dict, MeiiieConfig) else MeiiieConfig(**cfg_dict)
        if cfg.num_loops != 1:
            raise ValueError("BatchedMeiiieGPUEngine requires num_loops == 1")

        self.cfg = cfg
        self.max_cache_len = min(int(max_cache_len), int(cfg.max_seq_len))
        self.model = MeiiieV2(cfg)
        state = ckpt.get("model") or ckpt.get("model_state_dict") or ckpt
        if any(k.startswith("_orig_mod.") for k in state.keys()):
            state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
        self.model.load_state_dict(state, strict=True)
        self.model.to(device=self.device, dtype=self.dtype)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.rope_cos = self.model.rope_cos.to(device=self.device, dtype=self.dtype)
        self.rope_sin = self.model.rope_sin.to(device=self.device, dtype=self.dtype)

        # Layout: [S, max_cache_len, n_kv, hd] so flat (slot * max_cache_len + pos) index_copy_
        # is a single contiguous 1D scatter with ZERO temporary allocation and 100% CUDA-Graph safety!
        S = self.total_pool_slots
        L = cfg.n_layers
        n_kv = cfg.n_kv_heads
        hd = cfg.head_dim
        D = cfg.d_model
        self.canon_width = max(1, cfg.canon_kernel_size - 1) if cfg.use_canon else 0

        self.k_pools = [
            torch.zeros((S, self.max_cache_len, n_kv, hd), dtype=self.dtype, device=self.device)
            for _ in range(L)
        ]
        self.v_pools = [
            torch.zeros((S, self.max_cache_len, n_kv, hd), dtype=self.dtype, device=self.device)
            for _ in range(L)
        ]
        self.canon_attn_pools = (
            [torch.zeros((S, self.canon_width, D), dtype=self.dtype, device=self.device) for _ in range(L)]
            if cfg.use_canon
            else []
        )
        self.canon_mlp_pools = (
            [torch.zeros((S, self.canon_width, D), dtype=self.dtype, device=self.device) for _ in range(L)]
            if cfg.use_canon
            else []
        )
        self.prev_embed_pool = (
            torch.zeros((S, 1, D), dtype=self.dtype, device=self.device)
            if self.model.smear is not None
            else None
        )
        self.prev_id_pool = torch.zeros((S, 1), dtype=torch.long, device=self.device)
        self._ar_cache = torch.arange(self.max_cache_len, dtype=torch.long, device=self.device)

        # Detect whether SDPA supports enable_gqa=True together with explicit bool attn_mask on CUDA
        self._sdpa_gqa_mask = False
        if self.device.type == "cuda":
            try:
                _q = torch.zeros((1, cfg.n_heads, 1, hd), dtype=self.dtype, device=self.device)
                _k = torch.zeros((1, n_kv, 8, hd), dtype=self.dtype, device=self.device)
                _v = torch.zeros((1, n_kv, 8, hd), dtype=self.dtype, device=self.device)
                _m = torch.ones((1, 1, 1, 8), dtype=torch.bool, device=self.device)
                F.scaled_dot_product_attention(_q, _k, _v, attn_mask=_m, is_causal=False, enable_gqa=True)
                self._sdpa_gqa_mask = True
            except Exception:
                self._sdpa_gqa_mask = False

        self.use_cuda_graphs = bool((use_cuda_graphs or compile_decode) and self.device.type == "cuda")
        self.compiled = self.use_cuda_graphs
        self._graphs: dict[tuple[int, int], _CapturedGraph] = {}

        # Scheduler state & live metrics
        self._cond = threading.Condition()
        self._pending: deque[_PendingRequest] = deque()
        self._active: dict[int, _ActiveSlot] = {}
        self._free_slots: deque[int] = deque(range(self.max_slots))
        self._stop_flag = False
        self._started = False
        self._thread: threading.Thread | None = None

        self._stats_lock = threading.Lock()
        self.total_requests = 0
        self.total_tokens = 0
        self.recent_tok_s: deque[float] = deque(maxlen=64)
        self.peak_concurrent = 0
        self._req_counter = 0

    def _decode_step_eager(
        self,
        slot_ids: torch.Tensor,
        token_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_win: int,
    ) -> torch.Tensor:
        """Execute ONE exact batched decode step across B=slot_ids.size(0) independent user slots."""
        m = self.model
        B = slot_ids.size(0)
        h = m.embed(token_ids)  # [B, 1, D]
        if m.role_embed is not None:
            # Assistant decode tokens always carry role=2 (constant inside CUDA Graph, zero extra inputs!)
            h = h + m.role_embed.weight[2].to(h.dtype).view(1, 1, -1)

        if m.smear is not None and self.prev_embed_pool is not None:
            prev_emb = self.prev_embed_pool.index_select(0, slot_ids)
            new_prev = h.clone()
            h = h + torch.tanh(m.smear.gate).to(h.dtype) * prev_emb
            self.prev_embed_pool.index_copy_(0, slot_ids, new_prev)

        if m.engram is not None:
            prev_id = self.prev_id_pool.index_select(0, slot_ids)
            h = m.engram._mix(h, token_ids, prev_id, None)
            self.prev_id_pool.index_copy_(0, slot_ids, token_ids)

        cos = self.rope_cos.index_select(0, positions)[:, None, None, :]
        sin = self.rope_sin.index_select(0, positions)[:, None, None, :]
        flat_idx = slot_ids * self.max_cache_len + positions  # [B]
        valid_mask = (self._ar_cache[:kv_win].unsqueeze(0) <= positions.unsqueeze(1))[:, None, None, :]

        blocks: list[torch.Tensor] = [h]
        partial: torch.Tensor | None = None
        v0: torch.Tensor | None = None
        w_canon = self.canon_width
        S = self.total_pool_slots
        M = self.max_cache_len

        for idx, layer in enumerate(m.layers):
            h_in = h
            if layer.use_attnres:
                h_in = layer.attn_res(blocks, partial) if layer.attn_res is not None else blocks[0]
            x = layer.attn_norm(h_in)

            if layer.use_canon:
                hist = self.canon_attn_pools[idx].index_select(0, slot_ids)
                cw = layer.canon_attn.weight.to(x.dtype)
                cb = layer.canon_attn.bias.to(x.dtype)
                out_c = x * (1.0 + cw[:, w_canon]) + cb
                for j in range(w_canon):
                    out_c = out_c + hist[:, j : j + 1, :] * cw[:, j]
                new_hist = torch.cat((hist[:, 1:, :], x), dim=1) if w_canon > 1 else x
                self.canon_attn_pools[idx].index_copy_(0, slot_ids, new_hist)
                x = out_c

            attn = layer.attn
            if attn.fused_projections:
                qkv = attn.qkv_proj(x)
                q_raw, k_raw, v_raw = qkv.split((attn._q_dim, attn._kv_dim, attn._kv_dim), dim=-1)
            else:
                q_raw = attn.q_proj(x)
                k_raw = attn.k_proj(x)
                v_raw = attn.v_proj(x)
            q = q_raw.view(B, 1, attn.n_heads, attn.head_dim).transpose(1, 2)
            k = k_raw.view(B, 1, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
            v = v_raw.view(B, 1, attn.n_kv_heads, attn.head_dim).transpose(1, 2)

            if attn.use_qk_norm:
                q = attn.q_norm(q)
                k = attn.k_norm(k)

            q = _apply_rope_batched(q, cos, sin)
            k = _apply_rope_batched(k, cos, sin)

            if v0 is None:
                v0 = v
            elif attn.use_value_residual:
                lam = torch.sigmoid(attn.val_res_lambda).to(v.dtype)
                v = (1.0 - lam) * v + lam * v0

            # Fast 1D flat scatter into [S * M, n_kv, hd] (zero temp copy, CUDA-Graph safe)
            k_pool = self.k_pools[idx]
            v_pool = self.v_pools[idx]
            k_pool.view(S * M, attn.n_kv_heads, attn.head_dim).index_copy_(0, flat_idx, k.squeeze(2))
            v_pool.view(S * M, attn.n_kv_heads, attn.head_dim).index_copy_(0, flat_idx, v.squeeze(2))

            # Slice :kv_win FIRST (zero-copy view) BEFORE selecting B active slots!
            k_slice = k_pool[:, :kv_win, :, :].index_select(0, slot_ids).transpose(1, 2)  # [B, n_kv, kv_win, hd]
            v_slice = v_pool[:, :kv_win, :, :].index_select(0, slot_ids).transpose(1, 2)

            if self._sdpa_gqa_mask and attn.n_rep > 1:
                attn_out = F.scaled_dot_product_attention(
                    q, k_slice, v_slice, attn_mask=valid_mask, is_causal=False, enable_gqa=True
                )
            else:
                if attn.n_rep > 1:
                    k_exp = (
                        k_slice.unsqueeze(2)
                        .expand(B, attn.n_kv_heads, attn.n_rep, kv_win, attn.head_dim)
                        .reshape(B, attn.n_heads, kv_win, attn.head_dim)
                    )
                    v_exp = (
                        v_slice.unsqueeze(2)
                        .expand(B, attn.n_kv_heads, attn.n_rep, kv_win, attn.head_dim)
                        .reshape(B, attn.n_heads, kv_win, attn.head_dim)
                    )
                else:
                    k_exp, v_exp = k_slice, v_slice
                attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=valid_mask, is_causal=False)

            delta_a = attn.o_proj(attn_out.transpose(1, 2).contiguous().view(B, 1, attn.n_heads * attn.head_dim))

            if layer.use_attnres:
                partial = delta_a if partial is None else partial + delta_a
                h = layer.mlp_res(blocks, partial)
            else:
                h = h + delta_a

            x_m = layer.mlp_norm(h)
            if layer.use_canon:
                hist_m = self.canon_mlp_pools[idx].index_select(0, slot_ids)
                cw_m = layer.canon_mlp.weight.to(x_m.dtype)
                cb_m = layer.canon_mlp.bias.to(x_m.dtype)
                out_m = x_m * (1.0 + cw_m[:, w_canon]) + cb_m
                for j in range(w_canon):
                    out_m = out_m + hist_m[:, j : j + 1, :] * cw_m[:, j]
                new_hist_m = torch.cat((hist_m[:, 1:, :], x_m), dim=1) if w_canon > 1 else x_m
                self.canon_mlp_pools[idx].index_copy_(0, slot_ids, new_hist_m)
                x_m = out_m

            delta_m = layer.mlp(x_m)
            if layer.use_attnres:
                partial = partial + delta_m
                if (idx + 1) % m.cfg.attnres_block_size == 0:
                    blocks.append(partial)
                    partial = None
            else:
                h = h + delta_m

        if m.final_res is not None:
            h = m.final_res(blocks, partial)
        h = m.final_norm(h)
        logits = m.lm_head(h[:, 0, :]).float()
        cap = m.cfg.logit_softcap
        if cap and cap > 0:
            logits = cap * torch.tanh(logits / cap)
        return logits

    def _get_or_capture_graph(self, b_pad: int, kv_win: int) -> _CapturedGraph:
        key = (b_pad, kv_win)
        cg = self._graphs.get(key)
        if cg is not None:
            return cg
        in_slots = torch.full((b_pad,), self.scratch_slot, dtype=torch.long, device=self.device)
        in_toks = torch.zeros((b_pad, 1), dtype=torch.long, device=self.device)
        in_pos = torch.zeros((b_pad,), dtype=torch.long, device=self.device)

        # Warmup on side stream before CUDA Graph capture
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s), torch.inference_mode():
            for _ in range(3):
                _ = self._decode_step_eager(in_slots, in_toks, in_pos, kv_win)
        torch.cuda.current_stream(self.device).wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g), torch.inference_mode():
            out_logits = self._decode_step_eager(in_slots, in_toks, in_pos, kv_win)
        torch.cuda.synchronize(self.device)

        cg = _CapturedGraph(g, in_slots, in_toks, in_pos, out_logits)
        self._graphs[key] = cg
        return cg

    def _run_decode_bucket(
        self,
        slot_id_list: list[int],
        tok_id_list: list[int],
        pos_list: list[int],
        b_pad: int,
        kv_win: int,
    ) -> torch.Tensor:
        if self.use_cuda_graphs:
            try:
                cg = self._get_or_capture_graph(b_pad, kv_win)
                cg.in_slots.copy_(torch.tensor(slot_id_list, dtype=torch.long), non_blocking=True)
                cg.in_toks.copy_(torch.tensor(tok_id_list, dtype=torch.long).unsqueeze(1), non_blocking=True)
                cg.in_pos.copy_(torch.tensor(pos_list, dtype=torch.long), non_blocking=True)
                cg.graph.replay()
                return cg.out_logits
            except Exception:
                self.use_cuda_graphs = False
                self.compiled = False
        sids = torch.tensor(slot_id_list, dtype=torch.long, device=self.device)
        tids = torch.tensor(tok_id_list, dtype=torch.long, device=self.device).unsqueeze(1)
        poss = torch.tensor(pos_list, dtype=torch.long, device=self.device)
        with torch.inference_mode():
            return self._decode_step_eager(sids, tids, poss, kv_win)

    def warmup(self, batch_sizes: Sequence[int] = (1, 2, 4, 8, 16), kv_windows: Sequence[int] = (256, 512)) -> None:
        """Pre-capture native CUDA Graphs for common concurrency buckets in ~2s."""
        if not self.use_cuda_graphs:
            return
        for b in batch_sizes:
            if b > self.max_slots:
                continue
            for kv_w in kv_windows:
                if kv_w > self.max_cache_len:
                    continue
                self._get_or_capture_graph(b, kv_w)

    def start(self) -> None:
        if self._started:
            return
        self._stop_flag = False
        self._thread = threading.Thread(target=self._scheduler_loop, name="meiiie-gpu-batch-sched", daemon=True)
        self._thread.start()
        self._started = True

    def stop(self) -> None:
        self._stop_flag = True
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self._started = False

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self.tok.encode(text, add_special_tokens=False).ids)

    def build_prompt(self, messages: Sequence[dict[str, str]], mode_id: str, max_new_tokens: int) -> str:
        mode = WRITING_MODES.get(mode_id, WRITING_MODES["chat"])
        if mode.raw_domain_tag is not None:
            user_msgs = [m.get("content", "").strip() for m in messages if m.get("role") == "user"]
            seed = user_msgs[-1] if user_msgs else ""
            return f"{mode.raw_domain_tag}{seed}"
        budget = max(128, self.max_cache_len - max_new_tokens - 32)
        trimmed = trim_messages_for_budget(messages, self.tok, max_prompt_tokens=budget)
        return format_messages_prompt(trimmed, add_generation_prompt=True)

    @staticmethod
    def _sample_row_cpu(
        logits_1d_cpu: torch.Tensor,
        *,
        generated_ids: Sequence[int],
        temperature: float,
        top_p: float,
        min_p: float = 0.0,
        repetition_penalty: float,
        prev_assistant_ids: Sequence[int] = (),
        banned_next_ids: Sequence[int] = (),
        stop_ids: Sequence[int] = (),
        non_word_ids: frozenset[int] = frozenset(),
        eos_taper_steps: int = 0,
        eos_taper_penalty: float = 0.0,
    ) -> int:
        scores = logits_1d_cpu.clone()
        if banned_next_ids:
            for tid in banned_next_ids:
                if 0 <= int(tid) < scores.numel():
                    scores[int(tid)] = float("-inf")
        # Mathematically block consecutive punctuation/quote spam (e.g. '''''' or .....)
        if non_word_ids and len(generated_ids) >= 2 and generated_ids[-1] == generated_ids[-2]:
            last_tid = int(generated_ids[-1])
            if last_tid in non_word_ids and 0 <= last_tid < scores.numel():
                scores[last_tid] = float("-inf")
        if repetition_penalty != 1.0 and generated_ids:
            recent = generated_ids[-160:]
            seen = torch.tensor(sorted(set(recent)), dtype=torch.long)
            vals = scores[seen]
            scores[seen] = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
            # Linear frequency penalty over last 48 tokens (heavy for pure punctuation/quotes)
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
                        frac = 1.0 - (step / float(eos_taper_steps))
                        for sid in valid_stops:
                            scores[sid] -= eos_taper_penalty * frac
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
            # Cross-turn 4-gram anti-echo damper across the last 6 assistant turns in the session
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
            k = min(160, int(scaled.numel()))
            top_vals, top_idx = torch.topk(scaled, k=k, largest=True, sorted=True)
            sorted_probs = F.softmax(top_vals, dim=-1)
            if min_p > 0.0:
                p_max = sorted_probs[0]
                keep = sorted_probs >= (p_max * min_p)
                keep[0] = True
                sorted_probs = torch.where(keep, sorted_probs, torch.zeros_like(sorted_probs))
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
    def _inspect_prosody(text: str, mode_id: str) -> dict[str, Any] | None:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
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

    def submit_stream(
        self,
        *,
        messages: Sequence[dict[str, str]],
        mode_id: str = "chat",
        max_new_tokens: int | None = None,
        cancel_event: threading.Event | None = None,
        emit: Callable[[dict[str, Any]], None],
    ) -> None:
        """Enqueue a streaming request for immediate batched GPU execution."""
        if not self._started:
            self.start()
        t0 = time.perf_counter()
        blocked_in, in_cat, in_refusal = check_sensitive_messages(messages)
        if blocked_in and in_refusal:
            emit({"type": "delta", "text": in_refusal})
            dt = max(time.perf_counter() - t0, 1e-6)
            emit(
                {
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
            )
            emit({"type": "_eof"})
            return

        with self._cond:
            self._req_counter += 1
            req = _PendingRequest(
                req_id=f"req_{self._req_counter}",
                messages=[dict(m) for m in messages],
                mode_id=mode_id if mode_id in WRITING_MODES else "chat",
                max_new_tokens=max_new_tokens,
                cancel_event=cancel_event,
                emit=emit,
                t0=t0,
            )
            self._pending.append(req)
            self._cond.notify()

    def _prefill_into_slot(self, slot_id: int, req: _PendingRequest) -> _ActiveSlot | None:
        if req.cancel_event is not None and req.cancel_event.is_set():
            req.emit({"type": "_eof"})
            return None

        mode = WRITING_MODES.get(req.mode_id, WRITING_MODES["chat"])
        # No artificial low output cap: allow generating cleanly up to the full remaining KV cache!
        prompt_role_list: list[int] | None = None
        if mode.raw_domain_tag is None:
            budget = max(128, self.max_cache_len - min(mode.max_new_tokens, self.max_cache_len // 2) - 32)
            trimmed = trim_messages_for_budget(req.messages, self.tok, max_prompt_tokens=budget)
            prompt_ids, prompt_role_list = encode_messages_with_roles(self.tok, trimmed, add_generation_prompt=True)
            if not prompt_ids:
                prompt_ids, prompt_role_list = [self.eos_id], [1]
        else:
            prompt_text = self.build_prompt(req.messages, mode.id, min(mode.max_new_tokens, self.max_cache_len // 2))
            prompt_ids = self.tok.encode(prompt_text, add_special_tokens=False).ids or [self.eos_id]
        max_prompt = max(64, self.max_cache_len - 256)
        if len(prompt_ids) > max_prompt:
            prompt_ids = prompt_ids[-max_prompt:]
            if prompt_role_list is not None:
                prompt_role_list = prompt_role_list[-max_prompt:]
        prompt_len = len(prompt_ids)
        remaining_ctx = max(64, self.max_cache_len - prompt_len - 4)
        requested = mode.max_new_tokens if req.max_new_tokens is None else max(16, int(req.max_new_tokens))
        limit = min(requested, remaining_ctx)

        prev_asst_ids: list[int] = []
        seen_asst = 0
        for m in reversed(req.messages):
            if m.get("role") == "assistant" and str(m.get("content") or "").strip():
                ids_m = self.tok.encode(str(m["content"]).strip(), add_special_tokens=False).ids
                if ids_m:
                    if prev_asst_ids:
                        prev_asst_ids.append(-1)
                    prev_asst_ids.extend(ids_m)
                    seen_asst += 1
                    if seen_asst >= 6:
                        break

        x = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        r_ids = (
            torch.tensor(
                [prompt_role_list if prompt_role_list is not None else compute_role_ids(prompt_ids, self.tok)],
                dtype=torch.long,
                device=self.device,
            )
            if self.model.role_embed is not None
            else None
        )
        with torch.inference_mode():
            logits, past_kv = self.model.forward_step(
                x, past_kv=None, role_ids=r_ids, respect_doc_boundaries=False, last_token_only=True
            )
            logits_cpu = logits[0, -1, :].float().cpu()

        # Copy prefill KV ([1, n_kv, T, hd] -> transpose to [T, n_kv, hd]) into static pool
        for idx, layer_cache in enumerate(past_kv.layers):
            self.k_pools[idx][slot_id, :prompt_len, :, :] = layer_cache.key[0].transpose(0, 1)
            self.v_pools[idx][slot_id, :prompt_len, :, :] = layer_cache.value[0].transpose(0, 1)
            if self.cfg.use_canon:
                if layer_cache.canon_attn is not None:
                    self.canon_attn_pools[idx][slot_id].copy_(layer_cache.canon_attn[0])
                if layer_cache.canon_mlp is not None:
                    self.canon_mlp_pools[idx][slot_id].copy_(layer_cache.canon_mlp[0])
        if self.prev_embed_pool is not None and past_kv.prev_embed is not None:
            self.prev_embed_pool[slot_id].copy_(past_kv.prev_embed[0])
        self.prev_id_pool[slot_id, 0] = int(prompt_ids[-1])

        guard_on = safety_guard_enabled()
        slot = _ActiveSlot(
            slot_id=slot_id,
            req_id=req.req_id,
            mode_id=mode.id,
            temperature=mode.temperature,
            top_p=mode.top_p,
            min_p=mode.min_p,
            repetition_penalty=mode.repetition_penalty,
            max_new_tokens=limit,
            eos_taper_steps=mode.eos_taper_steps,
            eos_taper_penalty=mode.eos_taper_penalty,
            raw_domain_tag=mode.raw_domain_tag,
            prompt_tokens=prompt_len,
            prev_assistant_ids=prev_asst_ids,
            cancel_event=req.cancel_event,
            emit=req.emit,
            t0=req.t0,
            pos=prompt_len,
            guard_on=guard_on,
            max_lookahead_chars=28 if guard_on else 0,
        )
        self._apply_sampled_token(slot, logits_cpu)
        return slot

    def _apply_sampled_token(self, slot: _ActiveSlot, logits_1d_cpu: torch.Tensor) -> None:
        banned_ids: tuple[int, ...] = ()
        if slot.raw_domain_tag is None and self._self_name_starter_ids:
            if slot.step == 0:
                banned_ids = self._self_name_starter_ids
            elif slot.step < 18 and slot.generated_ids:
                if _SELF_GREETING_VOCATIVE_RE.search(self.tok.decode(slot.generated_ids)):
                    banned_ids = self._self_name_starter_ids

        next_id = self._sample_row_cpu(
            logits_1d_cpu,
            generated_ids=slot.generated_ids,
            temperature=slot.temperature,
            top_p=slot.top_p,
            min_p=slot.min_p,
            repetition_penalty=slot.repetition_penalty,
            prev_assistant_ids=slot.prev_assistant_ids,
            banned_next_ids=banned_ids,
            stop_ids=self.stop_ids,
            non_word_ids=self._non_word_ids,
            eos_taper_steps=slot.eos_taper_steps,
            eos_taper_penalty=slot.eos_taper_penalty,
        )
        if next_id in self.stop_ids:
            slot.stop_reason = "stop"
            slot.done = True
            return

        slot.generated_ids.append(next_id)
        slot.next_token_id = next_id
        slot.step += 1

        decoded = self.tok.decode(slot.generated_ids).rstrip("\ufffd")
        degen, cleaned_decoded = _detect_degeneration_loop(decoded, slot.generated_ids)
        if degen:
            slot.generated_ids.pop()
            slot.pending_text = ""
            slot.stop_reason = "stop"
            slot.done = True
            if len(cleaned_decoded) > len(slot.emitted_text) and cleaned_decoded.startswith(slot.emitted_text):
                tail = cleaned_decoded[len(slot.emitted_text) :]
                if tail:
                    slot.emitted_text += tail
                    slot.emit({"type": "delta", "text": tail})
            return
        if slot.guard_on:
            blocked_out, out_cat, out_refusal = check_sensitive_text(decoded)
            if blocked_out and out_refusal:
                slot.safety_meta = {"triggered": True, "stage": "output", "category": out_cat}
                slot.stop_reason = "safety_guard"
                slot.emitted_text = out_refusal
                slot.pending_text = ""
                slot.emit({"type": "delta", "text": out_refusal})
                slot.done = True
                return

        if len(decoded) > len(slot.emitted_text) + len(slot.pending_text):
            fresh = decoded[len(slot.emitted_text) + len(slot.pending_text) :]
            if slot.guard_on and needs_stream_lookahead(slot.pending_text + fresh):
                slot.pending_text += fresh
                if len(slot.pending_text) > slot.max_lookahead_chars:
                    flush = slot.pending_text[: -slot.max_lookahead_chars]
                    slot.pending_text = slot.pending_text[-slot.max_lookahead_chars :]
                    slot.emitted_text += flush
                    slot.emit({"type": "delta", "text": flush})
            else:
                to_emit = slot.pending_text + fresh
                slot.pending_text = ""
                slot.emitted_text += to_emit
                slot.emit({"type": "delta", "text": to_emit})

        if slot.step >= slot.max_new_tokens or slot.pos >= self.max_cache_len - 1:
            slot.stop_reason = "length"
            slot.done = True

    def _finish_slot(self, slot: _ActiveSlot) -> None:
        if slot.safety_meta is not None:
            final_text = slot.emitted_text
        else:
            if slot.pending_text:
                slot.emitted_text += slot.pending_text
                slot.emit({"type": "delta", "text": slot.pending_text})
                slot.pending_text = ""
            final_text = self.tok.decode(slot.generated_ids).strip()
            if len(final_text) > len(slot.emitted_text) and final_text.startswith(slot.emitted_text):
                tail = final_text[len(slot.emitted_text) :]
                if tail:
                    slot.emit({"type": "delta", "text": tail})

        dt = max(time.perf_counter() - slot.t0, 1e-6)
        n_tok = len(slot.generated_ids)
        tps = round(n_tok / dt, 1)
        with self._stats_lock:
            self.total_requests += 1
            self.total_tokens += n_tok
            if n_tok >= 4:
                self.recent_tok_s.append(tps)

        slot.emit(
            {
                "type": "done",
                "content": final_text,
                "prompt_tokens": slot.prompt_tokens,
                "completion_tokens": n_tok,
                "latency_ms": int(dt * 1000),
                "tokens_per_sec": tps,
                "stop_reason": slot.stop_reason,
                "metadata": {
                    "fact_edit": None,
                    "luc_bat": self._inspect_prosody(final_text, slot.mode_id),
                    "safety_guard": slot.safety_meta,
                    "backend": "a100_batched_gpu",
                },
            }
        )
        slot.emit({"type": "_eof"})

    def _scheduler_loop(self) -> None:
        while not self._stop_flag:
            with self._cond:
                while not self._stop_flag and not self._pending and not self._active:
                    self._cond.wait(timeout=0.5)
                if self._stop_flag:
                    break
                to_admit: list[tuple[int, _PendingRequest]] = []
                while self._pending and self._free_slots:
                    sid = self._free_slots.popleft()
                    to_admit.append((sid, self._pending.popleft()))

            for sid, req in to_admit:
                try:
                    slot = self._prefill_into_slot(sid, req)
                except Exception as exc:
                    req.emit({"type": "error", "message": f"GPU prefill error: {exc}"})
                    req.emit({"type": "_eof"})
                    with self._cond:
                        self._free_slots.append(sid)
                    continue
                if slot is None:
                    with self._cond:
                        self._free_slots.append(sid)
                    continue
                if slot.done:
                    self._finish_slot(slot)
                    with self._cond:
                        self._free_slots.append(sid)
                else:
                    self._active[sid] = slot

            if not self._active:
                continue

            cancelled_sids = [
                sid
                for sid, sl in self._active.items()
                if sl.cancel_event is not None and sl.cancel_event.is_set()
            ]
            for sid in cancelled_sids:
                sl = self._active.pop(sid)
                sl.stop_reason = "cancelled"
                self._finish_slot(sl)
                with self._cond:
                    self._free_slots.append(sid)

            if not self._active:
                continue

            active_list = list(self._active.values())
            B_real = len(active_list)
            with self._stats_lock:
                if B_real > self.peak_concurrent:
                    self.peak_concurrent = B_real

            max_pos = max(sl.pos for sl in active_list)
            if self.use_cuda_graphs:
                B_pad = _pick_bucket(B_real, BATCH_BUCKETS, self.max_slots)
                kv_win = _pick_bucket(max_pos + 1, KV_WINDOW_BUCKETS, self.max_cache_len)
            else:
                B_pad = B_real
                kv_win = min(self.max_cache_len, max_pos + 1)

            slot_id_list = [sl.slot_id for sl in active_list] + [self.scratch_slot] * (B_pad - B_real)
            tok_id_list = [sl.next_token_id for sl in active_list] + [0] * (B_pad - B_real)
            pos_list = [sl.pos for sl in active_list] + [0] * (B_pad - B_real)

            try:
                logits_gpu = self._run_decode_bucket(slot_id_list, tok_id_list, pos_list, B_pad, kv_win)
                # ONE bulk D2H transfer for all B_real active users (zero per-user GPU stall!)
                logits_cpu = logits_gpu[:B_real].cpu()
            except Exception as exc:
                for sl in active_list:
                    sl.emit({"type": "error", "message": f"GPU decode error: {exc}"})
                    sl.emit({"type": "_eof"})
                with self._cond:
                    for sl in active_list:
                        self._active.pop(sl.slot_id, None)
                        self._free_slots.append(sl.slot_id)
                continue

            finished_sids: list[int] = []
            for i, sl in enumerate(active_list):
                sl.pos += 1
                self._apply_sampled_token(sl, logits_cpu[i])
                if sl.done:
                    finished_sids.append(sl.slot_id)

            for sid in finished_sids:
                sl = self._active.pop(sid)
                self._finish_slot(sl)
                with self._cond:
                    self._free_slots.append(sid)

    def health_snapshot(self) -> dict[str, Any]:
        with self._stats_lock:
            avg_tps = round(sum(self.recent_tok_s) / len(self.recent_tok_s), 1) if self.recent_tok_s else 0.0
            stats = {
                "total_requests": self.total_requests,
                "total_tokens": self.total_tokens,
                "avg_user_tok_s": avg_tps,
                "peak_concurrent": self.peak_concurrent,
            }
        vram_used = 0.0
        vram_total = 0.0
        gpu_name = "cpu"
        if self.device.type == "cuda":
            gpu_name = torch.cuda.get_device_name(self.device)
            vram_used = round(torch.cuda.memory_allocated(self.device) / (1024**3), 2)
            vram_total = round(torch.cuda.get_device_properties(self.device).total_memory / (1024**3), 2)
        return {
            "ok": True,
            "gpu_name": gpu_name,
            "vram_used_gb": vram_used,
            "vram_total_gb": vram_total,
            "active_slots": len(self._active),
            "pending_requests": len(self._pending),
            "max_slots": self.max_slots,
            "max_cache_len": self.max_cache_len,
            "cuda_graphs": self.use_cuda_graphs,
            "captured_graphs": len(self._graphs),
            "sdpa_gqa_mask": self._sdpa_gqa_mask,
            "checkpoint": self.checkpoint_path.name,
            **stats,
        }
