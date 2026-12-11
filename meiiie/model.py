"""MeiiieV2: Canon + EngramLite + Block AttnRes + GQA/QK-Norm + Optional Loop."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from meiiie.config import MeiiieConfig


def _softcap(logits, cap):
    logits = logits.float()
    return cap * torch.tanh(logits / cap) if cap and cap > 0 else logits


def _token_statistics(logits, targets):
    lse = torch.logsumexp(logits, dim=-1)
    selected = logits.gather(-1, targets.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    return lse - selected, lse


def _project_statistics(hidden, weight, targets, softcap):
    return _token_statistics(_softcap(F.linear(hidden, weight), softcap), targets)


def _chunked_statistics(hidden, weight, targets, softcap, chunk_tokens):
    """Recompute each vocabulary tile in backward so autograd cannot retain all tiles."""
    if chunk_tokens < 1:
        raise ValueError("chunk_tokens must be positive")
    flat = hidden.reshape(-1, hidden.size(-1))
    labels = targets.reshape(-1)
    nlls, normalizers = [], []
    for start in range(0, flat.size(0), chunk_tokens):
        end = start + chunk_tokens
        args = (flat[start:end], weight, labels[start:end], softcap)
        if torch.is_grad_enabled() and flat.size(0) > chunk_tokens:
            nll, lse = checkpoint(_project_statistics, *args, use_reentrant=False, preserve_rng_state=False)
        else:
            nll, lse = _project_statistics(*args)
        nlls.append(nll)
        normalizers.append(lse)
    return torch.cat(nlls).view_as(targets), torch.cat(normalizers).view_as(targets)


def _reduce_statistics(nll, lse, targets, z_loss_weight, ignore_index_present):
    if ignore_index_present is False:
        return nll.mean(), z_loss_weight * lse.square().mean()
    valid = targets != -100
    count = valid.sum().clamp_min(1)
    return (nll * valid).sum() / count, z_loss_weight * (lse.square() * valid).sum() / count


def chunked_cross_entropy_and_z_loss(hidden, lm_head_weight, targets, softcap, z_loss_weight,
                                     chunk_tokens=4096, ignore_index_present=None):
    """Return FP32 mean CE and weighted z-loss over non-ignored targets."""
    nll, lse = _chunked_statistics(hidden, lm_head_weight, targets, softcap, chunk_tokens)
    return _reduce_statistics(nll, lse, targets, z_loss_weight, ignore_index_present)


def _detect_sdpa_gqa() -> bool:
    try:
        q = torch.zeros((1, 2, 2, 4))
        k = torch.zeros((1, 1, 2, 4))
        v = torch.zeros((1, 1, 2, 4))
        F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        return True
    except TypeError:
        return False


_SDPA_SUPPORTS_GQA = _detect_sdpa_gqa()


@dataclass
class LayerCache:
    key: torch.Tensor
    value: torch.Tensor
    canon_attn: torch.Tensor | None
    canon_mlp: torch.Tensor | None


@dataclass
class KVCache:
    layers: list[LayerCache]
    prev_embed: torch.Tensor | None
    prev_ids: torch.Tensor
    doc_ids: torch.Tensor | None
    seq_len: int | None = None


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # CPU inference fast path: single fused C++ AVX kernel (zero FP32 casts/temp tensors).
        if not torch.is_grad_enabled() and x.device.type == "cpu" and hasattr(F, "rms_norm"):
            w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
            return F.rms_norm(x, (x.size(-1),), w, self.eps)
        # Pure pointwise FP32-variance RMSNorm: Inductor fuses this directly with CanonLayer
        # into a single Triton kernel and avoids opaque aten::_fused_rms_norm_backward overhead.
        orig_dtype = x.dtype
        x_f = x.float()
        norm = x_f * torch.rsqrt(x_f.square().mean(dim=-1, keepdim=True) + self.eps)
        return (norm * self.weight.float()).to(orig_dtype)


def build_rope_cache(
    max_seq_len: int,
    head_dim: int,
    theta: float,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D], cos/sin: [T, D/2]
    d2 = x.shape[-1] // 2
    x1 = x[..., :d2]
    x2 = x[..., d2:]
    c = (cos if cos.dtype == x.dtype else cos.to(x.dtype))[None, None, :, :]
    s = (sin if sin.dtype == x.dtype else sin.to(x.dtype))[None, None, :, :]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


def compute_doc_ids(input_ids: torch.Tensor, eos_token_id: int) -> torch.Tensor:
    """Assign monotonic document IDs per token; a new document begins right after EOS."""
    is_eos = (input_ids == eos_token_id).to(torch.long)
    shifted = F.pad(is_eos[:, :-1], (1, 0), value=0)
    return torch.cumsum(shifted, dim=1)


class SmearGate(nn.Module):
    """Lightweight bigram embedding blend (Parameter Golf 2026), document-boundary safe."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.gate = nn.Parameter(torch.zeros(d_model))

    def forward(self, x: torch.Tensor, doc_ids: torch.Tensor | None = None) -> torch.Tensor:
        prev = F.pad(x[:, :-1, :], (0, 0, 1, 0))
        if doc_ids is not None:
            same_doc = (doc_ids[:, 1:] == doc_ids[:, :-1]).to(x.dtype)
            same_doc = F.pad(same_doc, (1, 0), value=0.0).unsqueeze(-1)
            prev = prev * same_doc
        return x + torch.tanh(self.gate) * prev


class CanonLayer(nn.Module):
    """Causal depthwise 1D local token mixer (Allen-Zhu Canon layers, k=4 for Vietnamese compounds)."""

    def __init__(self, dim: int, kernel_size: int = 4) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.use_triton_canon = False
        self.weight = nn.Parameter(torch.zeros(dim, kernel_size))
        self.bias = nn.Parameter(torch.zeros(dim))
        # Initialize as near-identity residual perturbation so early training stays smooth
        with torch.no_grad():
            self.weight[:, -1] = 0.0

    def forward(self, x: torch.Tensor, doc_ids: torch.Tensor | None = None) -> torch.Tensor:
        if self.use_triton_canon and doc_ids is None and self.kernel_size == 4 and x.is_cuda:
            from meiiie.triton_ops import triton_canon4

            return triton_canon4(x, self.weight, self.bias)
        # x: [B, T, D]; pure contiguous [B, T, D] 4-tap shifted sum (no transpose / cuDNN conv1d,
        # fuses directly with preceding RMSNorm inside torch.compile Triton kernels; 100% branchless).
        T = x.size(1)
        k = self.kernel_size
        w = self.weight.to(x.dtype)  # [D, k]
        out = x * (1.0 + w[:, k - 1]) + self.bias.to(x.dtype)
        for offset in range(1, min(k, T)):
            shifted = F.pad(x[:, :-offset, :], (0, 0, offset, 0))
            if doc_ids is not None:
                same_doc = (doc_ids[:, offset:] == doc_ids[:, :-offset]).to(x.dtype)
                same_doc = F.pad(same_doc, (offset, 0), value=0.0).unsqueeze(-1)
                shifted = shifted * same_doc
            out = out + shifted * w[:, k - 1 - offset]
        return out

    def forward_step(self, x, history, doc_ids):
        """Replay only the receptive field, retaining normalized inputs to this mixer."""
        length = x.size(1)
        width = self.kernel_size - 1
        # Fast path for single-token autoregressive decode (zero F.pad, zero dead timesteps)
        if length == 1 and doc_ids is None and history is not None and history.size(1) == width:
            w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
            b = self.bias if self.bias.dtype == x.dtype else self.bias.to(x.dtype)
            out = x * (1.0 + w[:, width]) + b
            for j in range(width):
                out = out + history[:, j : j + 1, :] * w[:, j]
            new_history = torch.cat((history[:, 1:, :], x), dim=1) if width > 1 else x
            return out, new_history
        if history is not None:
            x = torch.cat((history, x), dim=1)
        local_docs = None
        if doc_ids is not None:
            local_docs = doc_ids[:, -x.size(1):]
            # History before the start of a short prompt consists of zeros.
            local_docs = F.pad(local_docs, (x.size(1) - local_docs.size(1), 0), value=-1)
        out = self(x, local_docs)[:, -length:]
        tail = x[:, x.size(1) - min(width, x.size(1)):]
        history = F.pad(tail, (0, 0, width - tail.size(1), 0))
        return out, history


def expand_engram_state_dict(state_dict, old_buckets: int, new_buckets: int):
    """Preserve every bigram lookup because (h % new) % old == h % old."""
    if old_buckets < 1 or new_buckets <= old_buckets or new_buckets % old_buckets:
        raise ValueError("New Engram bucket count must be a strictly larger multiple of the old count")
    expanded = state_dict.copy()
    tables = [k for k in expanded if k.split(".")[-3:] == ["engram", "table", "weight"]]
    if not tables:
        raise ValueError("Checkpoint has no Engram embedding table")
    for key in tables:
        table = expanded[key]
        if table.ndim != 2 or table.size(0) != old_buckets:
            raise ValueError(f"{key} shape {tuple(table.shape)} disagrees with {old_buckets} buckets")
        expanded[key] = table.repeat(new_buckets // old_buckets, 1)
    return expanded


class EngramLite(nn.Module):
    """Context-gated O(1) hashed bigram conditional memory (DeepSeek Engram / BigramHash)."""

    def __init__(self, d_model: int, buckets: int, mem_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.buckets = buckets
        self.table = nn.Embedding(buckets, mem_dim)
        self.mem_proj = nn.Linear(mem_dim, d_model, bias=False)
        self.gate_norm = RMSNorm(d_model, eps=eps)
        self.gate_proj = nn.Linear(d_model, d_model, bias=True)
        nn.init.normal_(self.table.weight, std=0.02)
        nn.init.zeros_(self.mem_proj.weight)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, -2.0)  # start conservatively gated

    def forward(
        self,
        h: torch.Tensor,
        input_ids: torch.Tensor,
        doc_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        prev_ids = F.pad(input_ids[:, :-1], (1, 0), value=0)
        valid = None
        if doc_ids is not None:
            valid = F.pad((doc_ids[:, 1:] == doc_ids[:, :-1]).to(h.dtype), (1, 0), value=0.0).unsqueeze(-1)
        return self._mix(h, input_ids, prev_ids, valid)

    def _mix(self, h, input_ids, prev_ids, valid):
        # Deterministic causal hash of (prev_token, curr_token)
        hashed = ((prev_ids * 1000003) ^ (input_ids * 9176)) % self.buckets
        mem = self.mem_proj(self.table(hashed).to(h.dtype))
        if valid is not None:
            mem = mem * valid
        gate = torch.sigmoid(self.gate_proj(self.gate_norm(h)))
        return h + gate * mem


class BlockAttnRes(nn.Module):
    """Kimi/Moonshot Block Attention Residuals: softmax depth-wise retrieval over prior block states."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model, eps=eps)
        self.query = nn.Parameter(torch.zeros(d_model))

    def forward(self, blocks: list[torch.Tensor], partial: torch.Tensor | None) -> torch.Tensor:
        sources = blocks if partial is None else [*blocks, partial]
        n_src = len(sources)
        if n_src == 1:
            return sources[0]
        # Zero-Copy BlockAttnRes: computes scalar logits [S, B, T] directly over each source tensor
        # without materializing a massive [S, B, T, D] stacked copy in HBM (40x/micro-batch on 1B v4).
        # Uses BF16 matmul (empirically +15% faster on Blackwell sm_120 than FP32 elementwise sum).
        q_w = self.query * self.norm.weight
        first_dtype = sources[0].dtype
        if q_w.dtype != first_dtype:
            q_w = q_w.to(first_dtype)

        scores: list[torch.Tensor] = []
        eps = self.norm.eps
        for src in sources:
            dot = torch.matmul(src, q_w).float()  # [B, T]
            inv_rms = torch.rsqrt(src.float().square().mean(dim=-1) + eps)  # [B, T]
            scores.append(dot * inv_rms)
        weights = F.softmax(torch.stack(scores, dim=0), dim=0).to(first_dtype)  # [S, B, T]

        out = sources[0] * weights[0].unsqueeze(-1)
        for i in range(1, n_src):
            out = out + sources[i] * weights[i].unsqueeze(-1)
        return out


class GQAAttention(nn.Module):
    def __init__(self, cfg: MeiiieConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.use_qk_norm = cfg.use_qk_norm
        self.use_value_residual = cfg.use_value_residual and (layer_idx > 0)
        self.fused_projections = cfg.fused_projections

        q_dim = cfg.n_heads * self.head_dim
        kv_dim = cfg.n_kv_heads * self.head_dim
        self._q_dim = q_dim
        self._kv_dim = kv_dim
        if self.fused_projections:
            self.qkv_proj = nn.Linear(cfg.d_model, q_dim + 2 * kv_dim, bias=False)
        else:
            self.q_proj = nn.Linear(cfg.d_model, q_dim, bias=False)
            self.k_proj = nn.Linear(cfg.d_model, kv_dim, bias=False)
            self.v_proj = nn.Linear(cfg.d_model, kv_dim, bias=False)
        self.o_proj = nn.Linear(q_dim, cfg.d_model, bias=False)

        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        if self.use_value_residual:
            self.val_res_lambda = nn.Parameter(torch.tensor(-1.5))  # sigmoid(-1.5) ~ 0.18

    def _project(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        if self.fused_projections:
            qkv = self.qkv_proj(x)
            q_raw, k_raw, v_raw = qkv.split((self._q_dim, self._kv_dim, self._kv_dim), dim=-1)
            q = q_raw.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            k = k_raw.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = v_raw.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        else:
            q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if v0 is None:
            v_layer0 = v
        else:
            v_layer0 = v0
            if self.use_value_residual:
                lam = torch.sigmoid(self.val_res_lambda).to(v.dtype)
                v = (1.0 - lam) * v + lam * v0

        return q, k, v, v_layer0

    def _attend(self, q, k, v, attn_mask, is_causal):
        B, _, T, _ = q.shape
        key_len = k.size(2)
        if attn_mask is None and (_SDPA_SUPPORTS_GQA or self.n_rep == 1):
            # Native fused CUDA C++ FlashAttention / MemEff kernel with zero K/V replication
            if self.n_rep > 1:
                out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, enable_gqa=True)
            else:
                out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        else:
            if self.n_rep > 1:
                k_exp = k.unsqueeze(2).expand(B, self.n_kv_heads, self.n_rep, key_len, self.head_dim).reshape(B, self.n_heads, key_len, self.head_dim)
                v_exp = v.unsqueeze(2).expand(B, self.n_kv_heads, self.n_rep, key_len, self.head_dim).reshape(B, self.n_heads, key_len, self.head_dim)
            else:
                k_exp, v_exp = k, v
            if attn_mask is not None:
                out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=attn_mask, is_causal=False)
            else:
                out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=is_causal)

        out = out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        return self.o_proj(out)

    def forward(self, x, cos, sin, attn_mask, v0):
        q, k, v, v_layer0 = self._project(x, cos, sin, v0)
        return self._attend(q, k, v, attn_mask, is_causal=attn_mask is None), v_layer0


class FeedForward(nn.Module):
    def __init__(self, cfg: MeiiieConfig) -> None:
        super().__init__()
        self.mlp_type = cfg.mlp_type
        self.fused_projections = cfg.fused_projections
        if cfg.mlp_type == "swiglu":
            if self.fused_projections:
                self.gate_up_proj = nn.Linear(cfg.d_model, 2 * cfg.ffn_hidden, bias=False)
            else:
                self.gate_proj = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
                self.up_proj = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
            self.down_proj = nn.Linear(cfg.ffn_hidden, cfg.d_model, bias=False)
        else:
            self.up_proj = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
            self.down_proj = nn.Linear(cfg.ffn_hidden, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mlp_type == "swiglu":
            if self.fused_projections:
                gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
                return self.down_proj(F.silu(gate) * up)
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
        return self.down_proj(F.relu(self.up_proj(x)).pow(2))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: MeiiieConfig, layer_idx: int) -> None:
        super().__init__()
        self.use_canon = cfg.use_canon
        self.use_attnres = cfg.use_attnres

        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.mlp_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.attn = GQAAttention(cfg, layer_idx)
        self.mlp = FeedForward(cfg)

        if self.use_canon:
            self.canon_attn = CanonLayer(cfg.d_model, kernel_size=cfg.canon_kernel_size)
            self.canon_mlp = CanonLayer(cfg.d_model, kernel_size=cfg.canon_kernel_size)
        if self.use_attnres:
            self.attn_res = BlockAttnRes(cfg.d_model, eps=cfg.rms_norm_eps) if layer_idx > 0 else None
            self.mlp_res = BlockAttnRes(cfg.d_model, eps=cfg.rms_norm_eps)

    def forward_delta_attn(
        self,
        h_in: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None,
        doc_ids: torch.Tensor | None,
        v0: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.attn_norm(h_in)
        if self.use_canon:
            x = self.canon_attn(x, doc_ids)
        return self.attn(x, cos, sin, attn_mask, v0)

    def forward_delta_mlp(
        self,
        h_in: torch.Tensor,
        doc_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        x = self.mlp_norm(h_in)
        if self.use_canon:
            x = self.canon_mlp(x, doc_ids)
        return self.mlp(x)


class MeiiieV2(nn.Module):
    def __init__(self, cfg: MeiiieConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.checkpoint_blocks = False
        self.checkpoint_every = 1
        self.use_liger_ce = False
        self._liger_ce_module: nn.Module | None = None
        self._use_triton_canon = False
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.role_embed = nn.Embedding(3, cfg.d_model) if cfg.use_role_embed else None
        self.smear = SmearGate(cfg.d_model) if cfg.use_smear_gate else None
        self.engram = (
            EngramLite(cfg.d_model, cfg.engram_buckets, cfg.engram_dim, eps=cfg.rms_norm_eps)
            if cfg.use_engram
            else None
        )
        self.layers = nn.ModuleList([TransformerBlock(cfg, i) for i in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.final_res = BlockAttnRes(cfg.d_model, eps=cfg.rms_norm_eps) if cfg.use_attnres else None

        if cfg.num_loops > 1:
            # GLM-5.4 style gated progressive update across recurrent middle loops
            self.loop_gates = nn.ModuleList(
                [nn.Linear(cfg.d_model, cfg.d_model, bias=True) for _ in range(cfg.num_loops - 1)]
            )
            self.loop_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        else:
            self.loop_gates = None

        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight

        cos, sin = build_rope_cache(cfg.max_seq_len, cfg.head_dim, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_weights()

    @property
    def use_triton_canon(self) -> bool:
        return self._use_triton_canon

    @use_triton_canon.setter
    def use_triton_canon(self, enabled: bool) -> None:
        self._use_triton_canon = bool(enabled)
        for mod in self.modules():
            if isinstance(mod, CanonLayer):
                mod.use_triton_canon = self._use_triton_canon

    def compile_regions(self, mode: str = "default", dynamic: bool = False) -> None:
        """PyTorch TorchTitan regional compilation: compile per-layer attn/mlp subgraphs without 48L unroll."""
        for layer in self.layers:
            layer.forward_delta_attn = torch.compile(layer.forward_delta_attn, mode=mode, dynamic=dynamic)
            layer.forward_delta_mlp = torch.compile(layer.forward_delta_mlp, mode=mode, dynamic=dynamic)

    def _init_weights(self) -> None:
        std = self.cfg.init_std
        res_std = std / math.sqrt(2.0 * self.cfg.n_layers * self.cfg.num_loops)
        nn.init.normal_(self.embed.weight, mean=0.0, std=std)
        if self.role_embed is not None:
            nn.init.zeros_(self.role_embed.weight)
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Linear):
                if mod is self.lm_head and self.cfg.tie_embeddings:
                    continue
                if "engram." in name:
                    continue
                if name.endswith(("o_proj", "down_proj")):
                    nn.init.normal_(mod.weight, mean=0.0, std=res_std)
                else:
                    nn.init.normal_(mod.weight, mean=0.0, std=std)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
        if self.loop_gates is not None:
            for g in self.loop_gates:
                nn.init.zeros_(g.weight)
                nn.init.constant_(g.bias, -1.0)

    def _build_doc_causal_mask(self, doc_ids: torch.Tensor) -> torch.Tensor:
        T = doc_ids.shape[1]
        causal = torch.tril(torch.ones((T, T), dtype=torch.bool, device=doc_ids.device))
        same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]
        return (causal.unsqueeze(0) & same_doc).unsqueeze(1)  # [B, 1, T, T]

    def _run_layer_range(
        self,
        indices: range,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None,
        doc_ids: torch.Tensor | None,
        v0: torch.Tensor | None,
        blocks: list[torch.Tensor],
        partial: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[torch.Tensor], torch.Tensor | None]:
        block_size = self.cfg.attnres_block_size
        for idx in indices:
            layer = self.layers[idx]
            if self.cfg.use_attnres:
                h_in = layer.attn_res(blocks, partial) if layer.attn_res is not None else blocks[0]
                delta_a, v0 = layer.forward_delta_attn(h_in, cos, sin, attn_mask, doc_ids, v0)
                partial = delta_a if partial is None else (partial + delta_a)

                h_mlp_in = layer.mlp_res(blocks, partial)
                delta_m = layer.forward_delta_mlp(h_mlp_in, doc_ids)
                partial = partial + delta_m

                if (idx + 1) % block_size == 0:
                    blocks = [*blocks, partial]
                    partial = None
                h = h_mlp_in + delta_m
            else:
                delta_a, v0 = layer.forward_delta_attn(h, cos, sin, attn_mask, doc_ids, v0)
                h = h + delta_a
                delta_m = layer.forward_delta_mlp(h, doc_ids)
                h = h + delta_m
        return h, v0, blocks, partial

    def _run_blocks(self, indices, h, cos, sin, attn_mask, doc_ids, v0, blocks, partial):
        if not (self.checkpoint_blocks and self.training and torch.is_grad_enabled()):
            return self._run_layer_range(indices, h, cos, sin, attn_mask, doc_ids, v0, blocks, partial)
        width = self.cfg.attnres_block_size
        every = max(1, int(getattr(self, "checkpoint_every", 1)))
        for blk_idx, start in enumerate(range(0, len(indices), width)):
            chunk = indices[start:start + width]
            if blk_idx % every == 0:
                h, v0, blocks, partial = checkpoint(
                    self._run_layer_range, chunk, h, cos, sin, attn_mask,
                    doc_ids, v0, blocks, partial, use_reentrant=False, preserve_rng_state=False,
                )
            else:
                h, v0, blocks, partial = self._run_layer_range(
                    chunk, h, cos, sin, attn_mask, doc_ids, v0, blocks, partial
                )
        return h, v0, blocks, partial

    @torch.compiler.disable
    def _run_liger_ce_eager(
        self,
        h: torch.Tensor,
        targets: torch.Tensor,
        cap: float | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run Liger Triton FusedLinearCrossEntropy outside Inductor to avoid PyTorch nightly tuned_addmm lowering bugs."""
        if self._liger_ce_module is None:
            from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss

            self._liger_ce_module = LigerFusedLinearCrossEntropyLoss(
                ignore_index=-100,
                lse_square_scale=float(self.cfg.z_loss_weight),
                softcap=float(cap) if (cap and cap > 0) else None,
                return_z_loss=bool(self.cfg.z_loss_weight > 0),
            )
        flat_h = h.reshape(-1, h.size(-1)).contiguous()
        flat_y = targets.reshape(-1).contiguous()
        liger_out = self._liger_ce_module(self.lm_head.weight, flat_h, flat_y)
        if hasattr(liger_out, "loss"):
            total_l = liger_out.loss.float()
            z_raw = getattr(liger_out, "z_loss", None)
            if z_raw is not None:
                z_loss = z_raw.float()
                return total_l - z_loss, z_loss
            return total_l, torch.zeros_like(total_l)
        if isinstance(liger_out, tuple):
            total_l, z_loss = liger_out[0].float(), liger_out[1].float()
            return total_l - z_loss, z_loss
        total_l = liger_out.float()
        return total_l, torch.zeros_like(total_l)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        role_ids: torch.Tensor | None = None,
        respect_doc_boundaries: bool = True,
        ignore_index_present: bool | None = None,
        return_logits: bool | None = None,
        last_token_only: bool = False,
        return_token_logp: bool = False,
        chunk_tokens: int = 4096,
    ) -> dict[str, torch.Tensor]:
        _B, T = input_ids.shape
        if T > self.cfg.max_seq_len:
            raise ValueError(f"Sequence length {T} exceeds max_seq_len {self.cfg.max_seq_len}")

        if doc_ids is None and respect_doc_boundaries:
            doc_ids = compute_doc_ids(input_ids, self.cfg.eos_token_id)

        attn_mask = self._build_doc_causal_mask(doc_ids) if doc_ids is not None else None
        cos = self.rope_cos[:T]
        sin = self.rope_sin[:T]

        h = self.embed(input_ids)
        if self.role_embed is not None and role_ids is not None:
            h = h + self.role_embed(role_ids).to(h.dtype)
        if self.smear is not None:
            h = self.smear(h, doc_ids)
        if self.engram is not None:
            h = self.engram(h, input_ids, doc_ids)

        blocks: list[torch.Tensor] = [h]
        partial: torch.Tensor | None = None
        v0: torch.Tensor | None = None

        if self.cfg.num_loops == 1 or self.cfg.n_layers < 4:
            h, v0, blocks, partial = self._run_blocks(
                range(self.cfg.n_layers), h, cos, sin, attn_mask, doc_ids, v0, blocks, partial
            )
        else:
            # First layer = prelude, last layer = coda, middle layers loop R times
            h, v0, blocks, partial = self._run_blocks(
                range(0, 1), h, cos, sin, attn_mask, doc_ids, v0, blocks, partial
            )
            mid_range = range(1, self.cfg.n_layers - 1)
            for r in range(self.cfg.num_loops):
                h_prev = h
                h_next, v0, blocks, partial = self._run_blocks(
                    mid_range, h, cos, sin, attn_mask, doc_ids, v0, blocks, partial
                )
                if r > 0 and self.loop_gates is not None:
                    g = torch.sigmoid(self.loop_gates[r - 1](self.loop_norm(h_prev)))
                    h = h_prev + g * (h_next - h_prev)
                    if self.cfg.use_attnres:
                        blocks = [*blocks, h]
                        partial = None
                else:
                    h = h_next
            h, v0, blocks, partial = self._run_blocks(
                range(self.cfg.n_layers - 1, self.cfg.n_layers),
                h, cos, sin, attn_mask, doc_ids, v0, blocks, partial,
            )

        if self.cfg.use_attnres and self.final_res is not None:
            h = self.final_res(blocks, partial)

        h = self.final_norm(h)
        if last_token_only and targets is None:
            h = h[:, -1:, :]
        cap = self.cfg.logit_softcap
        if return_token_logp:
            if targets is None:
                raise ValueError("return_token_logp requires targets")
            nll, _ = _chunked_statistics(h, self.lm_head.weight, targets, cap, chunk_tokens)
            return {"token_logp": -nll}
        out = {}
        if return_logits is None:
            return_logits = targets is None or not self.training
        if return_logits:
            logits = _softcap(self.lm_head(h), cap)
            out["logits"] = logits
        if targets is not None:
            if return_logits:
                nll, lse = _token_statistics(logits, targets)
                ce_loss, z_loss = _reduce_statistics(nll, lse, targets, self.cfg.z_loss_weight, ignore_index_present)
            elif self.use_liger_ce and h.is_cuda:
                ce_loss, z_loss = self._run_liger_ce_eager(h, targets, cap)
            else:
                ce_loss, z_loss = chunked_cross_entropy_and_z_loss(
                    h, self.lm_head.weight, targets, cap, self.cfg.z_loss_weight, chunk_tokens, ignore_index_present
                )
            out["ce_loss"] = ce_loss
            out["loss"] = ce_loss
            if self.cfg.z_loss_weight > 0:
                out["z_loss"] = z_loss
                out["loss"] = ce_loss + z_loss
        return out

    @torch.no_grad()
    def forward_step(
        self,
        input_ids: torch.Tensor,
        past_kv: KVCache | None = None,
        *,
        role_ids: torch.Tensor | None = None,
        respect_doc_boundaries: bool = True,
        last_token_only: bool = False,
        return_last_hidden: bool = False,
        max_cache_len: int | None = None,
    ) -> tuple[torch.Tensor, KVCache] | tuple[torch.Tensor, KVCache, torch.Tensor]:
        """Prefill or append new IDs and return their logits and the extended cache.

        Keep each cache with its original batch, weights and document-boundary mode.
        Positions start at zero and remain absolute throughout the cache's lifetime.
        When `max_cache_len` is provided on prefill, KV tensors are preallocated once
        and updated in-place during decode (zero O(T^2) torch.cat reallocations).
        """
        length = input_ids.size(1)
        static_mode = (past_kv is not None and past_kv.seq_len is not None) or (
            past_kv is None and max_cache_len is not None
        )
        if past_kv is None:
            start = 0
        elif past_kv.seq_len is not None:
            start = past_kv.seq_len
        else:
            start = past_kv.layers[0].key.size(2)
        end = start + length
        if self.cfg.num_loops != 1 or length == 0 or end > self.cfg.max_seq_len:
            raise ValueError("forward_step requires one loop and a nonempty chunk within max_seq_len")
        if past_kv is not None and respect_doc_boundaries != (past_kv.doc_ids is not None):
            raise ValueError("Cannot change document-boundary mode within a cache")
        target_cap = min(self.cfg.max_seq_len, max(end, int(max_cache_len))) if (past_kv is None and max_cache_len is not None) else None

        prev_ids = input_ids.new_zeros((input_ids.size(0), 2)) if past_kv is None else past_kv.prev_ids
        ids = torch.cat((prev_ids, input_ids), dim=1)
        docs = None
        attn_mask = None
        if respect_doc_boundaries:
            docs = compute_doc_ids(input_ids, self.cfg.eos_token_id)
            if past_kv is not None:
                base = past_kv.doc_ids[:, -1:] + (prev_ids[:, -1:] == self.cfg.eos_token_id)
                docs = torch.cat((past_kv.doc_ids, base + docs), dim=1)
            attn_mask = docs[:, None, start:, None] == docs[:, None, None, :]
        if length > 1 and (start or docs is not None):
            pos = torch.arange(end, device=input_ids.device)
            causal = pos[start:, None] >= pos[None, :]
            attn_mask = causal if attn_mask is None else attn_mask & causal

        cos, sin = self.rope_cos[start:end], self.rope_sin[start:end]
        h = self.embed(input_ids)
        if self.role_embed is not None and role_ids is not None:
            h = h + self.role_embed(role_ids).to(h.dtype)
        prev_embed = None
        if self.smear is not None:
            prev_embed = h[:, -1:].clone()
            if past_kv is not None:
                h = torch.cat((past_kv.prev_embed, h), dim=1)
            h = self.smear(h, docs[:, -h.size(1):] if docs is not None else None)[:, -length:]
        if self.engram is not None:
            valid = None
            if docs is not None:
                prev_docs = docs[:, start-1:-1] if start else F.pad(docs[:, :-1], (1, 0), value=-1)
                valid = (docs[:, start:] == prev_docs).to(h.dtype).unsqueeze(-1)
            h = self.engram._mix(h, input_ids, ids[:, 1:-1], valid)

        layers = []
        blocks, partial, v0 = [h], None, None
        for idx, layer in enumerate(self.layers):
            past = past_kv.layers[idx] if past_kv is not None else None
            h_in = h
            if layer.use_attnres:
                h_in = layer.attn_res(blocks, partial) if layer.attn_res is not None else blocks[0]
            x = layer.attn_norm(h_in)
            canon_attn = canon_mlp = None
            if layer.use_canon:
                x, canon_attn = layer.canon_attn.forward_step(x, past.canon_attn if past else None, docs)
            q, k, v, v0 = layer.attn._project(x, cos, sin, v0)
            if static_mode:
                if past is None:
                    k_buf = k.new_empty((k.size(0), k.size(1), target_cap, k.size(3)))
                    v_buf = v.new_empty((v.size(0), v.size(1), target_cap, v.size(3)))
                    k_buf[:, :, :end, :] = k
                    v_buf[:, :, :end, :] = v
                elif end <= past.key.size(2):
                    k_buf, v_buf = past.key, past.value
                    k_buf[:, :, start:end, :] = k
                    v_buf[:, :, start:end, :] = v
                else:
                    new_cap = min(self.cfg.max_seq_len, max(end, past.key.size(2) * 2))
                    k_buf = k.new_empty((k.size(0), k.size(1), new_cap, k.size(3)))
                    v_buf = v.new_empty((v.size(0), v.size(1), new_cap, v.size(3)))
                    k_buf[:, :, :start, :] = past.key[:, :, :start, :]
                    v_buf[:, :, :start, :] = past.value[:, :, :start, :]
                    k_buf[:, :, start:end, :] = k
                    v_buf[:, :, start:end, :] = v
                k_attn = k_buf[:, :, :end, :]
                v_attn = v_buf[:, :, :end, :]
            else:
                if past is not None:
                    k = torch.cat((past.key, k), dim=2)
                    v = torch.cat((past.value, v), dim=2)
                k_buf, v_buf = k, v
                k_attn, v_attn = k, v
            # A single appended query can see all cached keys. SDPA's built-in
            # causal triangle starts at zero and is only suitable for prefill.
            delta = layer.attn._attend(q, k_attn, v_attn, attn_mask, is_causal=start == 0 and attn_mask is None)
            if layer.use_attnres:
                partial = delta if partial is None else partial + delta
                h = layer.mlp_res(blocks, partial)
            else:
                h = h + delta
            x = layer.mlp_norm(h)
            if layer.use_canon:
                x, canon_mlp = layer.canon_mlp.forward_step(x, past.canon_mlp if past else None, docs)
            delta = layer.mlp(x)
            if layer.use_attnres:
                partial = partial + delta
                if (idx + 1) % self.cfg.attnres_block_size == 0:
                    blocks.append(partial)
                    partial = None
            else:
                h = h + delta
            layers.append(LayerCache(k_buf, v_buf, canon_attn, canon_mlp))

        if self.final_res is not None:
            h = self.final_res(blocks, partial)
        h = self.final_norm(h)
        logits = self.lm_head(h[:, -1:] if last_token_only else h).float()
        cap = self.cfg.logit_softcap
        if cap and cap > 0:
            logits = cap * torch.tanh(logits / cap)
        cache = KVCache(layers, prev_embed, ids[:, -2:].clone(), docs, seq_len=end if static_mode else None)
        if return_last_hidden:
            return logits, cache, h[:, -1]
        return logits, cache

    def generate_kv_batch(self, prompt, group_size, **options):
        """Generate independent continuations of one prompt using a shared prefill."""
        if prompt.size(0) != 1 or group_size < 1:
            raise ValueError("generate_kv_batch requires one prompt and a positive group_size")
        return self.generate(prompt, num_return_sequences=group_size, **options)

    def count_parameters(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        engram = sum(p.numel() for p in self.engram.parameters()) if self.engram is not None else 0
        non_emb = total - emb - engram
        return {
            "total": total,
            "non_embedding": non_emb,
            "embedding": emb,
            "engram": engram,
        }

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 96,
        temperature: float = 0.0,
        top_p: float = 0.9,
        repetition_penalty: float = 1.0,
        eos_token_id: int | None = None,
        stop_token_ids: tuple[int, ...] | list[int] | None = None,
        use_cache: bool = True,
        num_return_sequences: int = 1,
        row_seeds: list[int] | None = None,
        stop_check_interval: int = 1,
        *,
        _prefill: tuple[torch.Tensor, KVCache] | None = None,
    ) -> torch.Tensor:
        self.eval()
        eos = self.cfg.eos_token_id if eos_token_id is None else eos_token_id
        stop_set: list[int] = []
        if eos is not None:
            stop_set.append(int(eos))
        if stop_token_ids:
            for sid in stop_token_ids:
                if sid is not None and int(sid) not in stop_set:
                    stop_set.append(int(sid))
        pad_eos = stop_set[0] if stop_set else None
        if num_return_sequences != 1 and (input_ids.size(0) != 1 or num_return_sequences < 1):
            raise ValueError("multiple return sequences require one prompt")
        if stop_check_interval < 1:
            raise ValueError("stop_check_interval must be positive")
        seq = input_ids.expand(num_return_sequences, -1) if num_return_sequences > 1 else input_ids
        draws = None
        if row_seeds is not None:
            if len(row_seeds) != seq.size(0):
                raise ValueError("provide one seed per rollout")
            # Independent streams make sampled continuations reproducible across batch layouts.
            draws = torch.stack([torch.rand(max_new_tokens, generator=torch.Generator().manual_seed(seed))
                                 for seed in row_seeds]).to(seq.device)
        prompt_len = input_ids.size(1)
        cache_cap = min(self.cfg.max_seq_len, prompt_len + max_new_tokens)
        finished = torch.zeros((seq.size(0), 1), dtype=torch.bool, device=seq.device)
        past_kv = None
        for step in range(max_new_tokens):
            if use_cache and self.cfg.num_loops == 1 and seq.size(1) < self.cfg.max_seq_len:
                chunk = input_ids if past_kv is None else seq[:, -1:]
                if step == 0 and _prefill is not None:
                    logits, past_kv = _prefill
                else:
                    step_cap = cache_cap if (past_kv is None and num_return_sequences == 1) else None
                    logits, past_kv = self.forward_step(
                        chunk, past_kv, respect_doc_boundaries=False, last_token_only=True, max_cache_len=step_cap
                    )
                if step == 0 and num_return_sequences > 1:
                    def expand_rows(t):
                        return None if t is None else t.expand(num_return_sequences, *t.shape[1:])
                    cur_len = past_kv.seq_len if past_kv.seq_len is not None else past_kv.layers[0].key.size(2)
                    use_static_batch = _prefill is None and max_new_tokens > 1 and cur_len < cache_cap
                    new_layers = []
                    for layer in past_kv.layers:
                        if use_static_batch:
                            k_src = layer.key[:, :, :cur_len, :]
                            v_src = layer.value[:, :, :cur_len, :]
                            k_buf = k_src.new_empty((num_return_sequences, k_src.size(1), cache_cap, k_src.size(3)))
                            v_buf = v_src.new_empty((num_return_sequences, v_src.size(1), cache_cap, v_src.size(3)))
                            k_buf[:, :, :cur_len, :] = k_src
                            v_buf[:, :, :cur_len, :] = v_src
                            new_layers.append(
                                LayerCache(k_buf, v_buf, expand_rows(layer.canon_attn), expand_rows(layer.canon_mlp))
                            )
                        else:
                            new_layers.append(
                                LayerCache(
                                    expand_rows(layer.key),
                                    expand_rows(layer.value),
                                    expand_rows(layer.canon_attn),
                                    expand_rows(layer.canon_mlp),
                                )
                            )
                    past_kv = KVCache(
                        new_layers,
                        expand_rows(past_kv.prev_embed),
                        expand_rows(past_kv.prev_ids),
                        expand_rows(past_kv.doc_ids),
                        seq_len=cur_len if use_static_batch else past_kv.seq_len,
                    )
                    logits = expand_rows(logits)
            else:
                past_kv = None
                ctx = seq[:, -self.cfg.max_seq_len :]
                logits = self(ctx, respect_doc_boundaries=False, last_token_only=True)["logits"]
            logits = logits[:, -1, :].float()
            if repetition_penalty != 1.0 and seq.size(1) > prompt_len:
                for b in range(seq.size(0)):
                    seen = torch.unique(seq[b, prompt_len:])
                    scores = logits[b, seen]
                    logits[b, seen] = torch.where(scores > 0, scores / repetition_penalty, scores * repetition_penalty)
            if temperature <= 0.0:
                next_tok = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                if 0.0 < top_p < 1.0:
                    sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                    cum = torch.cumsum(sorted_probs, dim=-1)
                    remove = cum - sorted_probs > top_p
                    sorted_probs = sorted_probs.masked_fill(remove, 0.0)
                    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
                    probs = sorted_probs
                if draws is None:
                    next_tok = torch.multinomial(probs, num_samples=1)
                else:
                    cdf = probs.cumsum(-1)
                    next_tok = torch.searchsorted(cdf, (draws[:, step:step+1] * cdf[:, -1:]).contiguous(),
                                                  right=True).clamp_max(probs.size(-1) - 1)
                if 0.0 < top_p < 1.0:
                    next_tok = torch.gather(sorted_idx, -1, next_tok)
            if stop_set:
                next_tok = torch.where(finished, torch.full_like(next_tok, pad_eos), next_tok)
                hit_stop = torch.zeros_like(finished)
                for sid in stop_set:
                    hit_stop = hit_stop | (next_tok == sid)
                finished = finished | hit_stop
            seq = torch.cat([seq, next_tok], dim=1)
            # Rows remain EOS-padded between polls. GRPO trims to the first stop on the host.
            if stop_set and step + 1 < max_new_tokens and (step + 1) % stop_check_interval == 0 and finished.all():
                break
        return seq
