"""ElastoCanon, StackElastoCanon & MicroAnchorDiffAttn with Fused Triton Register Scan.

Strict O(M*d)-state, O(T)-time generalization of static Canon-4 (Allen-Zhu, NeurIPS 2025),
ShortConv-4 (Yang et al., ICLR 2025), and Dynamic Short Convolutions (2026):

  1. ElastoCanon (M=1):
       alpha_t = sigmoid(W_a2 * SiLU(W_a1 * x_t) + b_a)
       c_t     = (1 - alpha_t) * c_{t-1} + alpha_t * x_t   (with exact in-register doc_ids reset!)
       y_t     = x_t + beta_t * RMSNorm(c_{t-1}) [+ local Conv4]

  2. StackElastoCanon (M>=2, Differentiable Push-Down Cascade Latch):
       Slot 1: c_t^(1) = (1 - a_t^(1)) * c_{t-1}^(1) + a_t^(1) * x_t
       Slot m: c_t^(m) = (1 - a_t^(m)) * c_{t-1}^(m) + a_t^(m) * c_{t-1}^(m-1)   (m = 2..M)
       y_t     = x_t + sum_{m=1}^M beta_t^(m) * RMSNorm(c_{t-1}^(m)) [+ local Conv4]
     Enables O(M*d) nested/interleaved clause binding (KEY_A ... KEY_B ... VAL_B ... VAL_A)
     where 1-slot latches overwrite KEY_A upon seeing KEY_B!

  3. MicroAnchorDiffAttn:
       1-2 lightweight parallel Differential Attention heads at Layer 0 (zero stolen deep
       global attention layers, zero fluency tax) that trigger the Three-Pillar Symbiotic
       Induction Phase Transition.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False


def _compute_same_doc_mask(doc_ids: torch.Tensor) -> torch.Tensor:
    """Return float32 mask [B, T] with 1.0 when doc_ids[:, t] == doc_ids[:, t-1] and 0.0 at t=0 or boundaries."""
    same = torch.zeros(doc_ids.shape, dtype=torch.float32, device=doc_ids.device)
    if doc_ids.size(1) > 1:
        same[:, 1:] = (doc_ids[:, 1:] == doc_ids[:, :-1]).float()
    return same


def _apply_local_conv4(x: torch.Tensor, conv: nn.Conv1d, doc_ids: torch.Tensor | None) -> torch.Tensor:
    """Apply causal 4-tap depthwise conv with exact zero cross-document leakage when doc_ids is given."""
    T = x.size(1)
    if doc_ids is None:
        return conv(x.transpose(1, 2))[..., :T].transpose(1, 2)
    w = conv.weight.squeeze(1)  # [D, 4], tap j=3 is lag 0, j=0 is lag 3
    x_pad = F.pad(x, (0, 0, 3, 0))
    acc = x * w[:, 3]
    for k in (1, 2, 3):
        shifted = x_pad[:, 3 - k : 3 - k + T, :]
        same = torch.zeros_like(doc_ids, dtype=torch.bool)
        if T > k:
            same[:, k:] = doc_ids[:, k:] == doc_ids[:, :-k]
        acc = acc + shifted * same.unsqueeze(-1).to(x.dtype) * w[:, 3 - k]
    return acc


def selective_ema_scan_pytorch(
    x: torch.Tensor,
    alpha: torch.Tensor,
    doc_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact O(log T) Hillis-Steele parallel scan returning strictly causal c_{t-1}."""
    _B, T, _D = x.shape
    a = (1.0 - alpha).float()
    b = (alpha * x).float()
    if doc_ids is not None:
        sd = _compute_same_doc_mask(doc_ids).unsqueeze(-1)
        a = a * sd

    step = 1
    while step < T:
        a_cur = a[:, step:]
        a = torch.cat([a[:, :step], a_cur * a[:, :-step]], dim=1)
        b = torch.cat([b[:, :step], a_cur * b[:, :-step] + b[:, step:]], dim=1)
        step <<= 1

    c_prev = torch.zeros_like(b)
    c_prev[:, 1:] = b[:, :-1]
    if doc_ids is not None:
        sd = _compute_same_doc_mask(doc_ids).unsqueeze(-1)
        c_prev = c_prev * sd
    return c_prev.to(x.dtype)


if _HAS_TRITON:
    @triton.jit
    def _elasto_scan_fwd_kernel(
        X_ptr, A_ptr, Y_ptr, SD_ptr,
        stride_b, stride_t, stride_d,
        stride_sd_b, stride_sd_t,
        T, D,
        HAS_DOC: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        base = pid_b * stride_b + offs_d * stride_d
        base_sd = pid_b * stride_sd_b
        c = tl.zeros([BLOCK_D], dtype=tl.float32)

        for t in range(0, T):
            if HAS_DOC:
                sd_t = tl.load(SD_ptr + base_sd + t * stride_sd_t).to(tl.float32)
                c = c * sd_t
            off = base + t * stride_t
            tl.store(Y_ptr + off, c, mask=mask_d)
            x_t = tl.load(X_ptr + off, mask=mask_d, other=0.0).to(tl.float32)
            a_t = tl.load(A_ptr + off, mask=mask_d, other=0.0).to(tl.float32)
            c = (1.0 - a_t) * c + a_t * x_t

    @triton.jit
    def _elasto_scan_bwd_kernel(
        X_ptr, A_ptr, Y_ptr, DY_ptr, DX_ptr, DA_ptr, SD_ptr,
        stride_b, stride_t, stride_d,
        stride_sd_b, stride_sd_t,
        T, D,
        HAS_DOC: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        base = pid_b * stride_b + offs_d * stride_d
        base_sd = pid_b * stride_sd_b
        adj = tl.zeros([BLOCK_D], dtype=tl.float32)

        for rev in range(0, T):
            t = T - 1 - rev
            off = base + t * stride_t
            x_t = tl.load(X_ptr + off, mask=mask_d, other=0.0).to(tl.float32)
            a_t = tl.load(A_ptr + off, mask=mask_d, other=0.0).to(tl.float32)
            c_in_t = tl.load(Y_ptr + off, mask=mask_d, other=0.0).to(tl.float32)
            dy_t = tl.load(DY_ptr + off, mask=mask_d, other=0.0).to(tl.float32)

            dx_t = adj * a_t
            da_t = adj * (x_t - c_in_t)
            tl.store(DX_ptr + off, dx_t, mask=mask_d)
            tl.store(DA_ptr + off, da_t, mask=mask_d)

            d_cin = adj * (1.0 - a_t) + dy_t
            if HAS_DOC:
                sd_t = tl.load(SD_ptr + base_sd + t * stride_sd_t).to(tl.float32)
                adj = d_cin * sd_t
            else:
                adj = d_cin


class _TritonElastoScanFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: torch.Tensor, same_doc: torch.Tensor | None) -> torch.Tensor:
        x_c = x.contiguous()
        a_c = alpha.contiguous()
        B, T, D = x_c.shape
        y = torch.empty_like(x_c)
        BLOCK_D = 128 if D >= 128 else 64
        grid = (B, triton.cdiv(D, BLOCK_D))
        has_doc = same_doc is not None
        sd_c = same_doc.contiguous() if has_doc else x_c  # dummy ptr never loaded when HAS_DOC=False
        s_sd_b = sd_c.stride(0) if has_doc else 0
        s_sd_t = sd_c.stride(1) if has_doc else 0
        _elasto_scan_fwd_kernel[grid](
            x_c, a_c, y, sd_c,
            x_c.stride(0), x_c.stride(1), x_c.stride(2),
            s_sd_b, s_sd_t,
            T, D, HAS_DOC=has_doc, BLOCK_D=BLOCK_D,
        )
        ctx.has_doc = has_doc
        ctx.save_for_backward(x_c, a_c, y, sd_c if has_doc else torch.empty(0, device=x_c.device))
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, a_c, y, sd_c = ctx.saved_tensors
        dy_c = dy.contiguous()
        B, T, D = x_c.shape
        dx = torch.empty_like(x_c)
        da = torch.empty_like(a_c)
        BLOCK_D = 128 if D >= 128 else 64
        grid = (B, triton.cdiv(D, BLOCK_D))
        has_doc = ctx.has_doc
        sd_ptr = sd_c if has_doc else x_c
        s_sd_b = sd_c.stride(0) if has_doc else 0
        s_sd_t = sd_c.stride(1) if has_doc else 0
        _elasto_scan_bwd_kernel[grid](
            x_c, a_c, y, dy_c, dx, da, sd_ptr,
            x_c.stride(0), x_c.stride(1), x_c.stride(2),
            s_sd_b, s_sd_t,
            T, D, HAS_DOC=has_doc, BLOCK_D=BLOCK_D,
        )
        return dx, da, None


def selective_ema_scan(
    x: torch.Tensor,
    alpha: torch.Tensor,
    doc_ids: torch.Tensor | None = None,
    use_triton: bool = True,
) -> torch.Tensor:
    """Dispatch to fused Triton register scan on CUDA (WITH native in-register doc_ids reset!)."""
    if use_triton and _HAS_TRITON and x.is_cuda:
        sd = _compute_same_doc_mask(doc_ids) if doc_ids is not None else None
        return _TritonElastoScanFn.apply(x, alpha, sd)
    return selective_ema_scan_pytorch(x, alpha, doc_ids=doc_ids)


class ElastoCanon(nn.Module):
    """Single-Slot Elastic Content-Gated Horizontal Latch (drop-in upgrade over Canon-4 / ShortConv-4)."""

    def __init__(
        self,
        d_model: int,
        rank: int = 32,
        include_local: bool = True,
        dynamic_local: bool = False,
        tau_min: float = 1.05,
        tau_max: float = 32.0,
        eps: float = 1e-6,
        use_triton: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.rank = rank
        self.eps = eps
        self.use_triton = use_triton
        self.dynamic_local = dynamic_local

        self.a_down = nn.Linear(d_model, rank, bias=False)
        self.a_up = nn.Linear(rank, d_model, bias=True)
        taus = torch.exp(torch.linspace(math.log(tau_min), math.log(tau_max), d_model))
        p_init = (1.0 / taus).clamp(0.02, 0.95)
        b_init = torch.log(p_init / (1.0 - p_init))
        with torch.no_grad():
            nn.init.normal_(self.a_down.weight, std=0.02)
            nn.init.normal_(self.a_up.weight, std=0.02)
            self.a_up.bias.copy_(b_init)

        self.r_down = nn.Linear(d_model, rank, bias=False)
        self.r_up = nn.Linear(rank, d_model, bias=True)
        with torch.no_grad():
            nn.init.normal_(self.r_down.weight, std=0.02)
            nn.init.normal_(self.r_up.weight, std=0.02)
            nn.init.constant_(self.r_up.bias, -1.1)

        self.c_norm_weight = nn.Parameter(torch.ones(d_model))
        self.local_conv = (
            nn.Conv1d(d_model, d_model, 4, groups=d_model, padding=3, bias=False)
            if (include_local and not dynamic_local)
            else None
        )
        if self.local_conv is not None:
            nn.init.zeros_(self.local_conv.weight)

        self.loc_up = nn.Linear(rank, 4 * d_model, bias=True) if dynamic_local else None
        if self.loc_up is not None:
            nn.init.zeros_(self.loc_up.weight)
            nn.init.zeros_(self.loc_up.bias)

    def forward(
        self,
        x: torch.Tensor,
        doc_ids: torch.Tensor | None = None,
        state: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        u_a = F.silu(self.a_down(x))
        u_r = F.silu(self.r_down(x))
        alpha = torch.sigmoid(self.a_up(u_a))
        read_gate = torch.sigmoid(self.r_up(u_r))

        if state is not None:
            c_prev = state
            next_state = (1.0 - alpha) * state + alpha * x
            c_normed = F.rms_norm(c_prev, (self.d_model,), self.c_norm_weight, self.eps)
            return x + read_gate * c_normed, next_state

        c_prev = selective_ema_scan(x, alpha, doc_ids=doc_ids, use_triton=self.use_triton)
        c_normed = F.rms_norm(c_prev, (self.d_model,), self.c_norm_weight, self.eps)
        out = x + read_gate * c_normed
        if self.loc_up is not None:
            B, T, D = x.shape
            w_loc = torch.tanh(self.loc_up(u_r)).view(B, T, 4, D)
            x_pad = F.pad(x, (0, 0, 3, 0))
            if doc_ids is not None:
                for k in range(4):
                    shifted = x_pad[:, 3 - k : 3 - k + T, :]
                    if k > 0:
                        same = torch.zeros_like(doc_ids, dtype=torch.bool)
                        same[:, k:] = doc_ids[:, k:] == doc_ids[:, :-k]
                        shifted = shifted * same.unsqueeze(-1).to(x.dtype)
                    out = out + w_loc[:, :, k, :] * shifted
            else:
                for k in range(4):
                    out = out + w_loc[:, :, k, :] * x_pad[:, 3 - k : 3 - k + T, :]
        elif self.local_conv is not None:
            out = out + _apply_local_conv4(x, self.local_conv, doc_ids)
        return out


class StackElastoCanon(nn.Module):
    """LEVEL-2 INVENTION: Differentiable Push-Down Cascade Latch (O(M*d) state, O(T) Triton).

    Solves nested/interleaved long-range dependencies (`KEY_A ... KEY_B ... VAL_B ... VAL_A`)
    where 1-slot ElastoCanon overwrites KEY_A when KEY_B arrives:
      - Slot 0 latches x_t with gate alpha_t^(0).
      - Slot m (m = 1..M-1) pushes down c_{t-1}^(m-1) with gate alpha_t^(m) whenever Slot m-1
        updates, preserving outer open entities without losing inner entities!
      - Every slot runs through our exact O(T) fused Triton register scan with native doc_ids reset.
    """

    def __init__(
        self,
        d_model: int,
        n_slots: int = 2,
        rank: int = 32,
        include_local: bool = True,
        tau_min: float = 1.05,
        tau_max: float = 32.0,
        eps: float = 1e-6,
        use_triton: bool = True,
        cascade: bool = True,
    ) -> None:
        super().__init__()
        assert n_slots >= 1
        self.d_model = d_model
        self.n_slots = n_slots
        self.rank = rank
        self.eps = eps
        self.use_triton = use_triton
        self.cascade = cascade

        # Shared low-rank bottleneck for all M push-down gates & M readout gates (ultra-compact!)
        self.a_down = nn.Linear(d_model, rank, bias=False)
        self.a_up = nn.Linear(rank, n_slots * d_model, bias=True)
        self.r_down = nn.Linear(d_model, rank, bias=False)
        self.r_up = nn.Linear(rank, n_slots * d_model, bias=True)

        taus = torch.exp(torch.linspace(math.log(tau_min), math.log(tau_max), d_model))
        p_init = (1.0 / taus).clamp(0.02, 0.95)
        b_init = torch.log(p_init / (1.0 - p_init))
        with torch.no_grad():
            nn.init.normal_(self.a_down.weight, std=0.02)
            nn.init.normal_(self.a_up.weight, std=0.02)
            self.a_up.bias.copy_(b_init.repeat(n_slots))
            nn.init.normal_(self.r_down.weight, std=0.02)
            nn.init.normal_(self.r_up.weight, std=0.02)
            # Scale initial readout slightly down by slot depth so sum remains ~0.25-0.35
            r_bias = torch.full((n_slots * d_model,), -1.4)
            r_bias[:d_model] = -1.1
            self.r_up.bias.copy_(r_bias)

        self.slot_norms = nn.ParameterList([nn.Parameter(torch.ones(d_model)) for _ in range(n_slots)])
        self.local_conv = (
            nn.Conv1d(d_model, d_model, 4, groups=d_model, padding=3, bias=False)
            if include_local
            else None
        )
        if self.local_conv is not None:
            nn.init.zeros_(self.local_conv.weight)
        self.capture_telemetry = False
        self.last_alphas = None
        self.last_reads = None

    def forward(
        self,
        x: torch.Tensor,
        doc_ids: torch.Tensor | None = None,
        states: list[torch.Tensor] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        B, T, D = x.shape
        alphas = torch.sigmoid(self.a_up(F.silu(self.a_down(x)))).view(B, T, self.n_slots, D)
        reads = torch.sigmoid(self.r_up(F.silu(self.r_down(x)))).view(B, T, self.n_slots, D)

        if self.capture_telemetry:
            self.last_alphas = alphas.detach().float().mean(dim=-1)  # [B, T, M]
            self.last_reads = reads.detach().float().mean(dim=-1)    # [B, T, M]

        if states is not None:
            # Exact O(M) single-step streaming decode
            next_states: list[torch.Tensor] = []
            out = x
            src = x
            for m in range(self.n_slots):
                a_m = alphas[:, :, m, :]
                r_m = reads[:, :, m, :]
                c_prev = states[m]
                c_new = (1.0 - a_m) * c_prev + a_m * src
                next_states.append(c_new)
                out = out + r_m * F.rms_norm(c_prev, (D,), self.slot_norms[m], self.eps)
                src = c_prev if self.cascade else x  # cascade=True: push-down; cascade=False: ParallelElasto control!
            return out, next_states

        out = x
        src = x
        for m in range(self.n_slots):
            a_m = alphas[:, :, m, :]
            r_m = reads[:, :, m, :]
            c_prev = selective_ema_scan(src, a_m, doc_ids=doc_ids, use_triton=self.use_triton)
            out = out + r_m * F.rms_norm(c_prev, (D,), self.slot_norms[m], self.eps)
            src = c_prev if self.cascade else x  # cascade=True: push-down; cascade=False: ParallelElasto control!

        if self.local_conv is not None:
            out = out + _apply_local_conv4(x, self.local_conv, doc_ids)
        return out


class MicroAnchorDiffAttn(nn.Module):
    """Lightweight Layer-0 Differential Attention Micro-Anchor (1-2 heads, O(1/4) KV cost)."""

    def __init__(
        self,
        d_model: int,
        micro_heads: int = 2,
        micro_kv_heads: int = 1,
        head_dim: int = 64,
        init_scale: float = 0.25,
        zero_init_out: bool = False,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        assert micro_heads % micro_kv_heads == 0
        self.d_model = d_model
        self.micro_heads = micro_heads
        self.micro_kv_heads = micro_kv_heads
        self.head_dim = head_dim
        self.inner = micro_heads * head_dim
        self.eps = eps

        self.q_proj = nn.Linear(d_model, self.inner * 2, bias=False)
        self.k_proj = nn.Linear(d_model, micro_kv_heads * head_dim * 2, bias=False)
        self.v_proj = nn.Linear(d_model, micro_kv_heads * head_dim, bias=False)
        self.g_proj = nn.Linear(d_model, self.inner, bias=False)
        self.o_proj = nn.Linear(self.inner, d_model, bias=False)
        self.lam = nn.Parameter(torch.full((micro_heads,), 0.4))
        self.subnorm_w = nn.Parameter(torch.ones(head_dim))
        self.micro_scale = nn.Parameter(torch.tensor(float(init_scale)))
        if zero_init_out:
            nn.init.zeros_(self.o_proj.weight)

    @staticmethod
    def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        c = cos[None, None, : x.size(2), :].to(x.dtype)
        s = sin[None, None, : x.size(2), :].to(x.dtype)
        x1, x2 = x[..., ::2], x[..., 1::2]
        return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        q1, q2 = self.q_proj(x).chunk(2, dim=-1)
        k1, k2 = self.k_proj(x).chunk(2, dim=-1)
        q1 = self._apply_rope(q1.view(B, T, self.micro_heads, self.head_dim).transpose(1, 2), cos, sin)
        q2 = self._apply_rope(q2.view(B, T, self.micro_heads, self.head_dim).transpose(1, 2), cos, sin)
        k1 = self._apply_rope(k1.view(B, T, self.micro_kv_heads, self.head_dim).transpose(1, 2), cos, sin)
        k2 = self._apply_rope(k2.view(B, T, self.micro_kv_heads, self.head_dim).transpose(1, 2), cos, sin)
        v = self.v_proj(x).view(B, T, self.micro_kv_heads, self.head_dim).transpose(1, 2)
        if self.micro_heads != self.micro_kv_heads:
            rep = self.micro_heads // self.micro_kv_heads
            k1 = k1.repeat_interleave(rep, dim=1)
            k2 = k2.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        is_causal = attn_mask is None
        a1 = F.scaled_dot_product_attention(q1, k1, v, attn_mask=attn_mask, is_causal=is_causal)
        a2 = F.scaled_dot_product_attention(q2, k2, v, attn_mask=attn_mask, is_causal=is_causal)
        lam = torch.sigmoid(self.lam)[None, :, None, None].to(a1.dtype)
        diff = (a1 - lam * a2).transpose(1, 2)
        diff = F.rms_norm(diff, (self.head_dim,), self.subnorm_w, self.eps).contiguous().view(B, T, self.inner)
        out = self.o_proj(diff * torch.sigmoid(self.g_proj(x)))
        return self.micro_scale * out
