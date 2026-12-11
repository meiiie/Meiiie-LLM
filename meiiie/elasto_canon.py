"""ElastoCanon: Elastic Content-Gated Horizontal Latch with Fused Triton Kernel.

Strict O(d)-state, O(T)-time generalization of static Canon-4 (Allen-Zhu, NeurIPS 2025)
and ShortConv-4 (Yang et al., ICLR 2025) that removes the fixed-width K=4 binding horizon:

    alpha_t = sigmoid(W_a2 * SiLU(W_a1 * x_t) + b_a)    # multi-timescale content latch gate
    c_t     = (1 - alpha_t) * c_{t-1} + alpha_t * x_t    # strictly causal selective EMA latch
    y_t     = x_t + beta_t * RMSNorm(c_{t-1}) [+ Conv4_local(x)_t]

Supports exact document-boundary resets (`doc_ids`), pure-PyTorch O(log T) Hillis-Steele
associative scan (CPU/GPU fallback), and a zero-HBM-overhead fused Triton forward/backward
register scan on CUDA.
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
except Exception:  # pragma: no cover - CPU / non-Triton environments
    triton = None
    tl = None
    _HAS_TRITON = False


def selective_ema_scan_pytorch(
    x: torch.Tensor,
    alpha: torch.Tensor,
    doc_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact O(log T) Hillis-Steele parallel scan returning strictly causal c_{t-1}.

    When `doc_ids` is provided (`[B, T]`), resets the latch cleanly to 0 at every
    document boundary (`doc_ids[:, t] != doc_ids[:, t-1]`) so zero state leaks across documents.
    """
    _B, T, _D = x.shape
    a = (1.0 - alpha).float()
    b = (alpha * x).float()
    if doc_ids is not None:
        # Zero decay across doc boundaries so previous document state never enters new doc
        same_doc = torch.ones_like(doc_ids, dtype=torch.bool)
        same_doc[:, 1:] = doc_ids[:, 1:] == doc_ids[:, :-1]
        a = a * same_doc.unsqueeze(-1).float()

    step = 1
    while step < T:
        a_cur = a[:, step:]
        a = torch.cat([a[:, :step], a_cur * a[:, :-step]], dim=1)
        b = torch.cat([b[:, :step], a_cur * b[:, :-step] + b[:, step:]], dim=1)
        step <<= 1

    c_prev = torch.zeros_like(b)
    c_prev[:, 1:] = b[:, :-1]
    if doc_ids is not None:
        same_doc = torch.zeros_like(doc_ids, dtype=torch.bool)
        same_doc[:, 1:] = doc_ids[:, 1:] == doc_ids[:, :-1]
        c_prev = c_prev * same_doc.unsqueeze(-1).float()
    return c_prev.to(x.dtype)


if _HAS_TRITON:
    @triton.jit
    def _elasto_scan_fwd_kernel(
        X_ptr, A_ptr, Y_ptr,
        stride_b, stride_t, stride_d,
        T, D,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        base = pid_b * stride_b + offs_d * stride_d
        c = tl.zeros([BLOCK_D], dtype=tl.float32)

        for t in range(0, T):
            off = base + t * stride_t
            tl.store(Y_ptr + off, c, mask=mask_d)
            x_t = tl.load(X_ptr + off, mask=mask_d, other=0.0).to(tl.float32)
            a_t = tl.load(A_ptr + off, mask=mask_d, other=0.0).to(tl.float32)
            c = (1.0 - a_t) * c + a_t * x_t

    @triton.jit
    def _elasto_scan_bwd_kernel(
        X_ptr, A_ptr, Y_ptr, DY_ptr, DX_ptr, DA_ptr,
        stride_b, stride_t, stride_d,
        T, D,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        base = pid_b * stride_b + offs_d * stride_d
        adj = tl.zeros([BLOCK_D], dtype=tl.float32)

        for rev in range(0, T):
            t = T - 1 - rev
            off = base + t * stride_t
            x_t = tl.load(X_ptr + off, mask=mask_d, other=0.0).to(tl.float32)
            a_t = tl.load(A_ptr + off, mask=mask_d, other=0.0).to(tl.float32)
            c_prev_t = tl.load(Y_ptr + off, mask=mask_d, other=0.0).to(tl.float32)
            dy_t = tl.load(DY_ptr + off, mask=mask_d, other=0.0).to(tl.float32)

            dx_t = adj * a_t
            da_t = adj * (x_t - c_prev_t)
            tl.store(DX_ptr + off, dx_t, mask=mask_d)
            tl.store(DA_ptr + off, da_t, mask=mask_d)

            adj = adj * (1.0 - a_t) + dy_t


class _TritonElastoScanFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        x_c = x.contiguous()
        a_c = alpha.contiguous()
        B, T, D = x_c.shape
        y = torch.empty_like(x_c)
        BLOCK_D = 128 if D >= 128 else 64
        grid = (B, triton.cdiv(D, BLOCK_D))
        _elasto_scan_fwd_kernel[grid](
            x_c, a_c, y,
            x_c.stride(0), x_c.stride(1), x_c.stride(2),
            T, D, BLOCK_D=BLOCK_D,
        )
        ctx.save_for_backward(x_c, a_c, y)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, a_c, y = ctx.saved_tensors
        dy_c = dy.contiguous()
        B, T, D = x_c.shape
        dx = torch.empty_like(x_c)
        da = torch.empty_like(a_c)
        BLOCK_D = 128 if D >= 128 else 64
        grid = (B, triton.cdiv(D, BLOCK_D))
        _elasto_scan_bwd_kernel[grid](
            x_c, a_c, y, dy_c, dx, da,
            x_c.stride(0), x_c.stride(1), x_c.stride(2),
            T, D, BLOCK_D=BLOCK_D,
        )
        return dx, da


def selective_ema_scan(
    x: torch.Tensor,
    alpha: torch.Tensor,
    doc_ids: torch.Tensor | None = None,
    use_triton: bool = True,
) -> torch.Tensor:
    """Dispatch to fused Triton register scan on CUDA (when doc_ids is None) or exact PyTorch scan."""
    if use_triton and _HAS_TRITON and x.is_cuda and doc_ids is None:
        return _TritonElastoScanFn.apply(x, alpha)
    return selective_ema_scan_pytorch(x, alpha, doc_ids=doc_ids)


class ElastoCanon(nn.Module):
    """Elastic Content-Gated Horizontal Latch (drop-in upgrade over Canon-4 / ShortConv-4).

    Parameters:
      d_model       : hidden dimension
      rank          : low-rank bottleneck for content latch and readout gates (default 32)
      include_local : whether to include a zero-init local depthwise Conv1d(W=4) companion branch
      tau_min/max   : log-spaced initial timescale span for multi-scale gradient flow at step 0
      use_triton    : enable fused Triton forward/backward scan on CUDA
    """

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
            nn.init.constant_(self.r_up.bias, -1.1)  # sigmoid(-1.1) ~ 0.25 -> nonzero dL/d(alpha) at step 0

        self.c_norm_weight = nn.Parameter(torch.ones(d_model))
        self.local_conv = (
            nn.Conv1d(d_model, d_model, 4, groups=d_model, padding=3, bias=False)
            if (include_local and not dynamic_local)
            else None
        )
        if self.local_conv is not None:
            nn.init.zeros_(self.local_conv.weight)

        # Unified Dynamic-Elastic V2: shares bottleneck u_t = SiLU(r_down(x_t)) to generate
        # 4-tap dynamic local weights w_{t,0..3} for short-range syllable composition alongside
        # the infinite-horizon O(d) elastic latch!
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
        """Forward pass for training (`state=None`) or O(1)-state streaming decode (`state!=None`)."""
        u_a = F.silu(self.a_down(x))
        u_r = F.silu(self.r_down(x))
        alpha = torch.sigmoid(self.a_up(u_a))
        read_gate = torch.sigmoid(self.r_up(u_r))

        if state is not None:
            # O(1) single-step autoregressive decoding: x is [B, 1, D], state is [B, 1, D]
            c_prev = state
            next_state = (1.0 - alpha) * state + alpha * x
            c_normed = F.rms_norm(c_prev, (self.d_model,), self.c_norm_weight, self.eps)
            out = x + read_gate * c_normed
            return out, next_state

        c_prev = selective_ema_scan(x, alpha, doc_ids=doc_ids, use_triton=self.use_triton)
        c_normed = F.rms_norm(c_prev, (self.d_model,), self.c_norm_weight, self.eps)
        out = x + read_gate * c_normed
        if self.loc_up is not None:
            B, T, D = x.shape
            w_loc = torch.tanh(self.loc_up(u_r)).view(B, T, 4, D)
            x_pad = F.pad(x, (0, 0, 3, 0))
            if doc_ids is not None:
                # Mask local taps across document boundaries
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
            loc = self.local_conv(x.transpose(1, 2))[..., : x.size(1)].transpose(1, 2)
            out = out + loc
        return out


class MicroAnchorDiffAttn(nn.Module):
    """Lightweight Layer-0 Differential Attention Micro-Anchor (1-2 heads, O(1/4) KV cost).

    Runs in parallel with Layer-0 linear recurrence (e.g. GatedDeltaNet) on top of ElastoCanon
    to trigger the Three-Pillar Symbiotic Induction Phase Transition (ElastoCanon x Layer-0 x DiffAttn)
    WITHOUT stealing any deep Global Attention layer from `(3, 7, 11, ...)`.
    """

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
        # x: [B, H, T, Dh], cos/sin: [T, Dh//2]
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

