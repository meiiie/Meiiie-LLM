"""MuLoCo (DiLoCo + NorMuon) Low-Communication Multi-Colab Coordinator over Google Drive.

Implements the exact DeepMind DiLoCo / ICML MuLoCo outer-optimizer protocol for linking 2+
independent Google Colab Blackwell GPUs (even across separate accounts!) without NVLink/LAN:
  1. Each worker k starts from global weights `theta_t`, trains independently with inner NorMuon
     for H local steps (e.g. H=250 steps = ~30 min) on its own data partition (0 bytes network).
  2. Each worker computes compact BF16 pseudo-gradient delta: `delta_k = theta_t - theta_k^(H)`
     (~1.98 GB for Meiiie-1B v4 instead of 8.27 GB full optimizer state) and uploads to Drive.
  3. The coordinator averages surviving worker deltas `g_outer = mean(delta_k)` (fault-tolerant
     if any worker is preempted!) and applies Outer SGD with Nesterov momentum:
         v_{t+1} = mu * v_t + g_outer
         theta_{t+1} = theta_t - outer_lr * (g_outer + mu * v_{t+1})
  4. Workers pull updated `theta_{t+1}` and begin round t+1 seamlessly.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import subprocess
from typing import Any

import torch


def pack_transport_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Pack compact transport checkpoint: BF16 for large >=2D matrices, FP32 for sensitive 1D params (norms/gates/biases).

    Preserving 1D params in FP32 adds <2 MB out of ~2.1 GB (<0.1%) while preventing
    cumulative BF16 truncation drift on RMSNorm, BlockAttnRes queries, and SmearGate.
    """
    packed: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        t = v.detach().cpu()
        if t.is_floating_point():
            packed[k] = t.to(torch.bfloat16) if t.ndim >= 2 else t.to(torch.float32)
        else:
            packed[k] = t
    return packed


def compute_weight_delta(
    base_sd: dict[str, torch.Tensor],
    worker_sd: dict[str, torch.Tensor],
    *,
    delta_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Compute compact pseudo-gradient delta = base - worker (BF16 for >=2D, FP32 for 1D)."""
    delta: dict[str, torch.Tensor] = {}
    for k, base_t in base_sd.items():
        if k not in worker_sd:
            continue
        w_t = worker_sd[k]
        if base_t.is_floating_point():
            d_f32 = base_t.detach().float().cpu() - w_t.detach().float().cpu()
            delta[k] = d_f32.to(delta_dtype) if base_t.ndim >= 2 else d_f32
    return delta


def pack_int8_delta(delta: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Compress >=2D pseudo-gradients with per-row symmetric INT8 (~50% smaller, ~0.000 loss impact per INTELLECT-1/Streaming DiLoCo).

    1D / scalar parameters (RMSNorm, BlockAttnRes queries, SmearGate, biases) stay exact FP32 (<2 MB total).
    """
    packed: dict[str, Any] = {}
    for k, t in delta.items():
        cpu_t = t.detach().cpu()
        if cpu_t.is_floating_point() and cpu_t.ndim >= 2 and cpu_t.numel() > 0:
            f32 = cpu_t.float()
            abs_max = f32.abs().amax(dim=-1, keepdim=True)
            scale = (abs_max / 127.0).clamp_min(1e-12)
            q = torch.round(f32 / scale).clamp(-127.0, 127.0).to(torch.int8)
            packed[k] = {"q": q, "s": scale.to(torch.float16)}
        else:
            packed[k] = cpu_t.float() if cpu_t.is_floating_point() else cpu_t
    return packed


def unpack_delta(payload: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Unpack either INT8 per-row compressed deltas or legacy BF16/FP32 deltas into FP32/BF16 CPU tensors."""
    raw = payload["delta"] if isinstance(payload, dict) and "delta" in payload and isinstance(payload["delta"], dict) else payload
    out: dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        if isinstance(v, dict) and "q" in v and "s" in v:
            out[k] = v["q"].float() * v["s"].float()
        elif isinstance(v, torch.Tensor):
            out[k] = v.detach().cpu()
    return out


def validate_delta_finite(
    delta: dict[str, torch.Tensor],
    expected_keys: set[str] | None = None,
) -> tuple[bool, str]:
    """Verify a worker delta is non-empty, schema-consistent, and strictly finite (no NaN/Inf poisoning)."""
    if not delta:
        return False, "empty delta"
    if expected_keys is not None:
        missing = expected_keys - set(delta.keys())
        if missing:
            return False, f"missing {len(missing)} keys (e.g. {sorted(missing)[:3]})"
    for k, t in delta.items():
        if t.is_floating_point() and not bool(torch.isfinite(t).all().item()):
            return False, f"non-finite values in tensor '{k}'"
    return True, "ok"


def apply_outer_nesterov_step(
    base_sd: dict[str, torch.Tensor],
    worker_deltas: list[dict[str, torch.Tensor]],
    outer_momentum_buf: dict[str, torch.Tensor] | None = None,
    *,
    outer_lr: float = 0.7,
    outer_momentum: float = 0.7,
    delta_weights: list[float] | None = None,
    fednova_step_counts: list[int] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Apply exact DiLoCo / MuLoCo Outer SGD with Nesterov momentum across K worker deltas in FP32.

    When `fednova_step_counts=[H_1, ..., H_K]` is passed for heterogeneous GPUs (e.g. A100 H=150
    paired with Blackwell G4 H=230), each raw delta already equals `H_i * g_i`. Exact sample-weighted
    FedNova aggregation computes `mean(H) * (sum_i delta_i / sum_i H_i) = (1/K) * sum_i delta_i`,
    avoiding the `H_i^2` over-weighting skew of multiplying raw deltas by `H_i`.
    """
    if not worker_deltas:
        raise ValueError("worker_deltas must contain at least 1 worker delta")
    if fednova_step_counts is not None:
        if len(fednova_step_counts) != len(worker_deltas) or any(int(h) <= 0 for h in fednova_step_counts):
            raise ValueError("fednova_step_counts must match worker_deltas with strictly positive step counts")
        total_h = float(sum(int(h) for h in fednova_step_counts))
        mean_h = total_h / float(len(fednova_step_counts))
        # Each worker delta_i = H_i * g_i, so alpha = mean_h / total_h = 1 / K gives exact sample-weighted FedNova.
        norm_w = [mean_h / total_h] * len(worker_deltas)
    elif delta_weights is not None:
        if len(delta_weights) != len(worker_deltas) or sum(delta_weights) <= 0:
            raise ValueError("delta_weights must match worker_deltas with positive sum")
        total_w = float(sum(delta_weights))
        norm_w = [float(w) / total_w for w in delta_weights]
    else:
        norm_w = [1.0 / float(len(worker_deltas))] * len(worker_deltas)

    next_sd: dict[str, torch.Tensor] = {}
    next_buf: dict[str, torch.Tensor] = {}
    prev_buf = outer_momentum_buf or {}

    for name, base_t in base_sd.items():
        if not base_t.is_floating_point() or name not in worker_deltas[0]:
            next_sd[name] = base_t.detach().clone().cpu()
            continue
        avg_g = torch.zeros_like(base_t, dtype=torch.float32, device="cpu")
        for wd, w_coef in zip(worker_deltas, norm_w, strict=True):
            avg_g.add_(wd[name].detach().float().cpu(), alpha=w_coef)

        v_prev = prev_buf[name].detach().float().cpu() if name in prev_buf else torch.zeros_like(avg_g)
        v_new = outer_momentum * v_prev + avg_g
        nesterov_g = avg_g + outer_momentum * v_new
        updated = (base_t.detach().float().cpu() - outer_lr * nesterov_g).to(base_t.dtype)

        next_sd[name] = updated
        next_buf[name] = v_new
    return next_sd, next_buf


def _extract_model_sd(ckpt_obj: dict[str, Any]) -> dict[str, torch.Tensor]:
    if "model" in ckpt_obj and isinstance(ckpt_obj["model"], dict):
        return ckpt_obj["model"]
    if "state_dict" in ckpt_obj and isinstance(ckpt_obj["state_dict"], dict):
        return ckpt_obj["state_dict"]
    return ckpt_obj


def _rclone(rclone_conf: str, *args: str) -> None:
    rclone_bin = shutil.which("rclone") or "rclone"
    cmd = [rclone_bin, "--config", rclone_conf, *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"rclone failed ({proc.returncode}): {proc.stderr.strip()}")


def main() -> None:
    p = argparse.ArgumentParser(description="MuLoCo 2+ Worker Google Drive Coordinator")
    p.add_argument("--action", required=True, choices=["push-delta", "merge-round"])
    p.add_argument("--base-ckpt", required=True, help="Local base checkpoint before inner steps")
    p.add_argument("--worker-ckpt", default="", help="Local worker checkpoint after H inner steps (push-delta)")
    p.add_argument("--worker-id", default="w0", help="Worker identifier (e.g. w0, w1)")
    p.add_argument("--round", type=int, required=True, help="MuLoCo outer synchronization round index")
    p.add_argument("--delta-dir", default="/content/meiiie_lab/muloco_deltas")
    p.add_argument("--drive-dir", default="", help="Optional rclone remote dir (e.g. meiiie_gdrive:Meiiie_Data_Vault/muloco_1b_v4)")
    p.add_argument("--rclone-conf", default="/root/.config/rclone/rclone.conf")
    p.add_argument("--outer-lr", type=float, default=0.7)
    p.add_argument("--outer-momentum", type=float, default=0.7)
    p.add_argument("--local-steps", type=int, default=0, help="Local steps H per worker so merged global step advances by len(deltas)*H.")
    p.add_argument("--outer-state", default="", help="Path to persistent outer momentum buffer .pt")
    p.add_argument("--output-ckpt", default="", help="Output merged global checkpoint .pt (merge-round)")
    args = p.parse_args()

    delta_dir = pathlib.Path(args.delta_dir)
    delta_dir.mkdir(parents=True, exist_ok=True)
    round_tag = f"round_{args.round:04d}"

    if args.action == "push-delta":
        base_obj = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
        worker_obj = torch.load(args.worker_ckpt, map_location="cpu", weights_only=False)
        delta = compute_weight_delta(_extract_model_sd(base_obj), _extract_model_sd(worker_obj))
        out_p = delta_dir / f"{round_tag}_delta_{args.worker_id}.pt"
        torch.save({"round": args.round, "worker_id": args.worker_id, "delta": delta}, out_p)
        print(f"[muloco] Saved BF16 delta {out_p.name} ({out_p.stat().st_size / 1e6:.1f} MB)", flush=True)
        if args.drive_dir:
            _rclone(args.rclone_conf, "copyto", "--drive-chunk-size", "32M", "--buffer-size", "32M", str(out_p), f"{args.drive_dir.rstrip('/')}/{out_p.name}")
            print(f"[muloco] Uploaded {out_p.name} -> {args.drive_dir}", flush=True)
        return

    # merge-round
    if args.drive_dir:
        _rclone(args.rclone_conf, "copy", args.drive_dir, str(delta_dir), "--include", f"{round_tag}_delta_*.pt")
    delta_files = sorted(delta_dir.glob(f"{round_tag}_delta_*.pt"))
    if not delta_files:
        raise FileNotFoundError(f"No worker deltas found for {round_tag} in {delta_dir}")

    base_obj = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    base_sd = _extract_model_sd(base_obj)
    deltas = [torch.load(df, map_location="cpu", weights_only=False)["delta"] for df in delta_files]

    outer_buf_path = pathlib.Path(args.outer_state) if args.outer_state else (delta_dir / "outer_momentum.pt")
    outer_buf = torch.load(outer_buf_path, map_location="cpu", weights_only=False) if outer_buf_path.exists() else None

    next_sd, next_buf = apply_outer_nesterov_step(
        base_sd,
        deltas,
        outer_buf,
        outer_lr=args.outer_lr,
        outer_momentum=args.outer_momentum,
    )
    torch.save(next_buf, outer_buf_path)
    out_ckpt = pathlib.Path(args.output_ckpt or (delta_dir / f"{round_tag}_global.pt"))
    # Compact global transport (BF16 2D matrices + FP32 1D norms/gates)
    compact_sd = pack_transport_state_dict(next_sd)
    merged_payload: dict[str, Any] = {
        "model": compact_sd,
        "config": base_obj.get("config"),
        "step": int(base_obj.get("step", 0)) + (len(deltas) * int(args.local_steps) if args.local_steps > 0 else 0),
        "train_cursor": int(base_obj.get("train_cursor", 0)),
        "anneal_cursor": int(base_obj.get("anneal_cursor", 0)),
        "muloco_round": args.round,
        "muloco_workers": [df.stem for df in delta_files],
    }
    torch.save(merged_payload, out_ckpt)
    print(
        json.dumps(
            {
                "round": args.round,
                "workers_merged": len(deltas),
                "output_ckpt": str(out_ckpt),
                "size_mb": round(out_ckpt.stat().st_size / 1e6, 1),
            }
        ),
        flush=True,
    )
    if args.drive_dir:
        _rclone(args.rclone_conf, "copyto", "--drive-chunk-size", "32M", "--buffer-size", "32M", str(out_ckpt), f"{args.drive_dir.rstrip('/')}/{out_ckpt.name}")


if __name__ == "__main__":
    main()
