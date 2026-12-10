"""Persistent In-Process Fault-Tolerant Multi-Colab MuLoCo Worker & Coordinator.

Links 2 to 4+ independent Google Colab Blackwell G4 GPUs (across 1 or multiple accounts) via Google Drive:
  - Initializes MeiiieV2, TorchAO FP8/MXFP8, torch.compile(), and NorMuon optimizer ONCE per process
    (ZERO subprocess respawn, ZERO per-round torch.compile re-warmup, ZERO 8.5 GB round-trip disk I/O).
  - Each round r:
      1. Pulls compact ~2.0 GB BF16 `round_{r:04d}_global.pt` from Drive and copies weights IN-PLACE
         into the live compiled model (preserving compiled graphs and inner NorMuon momentum buffers).
      2. Trains H local inner NorMuon steps on this worker's disjoint data slice (`--worker-rank`)
         using the true global step for WSD LR schedule & Diamond Anneal synchronization.
      3. Computes compact BF16 pseudo-gradient delta directly in memory (`~1.98 GB`) and pushes to Drive.
      4. Coordinator waits up to `--quorum-wait-sec` for `--expected-workers` deltas (fault-tolerant:
         proceeds with >= 1 surviving delta if another Colab hits 24h cutoff), merges via Outer SGD
         with Nesterov momentum in-process, loads merged weights in-place to run fast held-out `eval_ce`
         (zero extra VRAM allocation), uploads `round_{r+1:04d}_global.pt`, and asynchronously mirrors
         `latest.pt` + `muloco_metrics.jsonl` to `checkpoints/` while Round r+1 begins immediately.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import torch

from meiiie.config import MeiiieConfig, get_preset
from meiiie.kaggle_train_60m import _atomic_torch_save, evaluate_ce_only
from meiiie.model import MeiiieV2
from meiiie.muloco_drive_sync import (
    _extract_model_sd,
    apply_outer_nesterov_step,
    compute_weight_delta,
    pack_int8_delta,
    pack_transport_state_dict,
    unpack_delta,
    validate_delta_finite,
)
from meiiie.optim import build_optimizer, safe_fp16_step, safe_step, wsd_lr_multiplier
from meiiie.train import MemmapPackedDataset, seed_all


def _run(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, text=True, capture_output=True, check=check)


def _rclone_upload_cmd(rclone_bin: str, rclone_conf: str, src: str, dst: str) -> list[str]:
    return [
        rclone_bin,
        "--config",
        rclone_conf,
        "copyto",
        "--drive-chunk-size",
        "32M",
        "--buffer-size",
        "32M",
        src,
        dst,
    ]


def _rclone_ls(rclone_bin: str, rclone_conf: str, remote_dir: str) -> list[str]:
    proc = _run([rclone_bin, "--config", rclone_conf, "lsf", remote_dir], check=False)
    if proc.returncode != 0:
        return []
    return [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]


_SAFE_FILE_RE = re.compile(r"^[A-Za-z0-9_.-]+\.(?:pt|jsonl)$")


def start_muloco_http_hub(
    work_dir: pathlib.Path,
    delta_dir: pathlib.Path,
    port: int,
    token: str,
) -> ThreadingHTTPServer:
    """Start authenticated streaming HTTP file hub on coordinator (eliminates Drive 403 rate limits)."""
    auth_header = f"Bearer {token}" if token else ""

    class _HubHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *a: Any) -> None:
            return

        def _check_auth(self) -> bool:
            if not auth_header:
                return True
            if self.headers.get("Authorization", "") != auth_header:
                self.send_response(403)
                self.send_header("Content-Length", "9")
                self.end_headers()
                self.wfile.write(b"Forbidden")
                return False
            return True

        def do_GET(self) -> None:
            if not self._check_auth():
                return
            if self.path == "/list":
                names = sorted(
                    {p.name for p in work_dir.glob("round_*_global.pt")}
                    | {p.name for p in delta_dir.glob("round_*_delta_*.pt")}
                )
                body = json.dumps({"files": names}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path.startswith("/file/"):
                fname = self.path[len("/file/") :]
                if not _SAFE_FILE_RE.fullmatch(fname):
                    self.send_response(400)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                target = work_dir / fname
                if not target.exists():
                    target = delta_dir / fname
                if not target.exists():
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                size = target.stat().st_size
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(size))
                self.end_headers()
                with target.open("rb") as f:
                    while True:
                        chunk = f.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                return
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_PUT(self) -> None:
            if not self._check_auth():
                return
            if not self.path.startswith("/delta/"):
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            fname = self.path[len("/delta/") :]
            if not _SAFE_FILE_RE.fullmatch(fname):
                self.send_response(400)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            tmp_p = delta_dir / f".{fname}.tmp.{threading.get_ident()}"
            dst_p = delta_dir / fname
            rem = length
            with tmp_p.open("wb") as f:
                while rem > 0:
                    chunk = self.rfile.read(min(4 * 1024 * 1024, rem))
                    if not chunk:
                        break
                    f.write(chunk)
                    rem -= len(chunk)
            if rem != 0:
                tmp_p.unlink(missing_ok=True)
                self.send_response(400)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            os.replace(tmp_p, dst_p)
            body = b"OK"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", port), _HubHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv


def _hub_list(hub_url: str, token: str) -> list[str]:
    cmd = ["curl", "-fsS", "--max-time", "20"]
    if token:
        cmd += ["-H", f"Authorization: Bearer {token}"]
    cmd.append(f"{hub_url.rstrip('/')}/list")
    proc = _run(cmd, check=False)
    if proc.returncode != 0:
        return []
    try:
        return list(json.loads(proc.stdout).get("files", []))
    except Exception:
        return []


def _hub_download_cmd(hub_url: str, token: str, fname: str, tmp: pathlib.Path) -> list[str]:
    cmd = [
        "curl",
        "-fsSL",
        "--connect-timeout",
        "20",
        "--speed-time",
        "30",
        "--speed-limit",
        "100000",
        "--retry",
        "5",
        "--retry-delay",
        "3",
        "-o",
        str(tmp),
    ]
    if token:
        cmd += ["-H", f"Authorization: Bearer {token}"]
    cmd.append(f"{hub_url.rstrip('/')}/file/{fname}")
    return cmd


def _hub_download(hub_url: str, token: str, fname: str, dst: pathlib.Path) -> None:
    tmp = dst.with_name(f".{dst.name}.dl")
    try:
        _run(_hub_download_cmd(hub_url, token, fname, tmp), check=True)
        os.replace(tmp, dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _hub_upload_delta(hub_url: str, token: str, src: pathlib.Path, fname: str) -> None:
    cmd = [
        "curl",
        "-fsS",
        "--connect-timeout",
        "20",
        "--speed-time",
        "30",
        "--speed-limit",
        "100000",
        "--retry",
        "5",
        "--retry-delay",
        "3",
        "-T",
        str(src),
    ]
    if token:
        cmd += ["-H", f"Authorization: Bearer {token}"]
    cmd.append(f"{hub_url.rstrip('/')}/delta/{fname}")
    _run(cmd, check=True)


def save_outer_momentum_state(path: pathlib.Path, round_idx: int, buf: dict[str, torch.Tensor]) -> None:
    """Atomically save round-tagged Outer Nesterov momentum so crash retries are idempotent."""
    _atomic_torch_save({"round": int(round_idx), "buf": buf}, path)


def load_outer_momentum_state(path: pathlib.Path, current_round: int) -> dict[str, torch.Tensor] | None:
    """Load Outer Nesterov momentum only if saved from an earlier round (prevents double-application on crash retry)."""
    if not path.exists():
        return None
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and "round" in obj and "buf" in obj:
        if int(obj["round"]) >= int(current_round):
            return None
        return obj["buf"]
    return obj


def resolve_secret_token(raw_token: str, token_file: str = "", env_var: str = "MEIIIE_R2_TOKEN") -> str:
    """Resolve bearer token from file -> env var -> CLI flag so secrets need not appear in ps aux."""
    if token_file:
        p = pathlib.Path(token_file)
        if p.is_file():
            tok = p.read_text(encoding="utf-8").strip()
            if tok:
                return tok
    env_tok = os.environ.get(env_var, "").strip()
    if env_tok:
        return env_tok
    return raw_token.strip()


def _r2_req_json(
    method: str,
    url: str,
    token: str,
    body: bytes | None = None,
    *,
    retries: int = 5,
    timeout: int = 60,
) -> dict[str, Any]:
    hdr = {"Authorization": f"Bearer {token}", "User-Agent": "Meiiie-MuLoCo/1.0"}
    if body is not None:
        hdr["Content-Type"] = "application/json"
    last_exc: Exception | None = None
    for attempt in range(max(1, retries)):
        try:
            req = urllib.request.Request(url, data=body, headers=hdr, method=method)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_exc = exc
            if attempt + 1 >= retries:
                break
            time.sleep(min(15, 2 * (attempt + 1)))
    assert last_exc is not None
    raise last_exc


def r2_abort_multipart(r2_url: str, token: str, key: str, upload_id: str) -> None:
    """Best-effort abort of a failed R2 multipart upload so partial parts never leak storage quota."""
    try:
        req = urllib.request.Request(
            f"{r2_url.rstrip('/')}/mpu/{key}/{upload_id}",
            headers={"Authorization": f"Bearer {token}", "User-Agent": "Meiiie-MuLoCo/1.0"},
            method="DELETE",
        )
        with urllib.request.urlopen(req, timeout=30):
            pass
    except OSError:
        return


def r2_put_json(r2_url: str, token: str, key: str, payload: dict[str, Any]) -> bool:
    """Write a small JSON state object (e.g. worker heartbeat) to R2 without stalling training."""
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    try:
        req = urllib.request.Request(
            f"{r2_url.rstrip('/')}/file/{key}",
            data=data,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "User-Agent": "Meiiie-MuLoCo/1.0",
            },
            method="PUT",
        )
        with urllib.request.urlopen(req, timeout=15):
            return True
    except OSError:
        return False


def r2_get_json(r2_url: str, token: str, key: str) -> dict[str, Any] | None:
    """Fetch a small JSON object from R2; returns None on 404 or transient error."""
    try:
        req = urllib.request.Request(
            f"{r2_url.rstrip('/')}/file/{key}",
            headers={"Authorization": f"Bearer {token}", "User-Agent": "Meiiie-MuLoCo/1.0"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            obj = json.loads(resp.read().decode("utf-8"))
            return obj if isinstance(obj, dict) else None
    except (OSError, ValueError):
        return None


def r2_fetch_heartbeats(r2_url: str, token: str, files: list[str] | None = None) -> list[dict[str, Any]]:
    """Read all worker heartbeat JSONs (`hb_*.json`) currently registered on R2."""
    listing = files if files is not None else _hub_list(r2_url, token)
    hb_keys = sorted(f for f in listing if re.fullmatch(r"hb_[A-Za-z0-9_-]+\.json", f))
    out: list[dict[str, Any]] = []
    for key in hb_keys:
        obj = r2_get_json(r2_url, token, key)
        if obj is not None:
            out.append(obj)
    return out


def compute_elastic_quorum(
    heartbeats: list[dict[str, Any]],
    current_round: int,
    found_worker_ids: set[str],
    now_ts: float,
    *,
    stale_sec: float = 240.0,
    min_workers: int = 1,
    self_worker_id: str | None = None,
) -> tuple[int, list[str]]:
    """Compute live target worker quorum for `current_round` from R2 heartbeats (INTELLECT-1 / Decoupled DiLoCo style).

    Automatically expands target quorum when new GPUs join `current_round` mid-run and automatically
    shrinks when a preempted/CU-exhausted GPU stops heartbeating for > `stale_sec`.
    """
    active: set[str] = set(found_worker_ids)
    if self_worker_id:
        active.add(self_worker_id)
    for hb in heartbeats:
        wid = str(hb.get("worker_id", "")).strip()
        if not wid:
            continue
        ts = float(hb.get("ts", 0.0))
        hb_round = int(hb.get("round", -1))
        status = str(hb.get("status", "training"))
        if status == "exited":
            continue
        if (now_ts - ts) <= stale_sec and hb_round == int(current_round):
            active.add(wid)
    target = max(int(min_workers), len(active))
    return target, sorted(active)


def r2_head_object(r2_url: str, token: str, key: str) -> tuple[int | None, bool]:
    """Query R2 object byte size and byte-range support via HEAD /file/{key}."""
    try:
        req = urllib.request.Request(
            f"{r2_url.rstrip('/')}/file/{key}",
            headers={"Authorization": f"Bearer {token}", "User-Agent": "Meiiie-MuLoCo/1.0"},
            method="HEAD",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            cl = resp.headers.get("Content-Length")
            ar = (resp.headers.get("Accept-Ranges") or "").lower()
            size = int(cl) if cl is not None and cl.isdigit() else None
            return size, ("bytes" in ar)
    except OSError:
        return None, False


def r2_download_parallel(
    r2_url: str,
    token: str,
    key: str,
    dst: pathlib.Path,
    *,
    chunk_mb: int = 64,
    workers: int = 4,
) -> None:
    """Fast parallel HTTP Range-GET download from Cloudflare R2 Worker (transparent fallback to curl)."""
    size, accepts_ranges = r2_head_object(r2_url, token, key)
    chunk_bytes = max(4, int(chunk_mb)) * 1024 * 1024
    if not accepts_ranges or size is None or size <= chunk_bytes or workers <= 1:
        _hub_download(r2_url, token, key, dst)
        return

    base = r2_url.rstrip("/")
    tmp = dst.with_name(f".{dst.name}.dl.{threading.get_ident()}")
    ranges: list[tuple[int, int]] = []
    offset = 0
    while offset < size:
        end = min(size - 1, offset + chunk_bytes - 1)
        ranges.append((offset, end))
        offset = end + 1

    try:
        with tmp.open("wb") as f:
            f.truncate(size)

        def _fetch_range(span: tuple[int, int]) -> int:
            start, end = span
            expected = end - start + 1
            for attempt in range(5):
                try:
                    req = urllib.request.Request(
                        f"{base}/file/{key}",
                        headers={
                            "Authorization": f"Bearer {token}",
                            "Range": f"bytes={start}-{end}",
                            "User-Agent": "Meiiie-MuLoCo/1.0",
                        },
                        method="GET",
                    )
                    with urllib.request.urlopen(req, timeout=120) as resp:
                        if resp.status != 206:
                            raise OSError(f"Expected HTTP 206 for range {start}-{end}, got {resp.status}")
                        written = 0
                        with tmp.open("r+b") as out_f:
                            out_f.seek(start)
                            while True:
                                buf = resp.read(2 * 1024 * 1024)
                                if not buf:
                                    break
                                out_f.write(buf)
                                written += len(buf)
                        if written != expected:
                            raise OSError(f"Short range read for {key} ({start}-{end}): {written}/{expected}")
                        return written
                except OSError:
                    if attempt == 4:
                        raise
                    time.sleep(min(12, 2 * (attempt + 1)))
            raise RuntimeError("unreachable")

        with ThreadPoolExecutor(max_workers=min(workers, len(ranges))) as ex:
            total = sum(ex.map(_fetch_range, ranges))
        if total != size:
            raise OSError(f"Parallel download byte mismatch for {key}: {total}/{size}")
        os.replace(tmp, dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        # Safe single-stream fallback if parallel range fetch hits a transient edge error
        _hub_download(r2_url, token, key, dst)


def resolve_active_workers_estimate(
    base_obj: dict[str, Any] | None,
    *,
    last_merged_k: int = 0,
    elastic_k: int = 1,
    expected_workers: int = 1,
) -> int:
    """Resolve true active cluster size K without Coordinator start-of-round K=1 race.

    When Coordinator starts round r+1 right after uploading round_{r+1}_global.pt, remote workers
    have not yet downloaded it or updated their heartbeats to round r+1. Carrying forward
    `last_workers_merged` from both in-memory state and the global checkpoint prevents K_est from
    dropping to 1 (which would corrupt WSD decay LR progression and trigger inner solo EMA).
    """
    ckpt_k = 0
    if isinstance(base_obj, dict):
        if base_obj.get("last_workers_merged") is not None:
            ckpt_k = int(base_obj["last_workers_merged"])
        elif isinstance(base_obj.get("muloco_workers"), list):
            ckpt_k = len(base_obj["muloco_workers"])
    return max(1, int(expected_workers), int(last_merged_k), ckpt_k, int(elastic_k))


def sync_metrics_history_from_r2(r2_url: str, token: str, metrics_path: pathlib.Path) -> bool:
    """Restore existing R2 `muloco_metrics.jsonl` locally on Coordinator failover so history is never overwritten."""
    if metrics_path.exists() and metrics_path.stat().st_size > 0:
        return False
    size, _ = r2_head_object(r2_url, token, "muloco_metrics.jsonl")
    if not size or size <= 0:
        return False
    try:
        _hub_download(r2_url, token, "muloco_metrics.jsonl", metrics_path)
        return metrics_path.exists() and metrics_path.stat().st_size > 0
    except Exception:
        return False


def r2_upload_multipart(
    r2_url: str,
    token: str,
    src: pathlib.Path,
    key: str,
    *,
    part_mb: int = 50,
    workers: int = 8,
) -> None:
    """Fast parallel multipart upload to Cloudflare R2 Worker (50 MB parts, ~100-200 MB/s, 0 rate limits)."""
    base = r2_url.rstrip("/")
    size = src.stat().st_size
    if size <= 20 * 1024 * 1024:
        cmd = [
            "curl",
            "-fsS",
            "--connect-timeout",
            "20",
            "--max-time",
            "120",
            "--retry",
            "5",
            "--retry-delay",
            "2",
            "-X",
            "PUT",
            "-H",
            f"Authorization: Bearer {token}",
            "--data-binary",
            f"@{src}",
            f"{base}/file/{key}",
        ]
        _run(cmd, check=True)
        return
    init = _r2_req_json("POST", f"{base}/mpu/{key}", token)
    upload_id = init["uploadId"]
    part_bytes = part_mb * 1024 * 1024
    num_parts = (size + part_bytes - 1) // part_bytes

    def _upload_one(part_num: int) -> dict[str, Any]:
        offset = (part_num - 1) * part_bytes
        length = min(part_bytes, size - offset)
        for attempt in range(5):
            try:
                with src.open("rb") as f:
                    f.seek(offset)
                    chunk = f.read(length)
                req = urllib.request.Request(
                    f"{base}/mpu/{key}/{upload_id}/{part_num}",
                    data=chunk,
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Content-Type": "application/octet-stream",
                        "User-Agent": "Meiiie-MuLoCo/1.0",
                    },
                    method="PUT",
                )
                with urllib.request.urlopen(req, timeout=120) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(2 * (attempt + 1))
        raise RuntimeError("unreachable")

    try:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(_upload_one, range(1, num_parts + 1)))
        parts.sort(key=lambda p: int(p["partNumber"]))
        _r2_req_json(
            "POST",
            f"{base}/mpu/{key}/{upload_id}/complete",
            token,
            json.dumps({"parts": parts}).encode("utf-8"),
        )
    except Exception:
        r2_abort_multipart(r2_url, token, key, upload_id)
        raise


def r2_delete_key(r2_url: str, token: str, key: str) -> None:
    try:
        req = urllib.request.Request(
            f"{r2_url.rstrip('/')}/file/{key}",
            headers={"Authorization": f"Bearer {token}", "User-Agent": "Meiiie-MuLoCo/1.0"},
            method="DELETE",
        )
        with urllib.request.urlopen(req, timeout=30):
            pass
    except OSError:
        return


def find_latest_global_round(files: list[str]) -> int | None:
    best: int | None = None
    for name in files:
        m = re.fullmatch(r"round_(\d{4})_global\.pt", name)
        if m:
            r = int(m.group(1))
            if best is None or r > best:
                best = r
    return best


def compute_disjoint_cursor(
    base_cursor: int,
    worker_rank: int,
    round_idx: int,
    local_steps: int,
    grad_accum: int,
    stride: int = 1_100_000,
    data_shards: int = 8,
) -> int:
    """Compute zero-collision initial cursor for worker_rank.

    When data_shards > 1, aligns worker_rank onto residue class (cursor % data_shards == worker_rank % data_shards)
    and steps by +data_shards per micro-batch so up to `data_shards` elastic workers NEVER collide across an entire epoch.
    """
    n_shards = max(1, int(data_shards))
    if n_shards > 1:
        slot = int(worker_rank) % n_shards
        raw = int(base_cursor + round_idx * local_steps * grad_accum * n_shards)
        rem = raw % n_shards
        return raw + ((slot - rem) % n_shards)
    return int(base_cursor + worker_rank * stride + round_idx * local_steps * grad_accum)


def align_interleaved_cursor(cursor: int, worker_rank: int, data_shards: int) -> int:
    """Ensure a persisted cursor stays strictly on this worker's disjoint residue class mod data_shards."""
    n_shards = max(1, int(data_shards))
    if n_shards <= 1:
        return int(cursor)
    slot = int(worker_rank) % n_shards
    rem = int(cursor) % n_shards
    return int(cursor) + ((slot - rem) % n_shards)


def update_ema_state_fp32(
    ema_state: dict[str, torch.Tensor] | None,
    src_sd: dict[str, torch.Tensor],
    decay: float,
) -> dict[str, torch.Tensor]:
    """Update FP32 EMA weights in-place (works on both CPU and CUDA state dicts)."""
    d_ema = float(decay)
    if ema_state is None:
        return {
            k: v.detach().float().clone() if v.is_floating_point() else v.detach().clone()
            for k, v in src_sd.items()
        }
    with torch.no_grad():
        ema_floats: list[torch.Tensor] = []
        src_floats: list[torch.Tensor] = []
        for k, v in src_sd.items():
            if k not in ema_state:
                continue
            if v.is_floating_point():
                ema_floats.append(ema_state[k])
                src_floats.append(v.detach().to(device=ema_state[k].device, dtype=torch.float32))
            else:
                ema_state[k].copy_(v.detach().to(device=ema_state[k].device))
        if ema_floats:
            torch._foreach_mul_(ema_floats, d_ema)
            torch._foreach_add_(ema_floats, src_floats, alpha=1.0 - d_ema)
    return ema_state


def load_weights_inplace(raw_model: torch.nn.Module, state_dict: dict[str, torch.Tensor]) -> int:
    """Copy weights into live model parameters/buffers in-place without invalidating torch.compile graphs."""
    copied = 0
    with torch.no_grad():
        named_params = dict(raw_model.named_parameters())
        named_bufs = dict(raw_model.named_buffers())
        for name, src in state_dict.items():
            if name in named_params:
                dst = named_params[name]
                dst.data.copy_(src.to(device=dst.device, dtype=dst.dtype, non_blocking=True))
                copied += 1
            elif name in named_bufs:
                dst = named_bufs[name]
                dst.data.copy_(src.to(device=dst.device, dtype=dst.dtype, non_blocking=True))
                copied += 1
    return copied


def _apply_quant_training(raw_model: torch.nn.Module, recipe: str) -> str:
    """Apply TorchAO FP8 or MXFP8 linear training recipe on hidden Linear layers."""
    if recipe == "none":
        return "none"

    def _linear_filter(mod: torch.nn.Module, fqn: str) -> bool:
        if not isinstance(mod, torch.nn.Linear):
            return False
        if fqn.startswith(("embed", "lm_head", "engram")):
            return False
        return (mod.in_features % 32 == 0) and (mod.out_features % 32 == 0)

    if recipe.startswith("mxfp8"):
        from torchao.prototype.mx_formats import MXLinearConfig
        from torchao.quantization import quantize_

        cfg_name = recipe if recipe != "mxfp8" else "mxfp8_cublas"
        mx_cfg = MXLinearConfig.from_recipe_name(cfg_name)
        quantize_(raw_model, config=mx_cfg, filter_fn=_linear_filter)
        return cfg_name

    from torchao.float8 import Float8LinearConfig, convert_to_float8_training

    fp8_cfg = Float8LinearConfig.from_recipe_name(recipe)
    convert_to_float8_training(raw_model, config=fp8_cfg, module_filter_fn=_linear_filter)
    return recipe


def _build_persistent_runtime(
    args: argparse.Namespace,
    init_ckpt_path: pathlib.Path,
    local_latest: pathlib.Path,
    device: torch.device,
) -> dict[str, Any]:
    """Initialize model, FP8/MXFP8, NorMuon optimizer, compiled graph, and datasets ONCE."""
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    cfg_kwargs: dict[str, Any] = {"max_seq_len": args.seq_len, "num_loops": 1}
    if args.tokenizer and pathlib.Path(args.tokenizer).exists():
        from tokenizers import Tokenizer

        _tok = Tokenizer.from_file(args.tokenizer)
        cfg_kwargs["vocab_size"] = _tok.get_vocab_size()
        eos_id = _tok.token_to_id("<eos>")
        if eos_id is not None:
            cfg_kwargs["eos_token_id"] = eos_id

    init_obj = torch.load(init_ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(init_obj, dict) and isinstance(init_obj.get("config"), dict):
        cfg = MeiiieConfig(**(init_obj["config"] | cfg_kwargs))
    else:
        cfg = get_preset(args.preset, **cfg_kwargs)

    raw_model = MeiiieV2(cfg).to(device)
    raw_model.checkpoint_blocks = bool(args.checkpoint_blocks)
    raw_model.checkpoint_every = max(1, int(args.checkpoint_every))
    if args.fused_ce == "liger" and device.type == "cuda":
        raw_model.use_liger_ce = True
    if args.triton_canon and device.type == "cuda":
        raw_model.use_triton_canon = True

    raw_model.load_state_dict(_extract_model_sd(init_obj))
    del init_obj

    applied_quant = "none"
    if args.fp8 != "none" and device.type == "cuda":
        applied_quant = _apply_quant_training(raw_model, args.fp8)

    opt = build_optimizer(raw_model, use_normuon=True, muon_lr=args.muon_lr, adam_lr=args.adam_lr)
    saved_train_cursor: int | None = None
    saved_anneal_cursor: int | None = None
    ema_state: dict[str, torch.Tensor] | None = None
    ema_updates = 0
    if local_latest.exists():
        try:
            prev_local = torch.load(local_latest, map_location="cpu", weights_only=False)
            if isinstance(prev_local, dict):
                if prev_local.get("optimizer") is not None:
                    opt.load_state_dict(prev_local["optimizer"])
                    print(
                        f"[muloco-{args.worker_id}] Warm-started inner NorMuon optimizer state from {local_latest.name}",
                        flush=True,
                    )
                if prev_local.get("worker_rank") == args.worker_rank:
                    if prev_local.get("train_cursor") is not None:
                        saved_train_cursor = int(prev_local["train_cursor"])
                    if prev_local.get("anneal_cursor") is not None:
                        saved_anneal_cursor = int(prev_local["anneal_cursor"])
                if isinstance(prev_local.get("ema_state"), dict):
                    ema_state = {
                        k: v.to(device=device, dtype=torch.float32) if v.is_floating_point() else v.to(device=device)
                        for k, v in prev_local["ema_state"].items()
                    }
                    ema_updates = int(prev_local.get("ema_updates", 0))
            del prev_local
        except Exception as exc:
            print(f"[muloco-{args.worker_id}] Starting fresh inner NorMuon state ({exc})", flush=True)

    run_module: torch.nn.Module = raw_model
    if args.compile and device.type == "cuda":
        if args.compile_mode in {"max-autotune", "max-autotune-no-cudagraphs"}:
            try:
                import torch._inductor.config as inductor_cfg

                inductor_cfg.epilogue_fusion = True
                inductor_cfg.aggressive_fusion = True
            except Exception:
                pass
        print(
            f"[muloco-{args.worker_id}] Compiling persistent graph ONCE (mode={args.compile_mode!r}, fp8={applied_quant}, ce={args.fused_ce}, triton_canon={args.triton_canon})...",
            flush=True,
        )
        run_module = torch.compile(raw_model, mode=args.compile_mode, dynamic=False)

    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    use_fp16 = device.type == "cuda" and not use_bf16
    scaler = torch.amp.GradScaler("cuda", init_scale=4096.0, enabled=use_fp16)
    amp_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16 if use_bf16 else torch.float16)
        if device.type == "cuda"
        else contextlib.nullcontext()
    )

    train_ds = MemmapPackedDataset(args.train_bin, seq_len=args.seq_len, dtype="uint16")
    anneal_ds = MemmapPackedDataset(args.anneal_bin, seq_len=args.seq_len, dtype="uint16") if args.anneal_bin else None
    eval_ds = MemmapPackedDataset(args.eval_bin, seq_len=args.seq_len, dtype="uint16") if args.eval_bin else None
    prefetch_stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None

    tokens_per_step = args.micro_batch * args.grad_accum * args.seq_len
    print(
        f"[muloco-{args.worker_id}] Persistent runtime ready | {args.preset} ({raw_model.count_parameters()['total']/1e6:.2f}M) "
        f"| mb={args.micro_batch} ga={args.grad_accum} ({tokens_per_step:,} tok/step) | fp8={applied_quant} | ce={args.fused_ce}",
        flush=True,
    )
    return {
        "cfg": cfg,
        "raw_model": raw_model,
        "model": run_module,
        "opt": opt,
        "use_fp16": use_fp16,
        "scaler": scaler,
        "amp_ctx": amp_ctx,
        "train_ds": train_ds,
        "anneal_ds": anneal_ds,
        "eval_ds": eval_ds,
        "prefetch_stream": prefetch_stream,
        "tokens_per_step": tokens_per_step,
        "saved_train_cursor": saved_train_cursor,
        "saved_anneal_cursor": saved_anneal_cursor,
        "ema_state": ema_state,
        "ema_updates": ema_updates,
    }


def _train_inner_round(
    rt: dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
    *,
    global_step: int,
    train_cursor: int,
    anneal_cursor: int,
    local_steps: int,
    cur_round: int = 0,
    active_workers_est: int = 1,
    heartbeat_fn: Any = None,
) -> tuple[int, int, float, int]:
    """Run H inner NorMuon steps in-process on the live compiled model."""
    raw_model: MeiiieV2 = rt["raw_model"]
    model: torch.nn.Module = rt["model"]
    opt = rt["opt"]
    use_fp16: bool = rt["use_fp16"]
    scaler = rt["scaler"]
    amp_ctx = rt["amp_ctx"]
    train_ds: MemmapPackedDataset = rt["train_ds"]
    anneal_ds: MemmapPackedDataset | None = rt["anneal_ds"]
    prefetch_stream = rt["prefetch_stream"]
    tokens_per_step: int = rt["tokens_per_step"]
    cursor_step = max(1, int(getattr(args, "data_shards", 1)))
    k_est = max(1, int(active_workers_est))

    raw_model.train()
    decay_start = max(args.warmup_steps, args.max_steps - args.decay_steps)
    early_mix_start = int(args.early_anneal_start_step) if args.early_anneal_start_step > 0 else args.max_steps
    skipped_steps = 0
    nan_streak = 0
    t0 = time.perf_counter()
    last_log_t = t0
    last_hb_t = t0
    last_log_i = 0
    last_ce = 0.0

    def _fetch(step_idx: int, micro_idx: int, in_decay: bool) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal train_cursor, anneal_cursor
        use_anneal_batch = False
        if anneal_ds is not None:
            if in_decay:
                # 75% Diamond Anneal + 25% Stage 2 Main during final WSD cooldown
                decay_micro = (step_idx - decay_start) * args.grad_accum + micro_idx
                use_anneal_batch = (decay_micro % 4) != 0
            elif step_idx >= early_mix_start:
                # Optional 25% early Diamond mix before cooldown
                mix_micro = (step_idx - early_mix_start) * args.grad_accum + micro_idx
                use_anneal_batch = (mix_micro % 4) == 0
        if use_anneal_batch and anneal_ds is not None:
            idx = anneal_cursor
            anneal_cursor += cursor_step
            active_ds = anneal_ds
        else:
            idx = train_cursor
            train_cursor += cursor_step
            active_ds = train_ds
        return active_ds.sample_batch(idx, args.micro_batch, device)

    for local_i in range(local_steps):
        # Smooth WSD decay step progression across K concurrent workers (avoids K-fold cliff drops between rounds).
        step_span = k_est if (global_step >= decay_start) else 1
        step = min(global_step + local_i * step_span, args.max_steps - 1)
        mult = wsd_lr_multiplier(step, args.max_steps, args.warmup_steps, args.decay_steps, min_lr_ratio=0.0)
        opt.set_lr_multiplier(mult)
        opt.zero_grad(set_to_none=True)
        acc_ce_t = torch.zeros((), device=device, dtype=torch.float32)
        acc_loss_t = torch.zeros((), device=device, dtype=torch.float32)
        in_decay = step >= decay_start

        if prefetch_stream is not None:
            with torch.cuda.stream(prefetch_stream):
                next_batch = _fetch(step, 0, in_decay)
        else:
            next_batch = _fetch(step, 0, in_decay)

        for micro in range(args.grad_accum):
            if prefetch_stream is not None:
                torch.cuda.current_stream(device).wait_stream(prefetch_stream)
            x, y = next_batch
            if prefetch_stream is not None:
                x.record_stream(torch.cuda.current_stream(device))
                y.record_stream(torch.cuda.current_stream(device))
            if micro + 1 < args.grad_accum:
                if prefetch_stream is not None:
                    with torch.cuda.stream(prefetch_stream):
                        next_batch = _fetch(step, micro + 1, in_decay)
                else:
                    next_batch = _fetch(step, micro + 1, in_decay)

            with amp_ctx:
                out = model(
                    x,
                    y,
                    respect_doc_boundaries=False,
                    ignore_index_present=False,
                    return_logits=False,
                    chunk_tokens=args.ce_chunk_tokens,
                )
                loss = out["loss"] / args.grad_accum
            if use_fp16:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            acc_ce_t = acc_ce_t + out["ce_loss"].detach().float() / args.grad_accum
            acc_loss_t = acc_loss_t + out["loss"].detach().float() / args.grad_accum

        if use_fp16:
            stepped = safe_fp16_step(opt, raw_model, scaler, max_grad_norm=1.0)
        else:
            stepped = safe_step(opt, raw_model, max_grad_norm=1.0, loss_tensor=acc_loss_t)

        if not stepped:
            skipped_steps += 1
            nan_streak += 1
            if nan_streak >= 3:
                raise RuntimeError(f"Aborting: {nan_streak} consecutive non-finite steps at local_i={local_i}")
            continue
        nan_streak = 0

        # Solo K==1 inner Cooldown EMA; for K>1, Coordinator updates EMA on outer-merged FP32 weights after merge.
        if args.is_coordinator and k_est == 1 and args.ema_decay > 0.0 and in_decay:
            rt["ema_state"] = update_ema_state_fp32(rt["ema_state"], raw_model.state_dict(), args.ema_decay)
            rt["ema_updates"] = int(rt.get("ema_updates", 0)) + 1

        done = local_i + 1
        now_hb = time.perf_counter()
        if heartbeat_fn is not None and (done % 10 == 0 or done == local_steps or (now_hb - last_hb_t) >= 60.0):
            heartbeat_fn(round_idx=cur_round, inner_step=done, local_steps=local_steps, status="training")
            last_hb_t = now_hb
        if done == 1 or done % args.log_interval == 0 or done == local_steps:
            now = time.perf_counter()
            last_ce = float(acc_ce_t.item())
            avg_tps = (done * tokens_per_step) / max(now - t0, 1e-6)
            win_steps = done - last_log_i
            inst_tps = (win_steps * tokens_per_step) / max(now - last_log_t, 1e-6) if win_steps > 0 else avg_tps
            last_log_t = now
            last_log_i = done
            print(
                f"[muloco-{args.worker_id}] inner {done}/{local_steps} (gstep~{global_step + done * step_span}/{args.max_steps}) "
                f"| ce={last_ce:.4f} | lr_mult={mult:.4f} | anneal={int(in_decay)} | skip={skipped_steps} "
                f"| inst={inst_tps:,.0f} tok/s | avg={avg_tps:,.0f} tok/s | elapsed={(now - t0)/60:.1f}m",
                flush=True,
            )

    return train_cursor, anneal_cursor, last_ce, skipped_steps


def run_muloco_loop(args: argparse.Namespace) -> None:
    work_dir = pathlib.Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    delta_dir = work_dir / "deltas"
    delta_dir.mkdir(parents=True, exist_ok=True)
    local_run_dir = work_dir / f"worker_{args.worker_id}"
    local_run_dir.mkdir(parents=True, exist_ok=True)
    local_latest = local_run_dir / "latest.pt"
    rclone_bin = shutil.which("rclone") or "rclone"
    remote_muloco = args.muloco_drive_dir.rstrip("/")
    remote_ckpt = args.ckpt_drive_dir.rstrip("/")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_all(args.seed + args.worker_rank * 997)

    t_start = time.perf_counter()
    max_wall_sec = args.max_wall_hours * 3600.0 if args.max_wall_hours > 0 else float("inf")
    args.r2_token = resolve_secret_token(args.r2_token, args.r2_token_file, "MEIIIE_R2_TOKEN")
    use_r2 = bool(args.r2_url)
    use_coord_hub = bool((not use_r2) and args.is_coordinator and args.hub_port > 0)
    use_peer_hub = bool((not use_r2) and (not args.is_coordinator) and args.hub_url)
    hub_server: ThreadingHTTPServer | None = None
    if use_coord_hub:
        hub_server = start_muloco_http_hub(work_dir, delta_dir, args.hub_port, args.hub_token)
        print(f"[muloco-coord] Embedded HTTP MuLoCo Hub listening on 127.0.0.1:{args.hub_port}", flush=True)
    elif use_r2:
        print(
            f"[muloco-{args.worker_id}] Using Cloudflare R2 Edge Transport ({args.r2_url}) "
            f"| elastic={args.elastic_roster} | delta={args.delta_compression} | shards={args.data_shards}",
            flush=True,
        )

    hb_key = f"hb_{args.worker_id}.json"

    def _emit_heartbeat(*, round_idx: int, inner_step: int, local_steps: int, status: str) -> None:
        if not use_r2:
            return
        r2_put_json(
            args.r2_url,
            args.r2_token,
            hb_key,
            {
                "worker_id": args.worker_id,
                "worker_rank": int(args.worker_rank),
                "is_coordinator": bool(args.is_coordinator),
                "round": int(round_idx),
                "inner_step": int(inner_step),
                "local_steps": int(local_steps),
                "status": status,
                "ts": time.time(),
            },
        )

    if args.is_coordinator and args.seed_ckpt:
        existing = (
            _hub_list(args.r2_url, args.r2_token)
            if use_r2
            else (
                [p.name for p in work_dir.glob("round_*_global.pt")]
                if use_coord_hub
                else _rclone_ls(rclone_bin, args.rclone_conf, remote_muloco)
            )
        )
        if find_latest_global_round(existing) is None:
            seed_p = pathlib.Path(args.seed_ckpt)
            r0_local = work_dir / "round_0000_global.pt"
            if seed_p != r0_local:
                shutil.copy2(seed_p, r0_local)
            if use_r2:
                print(f"[muloco-{args.worker_id}] Seeding round_0000_global.pt -> R2", flush=True)
                r2_upload_multipart(args.r2_url, args.r2_token, r0_local, "round_0000_global.pt")
            elif not use_coord_hub:
                print(f"[muloco-{args.worker_id}] Seeding round_0000_global.pt -> {remote_muloco}", flush=True)
                _run(_rclone_upload_cmd(rclone_bin, args.rclone_conf, str(r0_local), f"{remote_muloco}/round_0000_global.pt"))

    if args.is_coordinator and use_r2:
        metrics_local = work_dir / "muloco_metrics.jsonl"
        if sync_metrics_history_from_r2(args.r2_url, args.r2_token, metrics_local):
            n_lines = len(metrics_local.read_text(encoding="utf-8").splitlines())
            print(
                f"[muloco-{args.worker_id}] Restored {n_lines} historical rounds from R2 muloco_metrics.jsonl (failover-safe)",
                flush=True,
            )
        outer_local = work_dir / "outer_momentum.pt"
        if not outer_local.exists():
            hm_size, _ = r2_head_object(args.r2_url, args.r2_token, "outer_momentum_handoff.pt")
            if hm_size and hm_size > 0:
                try:
                    t_hm = time.perf_counter()
                    r2_download_parallel(args.r2_url, args.r2_token, "outer_momentum_handoff.pt", outer_local, workers=4)
                    r2_delete_key(args.r2_url, args.r2_token, "outer_momentum_handoff.pt")
                    print(
                        f"[muloco-{args.worker_id}] Restored outer_momentum.pt handoff from R2 ({hm_size/1e6:.1f} MB in {time.perf_counter()-t_hm:.1f}s)",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"[muloco-{args.worker_id}] Skipping outer momentum handoff pull ({exc})", flush=True)

    rt: dict[str, Any] | None = None
    async_mirror_proc: subprocess.Popen | None = None
    rounds_done = 0
    cur_round = args.start_round
    live_synced_round: int | None = None
    master_sd: dict[str, torch.Tensor] | None = None
    active_train_cursor: int | None = None
    active_anneal_cursor: int | None = None
    last_global_step = 0
    last_merged_k = 0

    def _save_local_worker_state(step_num: int) -> None:
        if rt is None:
            return
        ema_st = rt.get("ema_state")
        _atomic_torch_save(
            {
                "step": int(step_num),
                "round": int(cur_round),
                "worker_rank": int(args.worker_rank),
                "train_cursor": int(active_train_cursor or 0),
                "anneal_cursor": int(active_anneal_cursor or 0),
                "model": {k: v.detach().cpu() for k, v in rt["raw_model"].state_dict().items()},
                "optimizer": rt["opt"].state_dict(),
                "ema_updates": int(rt.get("ema_updates", 0)),
                "ema_state": (
                    {k: v.detach().cpu() for k, v in ema_st.items()} if isinstance(ema_st, dict) else None
                ),
                "config": rt["cfg"].to_dict(),
            },
            local_latest,
        )

    while True:
        if args.max_rounds > 0 and rounds_done >= args.max_rounds:
            print(f"[muloco-{args.worker_id}] Completed requested max_rounds={args.max_rounds}. Exiting cleanly.", flush=True)
            break
        if (time.perf_counter() - t_start) >= max_wall_sec:
            print(f"[muloco-{args.worker_id}] Reached max_wall_hours={args.max_wall_hours}h. Exiting cleanly.", flush=True)
            break

        # 1. Discover / pull compact global checkpoint for this round
        wait_start = time.perf_counter()
        while True:
            if use_r2:
                files = _hub_list(args.r2_url, args.r2_token)
            elif use_coord_hub:
                files = [p.name for p in work_dir.glob("round_*_global.pt")]
            elif use_peer_hub:
                files = _hub_list(args.hub_url, args.hub_token)
            else:
                files = _rclone_ls(rclone_bin, args.rclone_conf, remote_muloco)
            latest_r = find_latest_global_round(files)
            if cur_round < 0:
                if latest_r is not None:
                    cur_round = latest_r
                    break
            elif latest_r is not None and latest_r >= cur_round:
                if latest_r > cur_round:
                    print(f"[muloco-{args.worker_id}] Fast-forwarding from round {cur_round} -> {latest_r}", flush=True)
                    cur_round = latest_r
                break
            if (time.perf_counter() - wait_start) > 3600:
                raise TimeoutError(f"Timed out waiting for round_{cur_round:04d}_global.pt")
            time.sleep(5 if (use_r2 or use_coord_hub or use_peer_hub) else 10)

        global_name = f"round_{cur_round:04d}_global.pt"
        global_local = work_dir / global_name
        if not global_local.exists():
            t_dl = time.perf_counter()
            if use_r2:
                print(f"[muloco-{args.worker_id}] Pulling {global_name} from Cloudflare R2 (parallel)...", flush=True)
                r2_download_parallel(args.r2_url, args.r2_token, global_name, global_local, workers=4)
            elif use_peer_hub:
                print(f"[muloco-{args.worker_id}] Pulling {global_name} from Coordinator HTTP Hub...", flush=True)
                _hub_download(args.hub_url, args.hub_token, global_name, global_local)
            else:
                print(f"[muloco-{args.worker_id}] Pulling {global_name} from Drive...", flush=True)
                _run([rclone_bin, "--config", args.rclone_conf, "copyto", f"{remote_muloco}/{global_name}", str(global_local)])
            print(
                f"[muloco-{args.worker_id}] Pulled {global_name} ({global_local.stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t_dl:.1f}s",
                flush=True,
            )

        # 2. Initialize compiled runtime ONCE; preserve live FP32 master weights without BF16 round-trip truncation!
        if rt is None:
            rt = _build_persistent_runtime(args, global_local, local_latest, device)

        base_obj = torch.load(global_local, map_location="cpu", weights_only=False)
        global_step = int(base_obj.get("step", 0))
        last_global_step = global_step

        if global_step >= args.max_steps:
            print(f"[muloco-{args.worker_id}] Reached target max_steps={args.max_steps:,} (global_step={global_step:,}). Done!", flush=True)
            del base_obj
            break

        if live_synced_round == cur_round and master_sd is not None:
            # Coordinator ALREADY holds exact FP32 master weights in VRAM & CPU RAM -> zero BF16 truncation!
            base_sd = master_sd
            copied = 0
        else:
            disk_sd = _extract_model_sd(base_obj)
            copied = load_weights_inplace(rt["raw_model"], disk_sd)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            base_sd = {
                k: (v.detach().float().cpu() if v.is_floating_point() else v.detach().cpu())
                for k, v in rt["raw_model"].state_dict().items()
            }
            master_sd = base_sd
            live_synced_round = cur_round

        # Monotonic per-worker disjoint cursors (zero-collision 8-slot interleaved sharding across elastic GPUs)
        n_shards = max(1, int(args.data_shards))
        if active_train_cursor is None:
            if rt.get("saved_train_cursor") is not None:
                active_train_cursor = align_interleaved_cursor(int(rt["saved_train_cursor"]), args.worker_rank, n_shards)
            else:
                train_stride = max(1, rt["train_ds"].num_blocks // max(1, args.micro_batch * max(8, n_shards)))
                active_train_cursor = compute_disjoint_cursor(
                    args.base_cursor,
                    args.worker_rank,
                    cur_round,
                    args.local_steps,
                    args.grad_accum,
                    stride=train_stride,
                    data_shards=n_shards,
                )
        if active_anneal_cursor is None:
            if rt.get("saved_anneal_cursor") is not None:
                active_anneal_cursor = align_interleaved_cursor(int(rt["saved_anneal_cursor"]), args.worker_rank, n_shards)
            else:
                anneal_blocks = rt["anneal_ds"].num_blocks if rt["anneal_ds"] is not None else 2_000_000
                anneal_stride = max(1, anneal_blocks // max(1, args.micro_batch * max(8, n_shards)))
                active_anneal_cursor = (
                    align_interleaved_cursor(int(args.worker_rank), args.worker_rank, n_shards)
                    if n_shards > 1
                    else int(args.worker_rank * anneal_stride)
                )

        decay_start = max(args.warmup_steps, args.max_steps - args.decay_steps)
        in_decay_round = global_step >= decay_start
        base_h = min(int(args.local_steps), int(args.decay_local_steps)) if (in_decay_round and args.decay_local_steps > 0) else int(args.local_steps)
        round_steps = min(base_h, max(1, int(args.max_steps) - global_step))
        elastic_k = max(1, int(args.expected_workers))
        if use_r2 and args.elastic_roster:
            hbs_now = r2_fetch_heartbeats(args.r2_url, args.r2_token)
            elastic_k, _ = compute_elastic_quorum(
                hbs_now,
                cur_round,
                set(),
                time.time(),
                stale_sec=float(args.heartbeat_stale_sec),
                min_workers=max(1, int(args.expected_workers)),
                self_worker_id=args.worker_id,
            )
        active_k_est = resolve_active_workers_estimate(
            base_obj,
            last_merged_k=last_merged_k,
            elastic_k=elastic_k,
            expected_workers=args.expected_workers,
        )
        _emit_heartbeat(round_idx=cur_round, inner_step=0, local_steps=round_steps, status="training")
        print(
            f"[muloco-{args.worker_id}] Round {cur_round} START (persistent FP32-master, 0 recompile after R0) "
            f"| global_step={global_step:,}/{args.max_steps:,} | H={round_steps} | K_est={active_k_est} "
            f"| cursor={active_train_cursor:,} (mod {n_shards}={active_train_cursor % n_shards}) | synced={copied}",
            flush=True,
        )

        # 3. Train round_steps inner NorMuon steps directly in-process
        t_r = time.perf_counter()
        final_train_cursor, final_anneal_cursor, _last_ce, _skips = _train_inner_round(
            rt,
            args,
            device,
            global_step=global_step,
            train_cursor=active_train_cursor,
            anneal_cursor=active_anneal_cursor,
            local_steps=round_steps,
            cur_round=cur_round,
            active_workers_est=active_k_est,
            heartbeat_fn=_emit_heartbeat,
        )
        active_train_cursor = final_train_cursor
        active_anneal_cursor = final_anneal_cursor
        print(
            f"[muloco-{args.worker_id}] Round {cur_round} INNER DONE in {(time.perf_counter()-t_r)/60:.1f}m",
            flush=True,
        )

        # 4. Compute compact delta IN MEMORY (INT8 per-row 2D + FP32 1D, or BF16) and push via R2 / HTTP Hub / Drive
        t_sync = time.perf_counter()
        _emit_heartbeat(round_idx=cur_round, inner_step=round_steps, local_steps=round_steps, status="uploading")
        worker_sd_fp32 = {
            k: (v.detach().float().cpu() if v.is_floating_point() else v.detach().cpu())
            for k, v in rt["raw_model"].state_dict().items()
        }
        my_delta = compute_weight_delta(base_sd, worker_sd_fp32)
        round_tag = f"round_{cur_round:04d}"
        my_delta_path = delta_dir / f"{round_tag}_delta_{args.worker_id}.pt"
        use_int8_delta = args.delta_compression == "int8"
        transport_delta: dict[str, Any] = pack_int8_delta(my_delta) if use_int8_delta else my_delta
        _atomic_torch_save(
            {
                "round": cur_round,
                "worker_id": args.worker_id,
                "local_steps": int(round_steps),
                "delta_format": "int8_rowwise" if use_int8_delta else "bf16",
                "delta": transport_delta,
            },
            my_delta_path,
        )
        del transport_delta
        print(
            f"[muloco-{args.worker_id}] Saved delta {my_delta_path.name} ({my_delta_path.stat().st_size/1e6:.1f} MB, "
            f"fmt={'int8' if use_int8_delta else 'bf16'}, H={round_steps})",
            flush=True,
        )
        if use_r2:
            if not args.is_coordinator:
                r2_upload_multipart(args.r2_url, args.r2_token, my_delta_path, my_delta_path.name)
                print(
                    f"[muloco-{args.worker_id}] Pushed {my_delta_path.name} to Cloudflare R2 in {time.perf_counter()-t_sync:.1f}s",
                    flush=True,
                )
        elif use_peer_hub:
            _hub_upload_delta(args.hub_url, args.hub_token, my_delta_path, my_delta_path.name)
            print(
                f"[muloco-{args.worker_id}] Pushed {my_delta_path.name} to HTTP Hub in {time.perf_counter()-t_sync:.1f}s",
                flush=True,
            )
        elif not use_coord_hub:
            _run(_rclone_upload_cmd(rclone_bin, args.rclone_conf, str(my_delta_path), f"{remote_muloco}/{my_delta_path.name}"))
            print(
                f"[muloco-{args.worker_id}] Uploaded {my_delta_path.name} in {time.perf_counter()-t_sync:.1f}s",
                flush=True,
            )

        # 5. Coordinator merges valid finite deltas in FP32, publishes global checkpoint FIRST (overlap I/O), then evaluates
        next_round = cur_round + 1
        if args.is_coordinator:
            _emit_heartbeat(round_idx=cur_round, inner_step=round_steps, local_steps=round_steps, status="merging")
            q_start = time.perf_counter()
            prefix = f"{round_tag}_delta_"
            delta_id_re = re.compile(rf"^{re.escape(prefix)}([A-Za-z0-9_-]+)\.pt$")
            expected_float_keys = {k for k, v in base_sd.items() if v.is_floating_point()}
            deltas: list[dict[str, torch.Tensor]] = []
            delta_steps: list[int] = []
            accepted_files: list[str] = []
            rejected_files: list[str] = []

            with ThreadPoolExecutor(max_workers=4) as prefetch_ex:
                prefetch_futs: dict[str, Any] = {}
                while True:
                    if use_r2:
                        r2_files = _hub_list(args.r2_url, args.r2_token)
                        files = sorted(set(r2_files) | {my_delta_path.name})
                    elif use_coord_hub:
                        r2_files = []
                        files = [p.name for p in delta_dir.glob(f"{prefix}*.pt")]
                    else:
                        r2_files = []
                        files = _rclone_ls(rclone_bin, args.rclone_conf, remote_muloco)
                    found_deltas = sorted(f for f in files if f.startswith(prefix) and f.endswith(".pt"))
                    # Overlap I/O: start downloading each remote delta immediately as it lands on R2 during quorum wait
                    if use_r2:
                        for fname in found_deltas:
                            if fname != my_delta_path.name and fname not in prefetch_futs:
                                lp = delta_dir / fname
                                if not lp.exists():
                                    prefetch_futs[fname] = prefetch_ex.submit(
                                        r2_download_parallel,
                                        args.r2_url,
                                        args.r2_token,
                                        fname,
                                        lp,
                                        workers=2,
                                    )
                    found_wids = {
                        m.group(1)
                        for f in found_deltas
                        if (m := delta_id_re.match(f)) is not None
                    }
                    target_quorum = int(args.expected_workers)
                    active_roster: list[str] = sorted(found_wids)
                    if use_r2 and args.elastic_roster:
                        hbs = r2_fetch_heartbeats(args.r2_url, args.r2_token, files=r2_files)
                        target_quorum, active_roster = compute_elastic_quorum(
                            hbs,
                            cur_round,
                            found_wids,
                            time.time(),
                            stale_sec=float(args.heartbeat_stale_sec),
                            min_workers=max(1, int(args.expected_workers)),
                            self_worker_id=args.worker_id,
                        )
                    if len(found_deltas) >= target_quorum:
                        print(
                            f"[muloco-coord] Round {cur_round} quorum met ({len(found_deltas)}/{target_quorum}, roster={active_roster}): {found_deltas}",
                            flush=True,
                        )
                        break
                    if (time.perf_counter() - q_start) >= args.quorum_wait_sec and len(found_deltas) >= 1:
                        print(
                            f"[muloco-coord] Round {cur_round} quorum timeout ({args.quorum_wait_sec}s, target={target_quorum}, roster={active_roster}), "
                            f"proceeding fault-tolerantly with {len(found_deltas)} delta(s): {found_deltas}",
                            flush=True,
                        )
                        break
                    time.sleep(3 if (use_r2 or use_coord_hub) else 10)

                t_quorum_done = time.perf_counter()
                for fname in found_deltas:
                    lp = delta_dir / fname
                    if fname == my_delta_path.name:
                        ok, reason = validate_delta_finite(my_delta, expected_float_keys)
                        if ok:
                            deltas.append(my_delta)
                            delta_steps.append(int(round_steps))
                            accepted_files.append(fname)
                        else:
                            rejected_files.append(f"{fname}:{reason}")
                            print(f"[muloco-coord] QUARANTINED local delta {fname}: {reason}", flush=True)
                        continue
                    try:
                        fut = prefetch_futs.get(fname)
                        if fut is not None:
                            fut.result()
                        elif not lp.exists():
                            if use_r2:
                                r2_download_parallel(args.r2_url, args.r2_token, fname, lp, workers=2)
                            else:
                                _run([rclone_bin, "--config", args.rclone_conf, "copyto", f"{remote_muloco}/{fname}", str(lp)])
                        d_obj = torch.load(lp, map_location="cpu", weights_only=False)
                        unpacked = unpack_delta(d_obj)
                        ok, reason = validate_delta_finite(unpacked, expected_float_keys)
                        if not ok:
                            rejected_files.append(f"{fname}:{reason}")
                            print(f"[muloco-coord] QUARANTINED remote delta {fname}: {reason}", flush=True)
                        else:
                            deltas.append(unpacked)
                            delta_steps.append(int(d_obj.get("local_steps", args.local_steps)))
                            accepted_files.append(fname)
                        del d_obj
                    except Exception as exc:
                        rejected_files.append(f"{fname}:{exc}")
                        print(f"[muloco-coord] QUARANTINED unreadable remote delta {fname}: {exc}", flush=True)
                    finally:
                        # Immediately reclaim R2 space for remote deltas BEFORE uploading next global (<10 GB Free Tier safety at 5-6 GPUs!)
                        if use_r2 and fname != my_delta_path.name:
                            r2_delete_key(args.r2_url, args.r2_token, fname)

            t_dl_done = time.perf_counter()
            if not deltas:
                raise RuntimeError(f"Round {cur_round} had zero valid finite deltas (rejected={rejected_files})")

            outer_buf_path = work_dir / "outer_momentum.pt"
            if len(deltas) == 1 and accepted_files[0] == my_delta_path.name:
                # Solo GPU fast-path: keep EXACT live FP32 weights in VRAM & master_sd (0 BF16 truncation, 0 Outer Nesterov overshoot!)
                next_sd_fp32 = worker_sd_fp32
                del deltas
            elif len(deltas) == 1:
                d0 = deltas[0]
                next_sd_fp32 = {
                    k: (
                        (base_t.detach().float().cpu() - d0[k].detach().float().cpu())
                        if (base_t.is_floating_point() and k in d0)
                        else base_t.detach().clone().cpu()
                    )
                    for k, base_t in base_sd.items()
                }
                load_weights_inplace(rt["raw_model"], next_sd_fp32)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                del deltas
            else:
                outer_buf = load_outer_momentum_state(outer_buf_path, current_round=cur_round)
                next_sd_fp32, next_buf = apply_outer_nesterov_step(
                    base_sd,
                    deltas,
                    outer_buf,
                    outer_lr=args.outer_lr,
                    outer_momentum=args.outer_momentum,
                    fednova_step_counts=[int(s) for s in delta_steps],
                )
                save_outer_momentum_state(outer_buf_path, cur_round, next_buf)
                load_weights_inplace(rt["raw_model"], next_sd_fp32)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                del deltas, outer_buf, next_buf

            # Update persistent FP32 master reference so next round does NOT reload BF16 over FP32!
            master_sd = next_sd_fp32
            live_synced_round = next_round
            next_global_step = global_step + sum(delta_steps)
            last_global_step = next_global_step
            last_merged_k = len(accepted_files)

            # Multi-GPU Cooldown FP32 EMA on TRUE outer-merged weights during WSD decay (includes final round!)
            if args.ema_decay > 0.0 and len(accepted_files) > 1 and next_global_step >= decay_start:
                eff_round_decay = float(args.ema_decay) ** max(1, sum(delta_steps))
                rt["ema_state"] = update_ema_state_fp32(rt["ema_state"], next_sd_fp32, eff_round_decay)
                rt["ema_updates"] = int(rt.get("ema_updates", 0)) + 1
            t_merge_done = time.perf_counter()

            # Publish round_{next}_global.pt FIRST so remote workers pull immediately in parallel with Coordinator eval_ce!
            compact_sd = pack_transport_state_dict(next_sd_fp32)
            next_global = work_dir / f"round_{next_round:04d}_global.pt"
            merged_payload: dict[str, Any] = {
                "model": compact_sd,
                "config": base_obj.get("config") or rt["cfg"].to_dict(),
                "step": next_global_step,
                "train_cursor": final_train_cursor,
                "anneal_cursor": final_anneal_cursor,
                "muloco_round": cur_round,
                "muloco_workers": [pathlib.Path(f).stem for f in accepted_files],
                "last_workers_merged": len(accepted_files),
                "delta_steps": delta_steps,
            }
            _atomic_torch_save(merged_payload, next_global)
            del merged_payload

            if use_r2:
                t_up = time.perf_counter()
                r2_upload_multipart(args.r2_url, args.r2_token, next_global, next_global.name, workers=8)
                print(
                    f"[muloco-coord] Uploaded {next_global.name} ({next_global.stat().st_size/1e6:.1f} MB) -> Cloudflare R2 in {time.perf_counter()-t_up:.1f}s",
                    flush=True,
                )
                r2_globals = sorted(f for f in _hub_list(args.r2_url, args.r2_token) if re.fullmatch(r"round_\d{4}_global\.pt", f))
                keep_n = max(1, int(args.r2_keep_globals))
                for old_g in r2_globals[:-keep_n]:
                    r2_delete_key(args.r2_url, args.r2_token, old_g)
            elif not use_coord_hub:
                t_up = time.perf_counter()
                _run(_rclone_upload_cmd(rclone_bin, args.rclone_conf, str(next_global), f"{remote_muloco}/{next_global.name}"))
                print(
                    f"[muloco-coord] Uploaded {next_global.name} ({next_global.stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t_up:.1f}s",
                    flush=True,
                )
            else:
                print(
                    f"[muloco-coord] Published {next_global.name} ({next_global.stat().st_size/1e6:.1f} MB) on HTTP Hub immediately!",
                    flush=True,
                )
            t_pub_done = time.perf_counter()

            # Evaluate held-out CE directly on live FP32 raw_model while workers are already pulling next_global!
            eval_ce: float | None = None
            if rt["eval_ds"] is not None:
                eval_ce = evaluate_ce_only(rt["raw_model"], rt["eval_ds"], device, eval_batches=args.eval_batches)
            t_eval_done = time.perf_counter()

            rec: dict[str, Any] = {
                "round": cur_round,
                "next_round": next_round,
                "global_step": next_global_step,
                "global_tokens_b": round(next_global_step * rt["tokens_per_step"] / 1e9, 4),
                "eval_ce": round(eval_ce, 4) if eval_ce is not None else None,
                "workers_merged": len(accepted_files),
                "workers_rejected": len(rejected_files),
                "delta_steps": delta_steps,
                "ema_updates": int(rt.get("ema_updates", 0)),
                "sync_sec": round(t_eval_done - t_sync, 1),
                "phase_sec": {
                    "quorum": round(t_quorum_done - q_start, 1),
                    "delta_dl": round(t_dl_done - t_quorum_done, 1),
                    "merge": round(t_merge_done - t_dl_done, 1),
                    "publish": round(t_pub_done - t_merge_done, 1),
                    "eval": round(t_eval_done - t_pub_done, 1),
                },
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
            print(f"[muloco-coord] MERGED ROUND {cur_round} -> {json.dumps(rec, ensure_ascii=False)}", flush=True)
            metrics_path = work_dir / "muloco_metrics.jsonl"
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if use_r2:
                try:
                    r2_upload_multipart(args.r2_url, args.r2_token, metrics_path, "muloco_metrics.jsonl")
                except Exception as exc:
                    print(f"[muloco-coord] Warning: R2 metrics upload failed ({exc})", flush=True)

            # Final completion raw-vs-EMA selection when reaching max_steps!
            if next_global_step >= args.max_steps:
                selected = "raw"
                best_sd = compact_sd
                ema_ce: float | None = None
                if isinstance(rt.get("ema_state"), dict) and rt["eval_ds"] is not None:
                    raw_final_ce = evaluate_ce_only(rt["raw_model"], rt["eval_ds"], device, eval_batches=64)
                    raw_backup = {k: v.detach().clone() for k, v in rt["raw_model"].state_dict().items()}
                    load_weights_inplace(rt["raw_model"], rt["ema_state"])
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    ema_ce = evaluate_ce_only(rt["raw_model"], rt["eval_ds"], device, eval_batches=64)
                    print(f"[muloco-final] raw_eval_ce(64b)={raw_final_ce} vs ema_eval_ce(64b)={ema_ce}", flush=True)
                    eval_ce = raw_final_ce
                    if ema_ce <= raw_final_ce:
                        selected = "ema"
                        best_sd = pack_transport_state_dict(rt["ema_state"])
                    else:
                        load_weights_inplace(rt["raw_model"], raw_backup)
                best_p = work_dir / "best_base.pt"
                _atomic_torch_save(
                    {
                        "step": next_global_step,
                        "completed": True,
                        "selected": selected,
                        "raw_eval_ce": eval_ce,
                        "ema_eval_ce": ema_ce,
                        "model": best_sd,
                        "config": base_obj.get("config") or rt["cfg"].to_dict(),
                    },
                    best_p,
                )
                if use_r2:
                    r2_upload_multipart(args.r2_url, args.r2_token, best_p, "best_base.pt")
                print(f"[muloco-final] Saved & uploaded best_base.pt (selected={selected}, step={next_global_step:,})!", flush=True)

            # Non-blocking Drive durability mirror (never stalls GPU training even if Drive rate-limits!)
            if remote_ckpt:
                if async_mirror_proc is not None and async_mirror_proc.poll() is None:
                    pass
                elif use_r2 or use_coord_hub:
                    stage = work_dir / ".async_drive_latest.pt"
                    stage.unlink(missing_ok=True)
                    try:
                        os.link(next_global, stage)
                    except OSError:
                        shutil.copy2(next_global, stage)
                    cmd_str = (
                        f'"{rclone_bin}" --config "{args.rclone_conf}" copyto --drive-chunk-size 32M --low-level-retries 20 "{stage}" "{remote_ckpt}/latest.pt" '
                        f'&& "{rclone_bin}" --config "{args.rclone_conf}" copyto "{metrics_path}" "{remote_ckpt}/muloco_metrics.jsonl" '
                        f'; rm -f "{stage}"'
                    )
                    async_mirror_proc = subprocess.Popen(["/bin/sh", "-c", cmd_str], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                else:
                    cmd_str = (
                        f'"{rclone_bin}" --config "{args.rclone_conf}" copyto "{remote_muloco}/{next_global.name}" "{remote_ckpt}/latest.pt" '
                        f'&& "{rclone_bin}" --config "{args.rclone_conf}" copyto "{metrics_path}" "{remote_ckpt}/muloco_metrics.jsonl"'
                    )
                    async_mirror_proc = subprocess.Popen(["/bin/sh", "-c", cmd_str], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        # Prune old local checkpoints & deltas on ALL nodes (both Coordinator & workers) to prevent SSD creep
        for old in sorted(work_dir.glob("round_*_global.pt"))[:-2]:
            old.unlink(missing_ok=True)
        keep_deltas = 8 if args.is_coordinator else 2
        for old_d in sorted(delta_dir.glob("round_*_delta_*.pt"))[:-keep_deltas]:
            old_d.unlink(missing_ok=True)

        del base_obj, my_delta
        if not args.is_coordinator:
            del worker_sd_fp32
        cur_round = next_round
        rounds_done += 1

        # Periodically persist local inner NorMuon optimizer state + monotonic cursors for crash safety
        if args.local_save_every > 0 and rounds_done % args.local_save_every == 0:
            _save_local_worker_state(last_global_step)
            print(f"[muloco-{args.worker_id}] Persisted local optimizer & cursor snapshot -> {local_latest.name}", flush=True)

        if last_global_step >= args.max_steps:
            break

    # Save local inner NorMuon optimizer state cleanly on graceful exit and deregister heartbeat
    if use_r2:
        if args.is_coordinator and last_global_step < args.max_steps:
            outer_local = work_dir / "outer_momentum.pt"
            if outer_local.exists():
                try:
                    t_hm = time.perf_counter()
                    r2_upload_multipart(args.r2_url, args.r2_token, outer_local, "outer_momentum_handoff.pt", workers=8)
                    print(
                        f"[muloco-{args.worker_id}] Uploaded outer_momentum_handoff.pt ({outer_local.stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t_hm:.1f}s",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"[muloco-{args.worker_id}] Warning: outer momentum handoff upload failed ({exc})", flush=True)
        r2_delete_key(args.r2_url, args.r2_token, hb_key)
    if rt is not None:
        if async_mirror_proc is not None and async_mirror_proc.poll() is None:
            async_mirror_proc.wait()
        _save_local_worker_state(last_global_step)
        print(f"[muloco-{args.worker_id}] Saved graceful exit state -> {local_latest}", flush=True)

    if hub_server is not None:
        hub_server.shutdown()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Persistent In-Process Multi-Colab MuLoCo Worker/Coordinator")
    p.add_argument("--worker-id", required=True, help="Unique ID (e.g. w0, w1, w2)")
    p.add_argument("--worker-rank", type=int, required=True, help="0, 1, 2, 3... for disjoint data slicing")
    p.add_argument("--is-coordinator", action="store_true", default=False)
    p.add_argument("--r2-url", default="", help="Cloudflare R2 Worker URL for ultra-fast parallel multipart sync (0 rate limits, 0 egress).")
    p.add_argument("--r2-token", default="", help="Bearer auth token for Cloudflare R2 Worker (prefer --r2-token-file or MEIIIE_R2_TOKEN).")
    p.add_argument("--r2-token-file", default="", help="Path to 0600 file holding Cloudflare R2 bearer token (keeps secret out of ps aux).")
    p.add_argument("--r2-keep-globals", type=int, default=1, help="Number of recent global checkpoints retained on R2 (1 keeps 5-6 GPU peaks < 8.5 GB).")
    p.add_argument("--elastic-roster", action="store_true", default=True, help="Dynamically adjust quorum from live R2 worker heartbeats (scales K=1..8 without restart).")
    p.add_argument("--no-elastic-roster", dest="elastic_roster", action="store_false")
    p.add_argument("--heartbeat-stale-sec", type=int, default=240, help="Seconds before an unresponsive worker heartbeat auto-evicts from elastic quorum.")
    p.add_argument("--delta-compression", default="int8", choices=["int8", "bf16"], help="Pseudo-gradient transport compression (int8 cuts upload/download & R2 peak by 50%%).")
    p.add_argument("--data-shards", type=int, default=8, help="Number of zero-collision interleaved data shard slots (supports up to N concurrent GPUs).")
    p.add_argument("--hub-port", type=int, default=0, help="Coordinator embedded HTTP Hub port (e.g. 18999) for direct sync.")
    p.add_argument("--hub-url", default="", help="Peer worker Coordinator HTTP Hub URL (e.g. https://xxxx.trycloudflare.com).")
    p.add_argument("--hub-token", default="", help="Bearer auth token for Coordinator HTTP Hub.")
    p.add_argument("--expected-workers", type=int, default=2)
    p.add_argument("--quorum-wait-sec", type=int, default=480)
    p.add_argument("--seed-ckpt", default="", help="Optional local checkpoint to seed round_0000_global.pt")
    p.add_argument("--start-round", type=int, default=-1, help="-1 auto-discovers latest global round on Drive")
    p.add_argument("--max-rounds", type=int, default=0, help="0 = unlimited until max-wall-hours")
    p.add_argument("--local-steps", type=int, default=500, help="Inner NorMuon steps H per MuLoCo round (default 500)")
    p.add_argument("--decay-local-steps", type=int, default=150, help="Auto-shrunk H during WSD cooldown for finer outer syncs across 5 GPUs (0 disables).")
    p.add_argument("--outer-lr", type=float, default=0.5, help="Outer MuLoCo step size (0.5 avoids valley overshoot at 10B+).")
    p.add_argument("--outer-momentum", type=float, default=0.0, help="Outer Nesterov momentum (0.0 damped averaging prevents K-drop overshoot).")
    p.add_argument("--work-dir", default="/content/meiiie_lab/muloco_run")
    p.add_argument("--muloco-drive-dir", default="meiiie_gdrive:Meiiie_Data_Vault/muloco_1b_v4")
    p.add_argument("--ckpt-drive-dir", default="meiiie_gdrive:Meiiie_Data_Vault/checkpoints/meiiie_1b_v4")
    p.add_argument("--rclone-conf", default="/root/.config/rclone/rclone.conf")
    p.add_argument("--preset", default="meiiie-1b-v4")
    p.add_argument("--train-bin", required=True)
    p.add_argument("--anneal-bin", required=True)
    p.add_argument("--eval-bin", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--max-steps", type=int, default=95367)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--decay-steps", type=int, default=14305)
    p.add_argument("--early-anneal-start-step", type=int, default=0, help="Optional step to start 25%% early Diamond mixing before WSD decay.")
    p.add_argument("--muon-lr", type=float, default=0.008)
    p.add_argument("--adam-lr", type=float, default=3e-4)
    p.add_argument("--ce-chunk-tokens", type=int, default=16384)
    p.add_argument("--fused-ce", default="chunked", choices=["chunked", "liger"])
    p.add_argument("--fp8", default="tensorwise", choices=["none", "tensorwise", "rowwise", "mxfp8", "mxfp8_cublas"])
    p.add_argument("--compile", action="store_true", default=True)
    p.add_argument("--no-compile", dest="compile", action="store_false")
    p.add_argument("--compile-mode", default="default", choices=["default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"])
    p.add_argument("--triton-canon", action="store_true", default=False)
    p.add_argument("--checkpoint-blocks", action="store_true", default=False)
    p.add_argument("--checkpoint-every", type=int, default=1)
    p.add_argument("--ema-decay", type=float, default=0.995, help="FP32 Cooldown EMA decay active during WSD decay phase (0 disables).")
    p.add_argument("--local-save-every", type=int, default=2, help="Persist local inner NorMuon optimizer & cursors every N rounds.")
    p.add_argument("--eval-batches", type=int, default=32)
    p.add_argument("--log-interval", type=int, default=20)
    p.add_argument("--base-cursor", type=int, default=104000)
    p.add_argument("--max-wall-hours", type=float, default=22.5)
    p.add_argument("--seed", type=int, default=20261128)
    return p.parse_args()


if __name__ == "__main__":
    run_muloco_loop(parse_args())
