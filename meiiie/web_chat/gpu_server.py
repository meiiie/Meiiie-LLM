"""High-throughput Starlette SSE + Pure-White Web UI server wrapping BatchedMeiiieGPUEngine.

Serves BOTH:
  - Authenticated upstream API (/v1/health, /v1/stream) for meiiie.holilihu.online / local gateway
  - Direct public Neko Aurora pure-white web app (/, /app/*, /api/health, /api/public/models,
    /api/public/chat/stream) with zero serial queue and anonymized consented chat logging!
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
import time
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
import uvicorn

from meiiie.eval_suite_v2 import DEFAULT_TOKENIZER
from meiiie.web_chat.engine import WRITING_MODES
from meiiie.web_chat.gpu_batch_engine import BatchedMeiiieGPUEngine

AURORA_DIR = Path(__file__).resolve().parent / "aurora_app"


def _sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def create_gpu_app(
    engine: BatchedMeiiieGPUEngine,
    *,
    auth_token: str = "",
    model_id: str = "meiiie-1b-v4",
    model_name: str = "Meiiie Ngo 1.2 · A100 GPU",
    consent_log_path: Path | None = None,
    aurora_dir: Path | None = None,
) -> Starlette:
    ui_dir = aurora_dir or AURORA_DIR
    resolved_consent_log = consent_log_path or Path(
        os.environ.get("MEIIIE_CONSENT_LOG_PATH", "/content/meiiie_serve/consented_public_chats.jsonl")
    )
    consent_lock = threading.Lock()

    def _authorized(request: Request) -> bool:
        if not auth_token:
            return True
        got = (request.headers.get("x-meiiie-token") or "").strip()
        if not got:
            auth_h = (request.headers.get("authorization") or "").strip()
            if auth_h.lower().startswith("bearer "):
                got = auth_h[7:].strip()
        return got == auth_token

    def _log_consented(
        *,
        mode_id: str,
        messages: list[dict[str, str]],
        reply: str,
        prompt_tokens: int,
        completion_tokens: int,
        tokens_per_sec: float,
        stop_reason: str,
    ) -> None:
        if not reply or stop_reason == "safety_guard":
            return
        rec = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "consent_version": "v1",
            "model_id": model_id,
            "mode": mode_id,
            "backend": "a100_batched_gpu_direct",
            "messages": messages,
            "reply": reply,
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "tokens_per_sec": float(tokens_per_sec),
            "stop_reason": stop_reason,
        }
        try:
            resolved_consent_log.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(rec, ensure_ascii=False) + "\n"
            with consent_lock:
                with resolved_consent_log.open("a", encoding="utf-8") as fh:
                    fh.write(line)
        except Exception:
            pass

    async def index(_: Request) -> Response:
        idx = ui_dir / "index.html"
        if idx.exists():
            return FileResponse(idx, media_type="text/html; charset=utf-8")
        return JSONResponse({"ok": True, "model_id": model_id, "message": "Meiiie Ngo 1.2 A100 GPU Server"})

    async def icon_svg(_: Request) -> Response:
        p = ui_dir / "icon.svg"
        return FileResponse(p, media_type="image/svg+xml") if p.exists() else Response(status_code=404)

    async def manifest_json(_: Request) -> Response:
        p = ui_dir / "manifest.webmanifest"
        return FileResponse(p, media_type="application/manifest+json") if p.exists() else Response(status_code=404)

    async def api_health(_: Request) -> JSONResponse:
        snap = engine.health_snapshot()
        snap["model_id"] = model_id
        snap["model_name"] = model_name
        snap["gpu_accelerated"] = True
        snap["device"] = "a100_gpu"
        return JSONResponse(snap)

    async def api_public_models(_: Request) -> JSONResponse:
        snap = engine.health_snapshot()
        return JSONResponse(
            {
                "default_model_id": model_id,
                "gpu_accelerated": True,
                "backend_mode": "a100_gpu",
                "consent_required": True,
                "models": [
                    {
                        "id": model_id,
                        "name": "Meiiie Ngo 1.2 · Neko Core",
                        "short_name": "Meiiie Ngo 1.2",
                        "tier": "free",
                        "tier_label": "Mới nhất · 25B tok",
                        "tagline": "Mô hình thuần Việt 991M tham số huấn luyện từ đầu (25 tỷ token · SFT v14.4 Hồn Đời Việt + Zero-Init ISE), chạy trên A100 80 GB CUDA Graphs, trò chuyện tự nhiên 0 câu rập khuôn.",
                        "params_label": "991M · BF16",
                        "speed_label": "A100 GPU Batched",
                        "available": True,
                        "is_default": True,
                        "status_label": "Sẵn sàng · A100 GPU",
                        "size_mb": 2018.4,
                        "has_fact_bank": False,
                        "loaded": True,
                    }
                ],
                "modes": [
                    {
                        "id": m.id,
                        "label": m.label,
                        "short_label": m.short_label,
                        "description": m.description,
                    }
                    for m in WRITING_MODES.values()
                ],
                "queue": {
                    "active": snap["active_slots"],
                    "waiting": 0,
                    "max_queue": snap["max_slots"],
                    "mode": "batched_gpu",
                },
            }
        )

    async def _handle_stream(request: Request, *, require_auth: bool) -> Response:
        if require_auth and not _authorized(request):
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Invalid JSON"}, status_code=400)

        raw_messages = body.get("messages")
        if not isinstance(raw_messages, list) or not raw_messages:
            return JSONResponse({"error": "Missing messages"}, status_code=400)

        history: list[dict[str, str]] = []
        for item in raw_messages[-16:]:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role") or "").strip().lower()
            if role == "agent":
                role = "assistant"
            content = str(item.get("content") or "").strip()
            if role in {"user", "assistant"} and content:
                history.append({"role": role, "content": content[:8000]})
        if not history or history[-1]["role"] != "user":
            return JSONResponse({"error": "No valid user message"}, status_code=400)

        mode_id = str(body.get("mode") or "chat").strip()
        if mode_id not in WRITING_MODES:
            mode_id = "chat"
        mode_spec = WRITING_MODES[mode_id]
        req_max = body.get("max_new_tokens")
        cache_cap = max(512, int(engine.max_cache_len) - 64)
        max_new_tokens = min(
            int(req_max) if req_max is not None else mode_spec.max_new_tokens,
            cache_cap,
        )
        consent_training = bool(body.get("consent_training", False))

        async def event_stream():
            loop = asyncio.get_running_loop()
            q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
            cancel_event = threading.Event()

            def emit(ev: dict[str, Any]) -> None:
                loop.call_soon_threadsafe(q.put_nowait, ev)

            yield _sse(
                "meta",
                {
                    "model_id": model_id,
                    "model_name": model_name,
                    "mode": mode_id,
                    "backend": "a100_batched_gpu",
                },
            )

            engine.submit_stream(
                messages=history,
                mode_id=mode_id,
                max_new_tokens=max_new_tokens,
                cancel_event=cancel_event,
                emit=emit,
            )

            try:
                while True:
                    if await request.is_disconnected():
                        cancel_event.set()
                        break
                    try:
                        item = await asyncio.wait_for(q.get(), timeout=0.5)
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
                        continue
                    kind = item.get("type")
                    if kind == "_eof":
                        break
                    if kind == "delta":
                        text = item.get("text", "")
                        if text:
                            yield _sse("delta", {"text": text})
                    elif kind == "done":
                        final_reply = item.get("content", "").strip()
                        p_toks = int(item.get("prompt_tokens", 0))
                        c_toks = int(item.get("completion_tokens", 0))
                        tps = float(item.get("tokens_per_sec", 0.0))
                        stop_reason = str(item.get("stop_reason", "stop"))
                        if not require_auth and consent_training:
                            _log_consented(
                                mode_id=mode_id,
                                messages=history,
                                reply=final_reply,
                                prompt_tokens=p_toks,
                                completion_tokens=c_toks,
                                tokens_per_sec=tps,
                                stop_reason=stop_reason,
                            )
                        yield _sse(
                            "done",
                            {
                                "content": final_reply,
                                "prompt_tokens": p_toks,
                                "completion_tokens": c_toks,
                                "latency_ms": int(item.get("latency_ms", 0)),
                                "tokens_per_sec": tps,
                                "stop_reason": stop_reason,
                                "metadata": item.get("metadata") or {},
                                "model_id": model_id,
                                "model_name": model_name,
                            },
                        )
                    elif kind == "error":
                        yield _sse("error", {"error": item.get("message", "GPU generation error")})
            except asyncio.CancelledError:
                cancel_event.set()
                raise
            finally:
                cancel_event.set()

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream; charset=utf-8",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    async def api_v1_stream(request: Request) -> Response:
        return await _handle_stream(request, require_auth=True)

    async def api_public_stream(request: Request) -> Response:
        return await _handle_stream(request, require_auth=False)

    @asynccontextmanager
    async def lifespan(_: Starlette):
        engine.start()
        try:
            yield
        finally:
            engine.stop()

    routes = [
        Route("/", index, methods=["GET"]),
        Route("/app", index, methods=["GET"]),
        Route("/app/", index, methods=["GET"]),
        Route("/icon.svg", icon_svg, methods=["GET"]),
        Route("/manifest.webmanifest", manifest_json, methods=["GET"]),
        Route("/v1/health", api_health, methods=["GET"]),
        Route("/v1/stream", api_v1_stream, methods=["POST"]),
        Route("/api/health", api_health, methods=["GET"]),
        Route("/api/public/models", api_public_models, methods=["GET"]),
        Route("/api/public/chat/stream", api_public_stream, methods=["POST"]),
    ]
    if ui_dir.exists():
        routes.append(Mount("/app", app=StaticFiles(directory=str(ui_dir)), name="aurora_app"))

    return Starlette(routes=routes, lifespan=lifespan)


def main() -> None:
    p = argparse.ArgumentParser(description="Meiiie Ngo 1.2 Continuous-Batching GPU Server + Web UI")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--tokenizer", type=str, default=str(DEFAULT_TOKENIZER))
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8780)
    p.add_argument("--max-slots", type=int, default=24)
    p.add_argument("--max-cache-len", type=int, default=4096)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--compile-mode", type=str, default="reduce-overhead")
    p.add_argument("--auth-token", type=str, default=os.environ.get("MEIIIE_GPU_BACKEND_TOKEN", ""))
    p.add_argument("--warmup", action="store_true")
    args = p.parse_args()

    t0 = time.perf_counter()
    engine = BatchedMeiiieGPUEngine(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
        device="cuda",
        max_slots=args.max_slots,
        max_cache_len=args.max_cache_len,
        use_cuda_graphs=not args.no_compile,
    )
    if args.warmup:
        windows = tuple(w for w in (128, 256, 512, 1024, 2048, args.max_cache_len) if w <= args.max_cache_len)
        engine.warmup(batch_sizes=(1, 2, 4, 8, 16, 24), kv_windows=windows)
    print(f"[Meiiie GPU Server] Loaded in {time.perf_counter()-t0:.1f}s: {engine.health_snapshot()}", flush=True)
    app = create_gpu_app(engine, auth_token=args.auth_token)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info", access_log=False)


if __name__ == "__main__":
    main()
