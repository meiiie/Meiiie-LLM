"""Starlette ASGI web application for Meiiie Consumer Chat."""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
import time
from typing import Any

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from meiiie.web_chat import APP_NAME, APP_VERSION
from meiiie.web_chat.db import ChatStore, PLANS, make_auto_title, plan_to_dict
from meiiie.web_chat.engine import MeiiieChatEngine, ROOT_DIR, STARTER_PROMPTS, WRITING_MODES

STATIC_DIR = Path(__file__).resolve().parent / "static"
AURORA_DIR = Path(__file__).resolve().parent / "aurora_app"
PUBLIC_MAX_QUEUE = 64
PUBLIC_MAX_CONCURRENT = max(1, int(os.environ.get("MEIIIE_MAX_CONCURRENT", "32")))
PUBLIC_RPM_PER_IP = 30
PUBLIC_MAX_HISTORY_MSGS = 16
GPU_BACKEND_MODEL_IDS = {"meiiie-1b-v4"}


def _client_ip(request: Request) -> str:
    cf_ip = (request.headers.get("cf-connecting-ip") or "").strip()
    if cf_ip:
        return cf_ip
    xff = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
    if xff:
        return xff
    return request.client.host if request.client else "unknown"


def _sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def create_app(
    *,
    store: ChatStore | None = None,
    engine: MeiiieChatEngine | None = None,
    db_path: Path | None = None,
    votes_path: Path | None = None,
    consent_log_path: Path | None = None,
    gpu_backend_url: str | None = None,
    gpu_backend_token: str | None = None,
    default_plan: str = "free",
) -> Starlette:
    chat_store = store or ChatStore(
        db_path=db_path or (ROOT_DIR / "runs" / "meiiie_web_chat.sqlite3"),
        votes_jsonl_path=votes_path or (ROOT_DIR / "runs" / "web_chat_human_votes.jsonl"),
        default_plan=default_plan,
    )
    chat_engine = engine or MeiiieChatEngine()
    resolved_gpu_url = (
        gpu_backend_url if gpu_backend_url is not None else os.environ.get("MEIIIE_GPU_BACKEND_URL", "")
    ).strip().rstrip("/")
    resolved_gpu_token = (
        gpu_backend_token if gpu_backend_token is not None else os.environ.get("MEIIIE_GPU_BACKEND_TOKEN", "")
    ).strip()
    resolved_consent_log = consent_log_path or Path(
        os.environ.get("MEIIIE_CONSENT_LOG_PATH", str(ROOT_DIR / "runs" / "consented_public_chats.jsonl"))
    )
    consent_log_lock = threading.Lock()
    public_gen_sem = asyncio.Semaphore(PUBLIC_MAX_CONCURRENT)
    public_queue_state = {"active": 0, "waiting": 0}
    public_ip_hits: dict[str, deque[float]] = {}

    def _append_consented_chat(
        *,
        model_id: str,
        mode_id: str,
        messages: list[dict[str, str]],
        reply: str,
        prompt_tokens: int,
        completion_tokens: int,
        tokens_per_sec: float,
        backend: str,
        stop_reason: str,
    ) -> None:
        if not reply or stop_reason == "safety_guard":
            return
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "consent_version": "v1",
            "model_id": model_id,
            "mode": mode_id,
            "backend": backend,
            "messages": messages,
            "reply": reply,
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "tokens_per_sec": float(tokens_per_sec),
            "stop_reason": stop_reason,
        }
        try:
            resolved_consent_log.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(record, ensure_ascii=False) + "\n"
            with consent_log_lock:
                with resolved_consent_log.open("a", encoding="utf-8") as fh:
                    fh.write(line)
        except Exception:
            pass

    def _check_public_ip_limit(ip: str) -> tuple[bool, int]:
        now = time.monotonic()
        dq = public_ip_hits.setdefault(ip, deque())
        while dq and now - dq[0] > 60.0:
            dq.popleft()
        if len(dq) >= PUBLIC_RPM_PER_IP:
            retry_after = max(1, int(60.0 - (now - dq[0])))
            return False, retry_after
        dq.append(now)
        if len(public_ip_hits) > 4096:
            stale = [k for k, v in public_ip_hits.items() if not v or now - v[-1] > 120.0]
            for k in stale:
                public_ip_hits.pop(k, None)
        return True, 0

    async def index(_: Request) -> Response:
        target = AURORA_DIR / "index.html" if (AURORA_DIR / "index.html").exists() else STATIC_DIR / "index.html"
        return FileResponse(target, media_type="text/html; charset=utf-8")

    async def legacy_index(_: Request) -> Response:
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html; charset=utf-8")

    async def manifest(_: Request) -> Response:
        return FileResponse(STATIC_DIR / "manifest.webmanifest", media_type="application/manifest+json")

    async def icon(_: Request) -> Response:
        return FileResponse(STATIC_DIR / "icon.svg", media_type="image/svg+xml")

    async def api_health(_: Request) -> JSONResponse:
        models = chat_engine.list_models()
        return JSONResponse(
            {
                "ok": True,
                "app": APP_NAME,
                "version": APP_VERSION,
                "device": "a100_gpu" if resolved_gpu_url else str(getattr(chat_engine, "device", "cpu")),
                "gpu_accelerated": bool(resolved_gpu_url),
                "default_model_id": chat_engine.default_model_id(),
                "models_available": sum(1 for m in models if m["available"]),
                "models_loaded": [m["id"] for m in models if m.get("loaded")],
            }
        )

    async def api_bootstrap(_: Request) -> JSONResponse:
        user = chat_store.get_user()
        default_model = chat_engine.default_model_id()
        if not user["preferred_model_id"] or user["preferred_model_id"] not in chat_engine.models_by_id:
            user = chat_store.update_user(preferred_model_id=default_model)
        return JSONResponse(
            {
                "app": {"name": APP_NAME, "version": APP_VERSION},
                "user": user,
                "usage": chat_store.get_usage_snapshot(),
                "plans": [plan_to_dict(p) for p in PLANS.values()],
                "models": chat_engine.list_models(),
                "default_model_id": default_model,
                "modes": chat_engine.list_modes(),
                "starters": STARTER_PROMPTS,
                "conversations": chat_store.list_conversations(),
            }
        )

    async def api_models(_: Request) -> JSONResponse:
        return JSONResponse({"models": chat_engine.list_models(), "default_model_id": chat_engine.default_model_id()})

    async def api_update_me(request: Request) -> JSONResponse:
        body = await request.json()
        user = chat_store.update_user(
            display_name=body.get("display_name"),
            theme=body.get("theme"),
            preferred_model_id=body.get("preferred_model_id"),
            preferred_mode=body.get("preferred_mode"),
            fact_bank_enabled=body.get("fact_bank_enabled"),
        )
        return JSONResponse({"user": user, "usage": chat_store.get_usage_snapshot()})

    async def api_set_plan(request: Request) -> JSONResponse:
        body = await request.json()
        plan_id = str(body.get("plan_id", "")).strip()
        try:
            user = chat_store.set_plan(plan_id)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return JSONResponse({"user": user, "usage": chat_store.get_usage_snapshot()})

    async def api_count_tokens(request: Request) -> JSONResponse:
        body = await request.json()
        text = str(body.get("text", ""))
        tokens = chat_engine.count_tokens(text)
        return JSONResponse({"tokens": tokens, "chars": len(text)})

    async def api_list_conversations(request: Request) -> JSONResponse:
        q = request.query_params.get("q", "")
        return JSONResponse({"conversations": chat_store.list_conversations(query=q)})

    async def api_create_conversation(request: Request) -> JSONResponse:
        body = await request.json() if await request.body() else {}
        model_id = str(body.get("model_id") or chat_engine.default_model_id())
        mode = str(body.get("mode") or "chat")
        title = str(body.get("title") or "Cuộc trò chuyện mới")
        conv = chat_store.create_conversation(model_id=model_id, mode=mode, title=title)
        return JSONResponse({"conversation": conv}, status_code=201)

    async def api_get_conversation(request: Request) -> JSONResponse:
        conv_id = request.path_params["conv_id"]
        conv = chat_store.get_conversation(conv_id, include_messages=True)
        if conv is None:
            return JSONResponse({"error": "Không tìm thấy cuộc trò chuyện."}, status_code=404)
        return JSONResponse({"conversation": conv})

    async def api_patch_conversation(request: Request) -> JSONResponse:
        conv_id = request.path_params["conv_id"]
        body = await request.json()
        conv = chat_store.update_conversation(
            conv_id,
            title=body.get("title"),
            pinned=body.get("pinned"),
            model_id=body.get("model_id"),
            mode=body.get("mode"),
        )
        if conv is None:
            return JSONResponse({"error": "Không tìm thấy cuộc trò chuyện."}, status_code=404)
        return JSONResponse({"conversation": conv})

    async def api_delete_conversation(request: Request) -> JSONResponse:
        conv_id = request.path_params["conv_id"]
        deleted = chat_store.delete_conversation(conv_id)
        if not deleted:
            return JSONResponse({"error": "Không tìm thấy cuộc trò chuyện."}, status_code=404)
        return JSONResponse({"ok": True, "deleted_id": conv_id})

    async def api_export_conversation(request: Request) -> Response:
        conv_id = request.path_params["conv_id"]
        fmt = request.query_params.get("format", "md").lower()
        if fmt == "json":
            conv = chat_store.get_conversation(conv_id, include_messages=True)
            if conv is None:
                return JSONResponse({"error": "Không tìm thấy cuộc trò chuyện."}, status_code=404)
            return Response(
                content=json.dumps(conv, ensure_ascii=False, indent=2),
                media_type="application/json; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="meiiie-{conv_id}.json"'},
            )
        md = chat_store.export_markdown(conv_id)
        if md is None:
            return JSONResponse({"error": "Không tìm thấy cuộc trò chuyện."}, status_code=404)
        return PlainTextResponse(
            content=md,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="meiiie-{conv_id}.md"'},
        )

    async def api_feedback(request: Request) -> JSONResponse:
        body = await request.json()
        message_id = str(body.get("message_id", "")).strip()
        rating = str(body.get("rating", "")).strip()
        note = str(body.get("note", ""))
        try:
            res = chat_store.save_feedback(message_id=message_id, rating=rating, note=note)
        except KeyError as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return JSONResponse(res)

    async def api_chat_stream(request: Request) -> Response:
        body = await request.json()
        conv_id = str(body.get("conversation_id") or "").strip()
        prompt_text = str(body.get("message") or "").strip()
        model_id = str(body.get("model_id") or chat_engine.default_model_id()).strip()
        mode_id = str(body.get("mode") or "chat").strip()
        if mode_id not in WRITING_MODES:
            mode_id = "chat"
        regenerate_message_id = str(body.get("regenerate_message_id") or "").strip()
        edit_message_id = str(body.get("edit_message_id") or "").strip()

        user = chat_store.get_user()
        plan = PLANS[user["plan_id"]]
        fact_bank_enabled = bool(body.get("fact_bank_enabled", user["fact_bank_enabled"]))

        try:
            model_spec = chat_engine.get_model_spec(model_id)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

        if not model_spec.available:
            return JSONResponse(
                {"error": f"{model_spec.name} hiện đang chuẩn bị và chưa sẵn sàng trên máy cục bộ."},
                status_code=400,
            )

        # Estimate prompt tokens before running quota check
        est_tokens = chat_engine.count_tokens(prompt_text) if prompt_text else 32
        ok, err_msg, err_code = chat_store.check_quota_for_request(
            model_tier=model_spec.tier,
            estimated_prompt_tokens=est_tokens,
        )
        if not ok:
            return JSONResponse(
                {"error": err_msg, "code": "quota_exceeded" if err_code == 429 else "tier_locked", "usage": chat_store.get_usage_snapshot()},
                status_code=err_code,
            )

        # Resolve or create conversation
        created_new_conv = False
        if conv_id:
            conv = chat_store.get_conversation(conv_id, include_messages=True)
            if conv is None:
                return JSONResponse({"error": "Không tìm thấy cuộc trò chuyện."}, status_code=404)
        else:
            if not prompt_text:
                return JSONResponse({"error": "Vui lòng nhập nội dung muốn hỏi Meiiie."}, status_code=400)
            conv = chat_store.create_conversation(
                model_id=model_spec.id,
                mode=mode_id,
                title=make_auto_title(prompt_text),
            )
            conv["messages"] = []
            conv_id = conv["id"]
            created_new_conv = True

        # Handle Edit-and-Resend or Regenerate cleanly
        saved_user_msg = None
        if edit_message_id:
            if not prompt_text:
                return JSONResponse({"error": "Nội dung chỉnh sửa không được để trống."}, status_code=400)
            chat_store.truncate_from_message(conv_id, edit_message_id, inclusive=True)
            saved_user_msg = chat_store.add_message(
                conversation_id=conv_id,
                role="user",
                content=prompt_text,
                model_id=model_spec.id,
                mode=mode_id,
                prompt_tokens=chat_engine.count_tokens(prompt_text),
            )
        elif regenerate_message_id:
            chat_store.truncate_from_message(conv_id, regenerate_message_id, inclusive=True)
        else:
            if not prompt_text:
                return JSONResponse({"error": "Vui lòng nhập nội dung muốn hỏi Meiiie."}, status_code=400)
            saved_user_msg = chat_store.add_message(
                conversation_id=conv_id,
                role="user",
                content=prompt_text,
                model_id=model_spec.id,
                mode=mode_id,
                prompt_tokens=chat_engine.count_tokens(prompt_text),
            )

        conv_after = chat_store.get_conversation(conv_id, include_messages=True)
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in (conv_after["messages"] if conv_after else [])
            if m["role"] in {"user", "assistant"}
        ]
        if not history or history[-1]["role"] != "user":
            return JSONResponse({"error": "Không có lượt hỏi hợp lệ để Meiiie trả lời."}, status_code=400)

        # Auto-title if still default
        if not created_new_conv and conv_after and conv_after["title"] == "Cuộc trò chuyện mới":
            first_user = next((m["content"] for m in history if m["role"] == "user"), "")
            if first_user:
                chat_store.update_conversation(conv_id, title=make_auto_title(first_user))
                conv_after = chat_store.get_conversation(conv_id, include_messages=False)

        mode_spec = WRITING_MODES[mode_id]
        max_new_tokens = max(mode_spec.max_new_tokens, plan.max_output_tokens)

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        cancel_event = threading.Event()

        def worker() -> None:
            try:
                for chunk in chat_engine.stream_reply(
                    messages=history,
                    model_id=model_spec.id,
                    mode_id=mode_id,
                    max_new_tokens=max_new_tokens,
                    fact_bank_enabled=fact_bank_enabled,
                    cancel_event=cancel_event,
                ):
                    loop.call_soon_threadsafe(queue.put_nowait, chunk)
            except Exception as exc:
                loop.call_soon_threadsafe(queue.put_nowait, {"type": "error", "message": str(exc)})
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        threading.Thread(target=worker, daemon=True).start()

        async def event_stream():
            yield _sse(
                "meta",
                {
                    "conversation": chat_store.get_conversation(conv_id, include_messages=False),
                    "user_message": saved_user_msg,
                    "model_id": model_spec.id,
                    "model_name": model_spec.name,
                    "mode": mode_id,
                },
            )
            accumulated: list[str] = []
            saved_assistant = False
            try:
                while True:
                    if await request.is_disconnected():
                        cancel_event.set()
                        break
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=0.5)
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
                        continue
                    if item is None:
                        break
                    kind = item.get("type")
                    if kind == "delta":
                        text = item.get("text", "")
                        if text:
                            accumulated.append(text)
                            yield _sse("delta", {"text": text})
                    elif kind == "done":
                        final_content = item.get("content", "").strip() or "".join(accumulated).strip()
                        prompt_toks = int(item.get("prompt_tokens", 0))
                        comp_toks = int(item.get("completion_tokens", 0))
                        latency_ms = int(item.get("latency_ms", 0))
                        tps = float(item.get("tokens_per_sec", 0.0))
                        meta = item.get("metadata") or {}
                        meta["stop_reason"] = item.get("stop_reason", "stop")
                        assistant_msg = chat_store.add_message(
                            conversation_id=conv_id,
                            role="assistant",
                            content=final_content or "(Meiiie chưa có câu trả lời cho lượt này.)",
                            model_id=model_spec.id,
                            mode=mode_id,
                            prompt_tokens=prompt_toks,
                            completion_tokens=comp_toks,
                            latency_ms=latency_ms,
                            tokens_per_sec=tps,
                            metadata=meta,
                        )
                        saved_assistant = True
                        usage = chat_store.record_usage(
                            prompt_tokens=prompt_toks,
                            completion_tokens=comp_toks,
                            messages_delta=1,
                        )
                        yield _sse(
                            "done",
                            {
                                "message": assistant_msg,
                                "conversation": chat_store.get_conversation(conv_id, include_messages=False),
                                "usage": usage,
                            },
                        )
                    elif kind == "error":
                        yield _sse("error", {"error": item.get("message", "Đã xảy ra lỗi khi sinh câu trả lời.")})
            except asyncio.CancelledError:
                cancel_event.set()
                raise
            finally:
                cancel_event.set()
                if not saved_assistant and accumulated:
                    partial_text = "".join(accumulated).strip()
                    if partial_text:
                        comp_est = chat_engine.count_tokens(partial_text)
                        chat_store.add_message(
                            conversation_id=conv_id,
                            role="assistant",
                            content=partial_text,
                            model_id=model_spec.id,
                            mode=mode_id,
                            prompt_tokens=est_tokens,
                            completion_tokens=comp_est,
                            metadata={"stop_reason": "cancelled"},
                        )
                        chat_store.record_usage(prompt_tokens=est_tokens, completion_tokens=comp_est, messages_delta=1)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream; charset=utf-8",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    async def api_public_models(_: Request) -> JSONResponse:
        return JSONResponse(
            {
                "models": chat_engine.list_models(),
                "default_model_id": chat_engine.default_model_id(),
                "modes": chat_engine.list_modes(),
                "gpu_accelerated": bool(resolved_gpu_url),
                "backend_mode": "a100_gpu" if resolved_gpu_url else "local_cpu",
                "consent_required": True,
                "queue": {
                    "active": public_queue_state["active"],
                    "waiting": 0,
                    "max_queue": PUBLIC_MAX_QUEUE,
                    "mode": "batched_gpu" if resolved_gpu_url else "concurrent",
                },
            }
        )

    async def api_public_chat_stream(request: Request) -> Response:
        ip = _client_ip(request)
        allowed, retry_after = _check_public_ip_limit(ip)
        if not allowed:
            return JSONResponse(
                {
                    "error": f"Bạn đang gửi hơi nhanh, vui lòng thử lại sau {retry_after} giây nhé.",
                    "code": "rate_limited",
                    "retry_after": retry_after,
                },
                status_code=429,
            )

        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Dữ liệu yêu cầu không hợp lệ."}, status_code=400)

        raw_messages = body.get("messages")
        if not isinstance(raw_messages, list) or not raw_messages:
            return JSONResponse({"error": "Vui lòng nhập nội dung muốn hỏi Meiiie."}, status_code=400)

        history: list[dict[str, str]] = []
        for item in raw_messages[-PUBLIC_MAX_HISTORY_MSGS:]:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role") or "").strip().lower()
            if role == "agent":
                role = "assistant"
            content = str(item.get("content") or "").strip()
            if role in {"user", "assistant"} and content:
                history.append({"role": role, "content": content[:8000]})
        if not history or history[-1]["role"] != "user":
            return JSONResponse({"error": "Không có lượt hỏi hợp lệ để Meiiie trả lời."}, status_code=400)

        model_id = str(body.get("model_id") or chat_engine.default_model_id()).strip()
        mode_id = str(body.get("mode") or "chat").strip()
        if mode_id not in WRITING_MODES:
            mode_id = "chat"
        fact_bank_enabled = bool(body.get("fact_bank_enabled", True))
        consent_training = bool(body.get("consent_training", False))

        try:
            model_spec = chat_engine.get_model_spec(model_id)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        if not model_spec.available:
            model_spec = chat_engine.get_model_spec(chat_engine.default_model_id())

        if public_queue_state["active"] >= PUBLIC_MAX_QUEUE:
            return JSONResponse(
                {
                    "error": "Máy chủ đang xử lý rất nhiều yêu cầu đồng thời. Vui lòng thử lại sau giây lát nhé.",
                    "code": "busy",
                },
                status_code=503,
            )

        mode_spec = WRITING_MODES[mode_id]
        req_max = body.get("max_new_tokens")
        max_new_tokens = int(req_max) if req_max is not None else mode_spec.max_new_tokens
        max_new_tokens = max(64, min(max_new_tokens, 3584))
        use_remote_gpu = bool(resolved_gpu_url and model_spec.id in GPU_BACKEND_MODEL_IDS)

        async def public_event_stream():
            acquired = False
            cancel_event = threading.Event()
            try:
                while not acquired:
                    if await request.is_disconnected():
                        return
                    try:
                        await asyncio.wait_for(public_gen_sem.acquire(), timeout=1.0)
                        acquired = True
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"

                public_queue_state["active"] += 1

                if use_remote_gpu:
                    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
                    if resolved_gpu_token:
                        headers["X-Meiiie-Token"] = resolved_gpu_token
                    remote_ok = False
                    remote_done_payload: dict[str, Any] | None = None
                    try:
                        timeout = httpx.Timeout(connect=10.0, read=120.0, write=15.0, pool=15.0)
                        async with httpx.AsyncClient(timeout=timeout) as client:
                            async with client.stream(
                                "POST",
                                f"{resolved_gpu_url}/v1/stream",
                                headers=headers,
                                json={
                                    "messages": history,
                                    "model_id": model_spec.id,
                                    "mode": mode_id,
                                    "max_new_tokens": max_new_tokens,
                                    "fact_bank_enabled": fact_bank_enabled,
                                },
                            ) as resp:
                                if resp.status_code == 200:
                                    remote_ok = True
                                    buf = ""
                                    async for chunk in resp.aiter_text():
                                        if await request.is_disconnected():
                                            return
                                        if not chunk:
                                            continue
                                        buf += chunk
                                        while "\n\n" in buf:
                                            block, buf = buf.split("\n\n", 1)
                                            if not block.strip():
                                                continue
                                            if block.strip().startswith(":"):
                                                yield block + "\n\n"
                                                continue
                                            ev_name = "message"
                                            data_lines: list[str] = []
                                            for ln in block.split("\n"):
                                                if ln.startswith("event:"):
                                                    ev_name = ln[6:].strip()
                                                elif ln.startswith("data:"):
                                                    data_lines.append(ln[5:].strip())
                                            if ev_name == "done" and data_lines:
                                                try:
                                                    remote_done_payload = json.loads("\n".join(data_lines))
                                                except Exception:
                                                    remote_done_payload = None
                                            yield block + "\n\n"
                    except Exception:
                        remote_ok = False

                    if remote_ok:
                        if consent_training and remote_done_payload:
                            _append_consented_chat(
                                model_id=model_spec.id,
                                mode_id=mode_id,
                                messages=history,
                                reply=str(remote_done_payload.get("content") or "").strip(),
                                prompt_tokens=int(remote_done_payload.get("prompt_tokens", 0)),
                                completion_tokens=int(remote_done_payload.get("completion_tokens", 0)),
                                tokens_per_sec=float(remote_done_payload.get("tokens_per_sec", 0.0)),
                                backend="a100_batched_gpu",
                                stop_reason=str(remote_done_payload.get("stop_reason", "stop")),
                            )
                        return

                yield _sse(
                    "meta",
                    {
                        "model_id": model_spec.id,
                        "model_name": model_spec.name,
                        "mode": mode_id,
                    },
                )

                loop = asyncio.get_running_loop()
                queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

                def worker() -> None:
                    try:
                        for chunk in chat_engine.stream_reply(
                            messages=history,
                            model_id=model_spec.id,
                            mode_id=mode_id,
                            max_new_tokens=max_new_tokens,
                            fact_bank_enabled=fact_bank_enabled,
                            cancel_event=cancel_event,
                        ):
                            loop.call_soon_threadsafe(queue.put_nowait, chunk)
                    except Exception as exc:
                        loop.call_soon_threadsafe(queue.put_nowait, {"type": "error", "message": str(exc)})
                    finally:
                        loop.call_soon_threadsafe(queue.put_nowait, None)

                threading.Thread(target=worker, daemon=True).start()

                while True:
                    if await request.is_disconnected():
                        cancel_event.set()
                        break
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=0.5)
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
                        continue
                    if item is None:
                        break
                    kind = item.get("type")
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
                        if consent_training:
                            _append_consented_chat(
                                model_id=model_spec.id,
                                mode_id=mode_id,
                                messages=history,
                                reply=final_reply,
                                prompt_tokens=p_toks,
                                completion_tokens=c_toks,
                                tokens_per_sec=tps,
                                backend="local_fallback",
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
                                "model_id": model_spec.id,
                                "model_name": model_spec.name,
                            },
                        )
                    elif kind == "error":
                        yield _sse("error", {"error": item.get("message", "Đã xảy ra lỗi khi sinh câu trả lời.")})
            except asyncio.CancelledError:
                cancel_event.set()
                raise
            finally:
                cancel_event.set()
                if acquired:
                    public_queue_state["active"] = max(0, public_queue_state["active"] - 1)
                    public_gen_sem.release()

        return StreamingResponse(
            public_event_stream(),
            media_type="text/event-stream; charset=utf-8",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    routes = [
        Route("/", index),
        Route("/app", index),
        Route("/app/", index),
        Route("/legacy", legacy_index),
        Route("/manifest.webmanifest", manifest),
        Route("/icon.svg", icon),
        Route("/api/health", api_health),
        Route("/api/bootstrap", api_bootstrap),
        Route("/api/models", api_models),
        Route("/api/public/models", api_public_models),
        Route("/api/public/chat/stream", api_public_chat_stream, methods=["POST"]),
        Route("/api/me", api_update_me, methods=["PATCH"]),
        Route("/api/plan", api_set_plan, methods=["POST"]),
        Route("/api/tokens/count", api_count_tokens, methods=["POST"]),
        Route("/api/conversations", api_list_conversations, methods=["GET"]),
        Route("/api/conversations", api_create_conversation, methods=["POST"]),
        Route("/api/conversations/{conv_id}", api_get_conversation, methods=["GET"]),
        Route("/api/conversations/{conv_id}", api_patch_conversation, methods=["PATCH"]),
        Route("/api/conversations/{conv_id}", api_delete_conversation, methods=["DELETE"]),
        Route("/api/conversations/{conv_id}/export", api_export_conversation, methods=["GET"]),
        Route("/api/feedback", api_feedback, methods=["POST"]),
        Route("/api/chat/stream", api_chat_stream, methods=["POST"]),
        Mount("/static", app=StaticFiles(directory=str(STATIC_DIR)), name="static"),
    ]
    if AURORA_DIR.exists():
        routes.append(Mount("/app", app=StaticFiles(directory=str(AURORA_DIR)), name="aurora_app"))

    @asynccontextmanager
    async def _lifespan(_app: Starlette):
        if os.environ.get("MEIIIE_BG_PRELOAD", "").strip().lower() in {"1", "true", "yes"}:
            def _warm() -> None:
                try:
                    spec = chat_engine.get_model_spec(chat_engine.default_model_id())
                    if spec.available:
                        t0 = time.perf_counter()
                        chat_engine._get_loaded(spec)
                        print(f"[meiiie.web_chat] Background preloaded {spec.name} in {time.perf_counter()-t0:.2f}s", flush=True)
                except Exception as exc:
                    print(f"[meiiie.web_chat] Background preload skipped: {exc}", flush=True)
            threading.Thread(target=_warm, daemon=True).start()
        yield

    app = Starlette(debug=False, routes=routes, lifespan=_lifespan)
    app.state.store = chat_store
    app.state.engine = chat_engine
    return app
