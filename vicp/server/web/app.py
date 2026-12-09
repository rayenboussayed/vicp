"""HTTP: the MCP endpoint (/mcp), the operator dashboard (FastAPI + daisyUI + htmx) and the asset upload API.

Security model: bind to localhost by default; set ``VICP_TOKEN`` before exposing the port. The token is
required as a bearer header on /mcp and /api, and as an HttpOnly SameSite=Strict cookie on the dashboard. A
Host allowlist blocks DNS rebinding, and every dashboard POST must carry htmx's ``HX-Request`` header, which a
cross-site form cannot send (CSRF).
"""

from __future__ import annotations

import asyncio
import hmac
import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, get_args

from fastapi import FastAPI, Form, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import ValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.types import ASGIApp, Receive, Scope, Send

from ...core.assets import check_name
from ...core.config import Encoder, PoolName, Preset
from ...core.db import JsonValue, NotFoundError
from ...core.engines.models import Engine
from ...core.job_events import JobEvent, JobEventLog, to_dict
from ...core.service import Service, summarize_job_statuses
from ..mcp_server import build_server

TEMPLATES = Jinja2Templates(directory=Path(__file__).with_name("templates"))
COOKIE = "vicp_token"
EngineForm = Annotated[Engine, Form()]
NameForm = Annotated[str, Form()]

# Job events live as one JSON-lines log under the data dir (see core/job_events.py), so the
# dashboard and any other writer share one tail-able file.
JOB_EVENTS_FILE = "job_events.jsonl"
JOBS_LIMIT = 100
JOB_EVENTS_LIMIT = 200
JOB_EVENTS_PER_JOB = 6
EVENT_STREAM_POLL_S = 0.5
EVENT_STREAM_HEARTBEAT_S = 15.0
EVENT_STREAM_MAX_S = 120.0

# M3: per-IP failure counters for the login throttle (count, last-failure time).
# Entries older than the window simply start over; pruned opportunistically.
_LOGIN_ATTEMPTS: dict[str, tuple[int, float]] = {}
_LOGIN_BASE_DELAY_S = 0.5
_LOGIN_MAX_DELAY_S = 5.0
_LOGIN_WINDOW_S = 600.0


def _ago(ts: float | None) -> str:
    if not ts:
        return ""
    s = time.time() - ts
    for unit, size in (("d", 86400), ("h", 3600), ("min", 60)):
        if s >= size:
            return f"{int(s // size)} {unit} ago"
    return "just now"


def _size(n: int) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024  # type: ignore[assignment]
    return f"{n:.1f} TiB"


TEMPLATES.env.filters.update(ago=_ago, size=_size)
TEMPLATES.env.globals["pool_labels"] = {
    "render": "Rendering",
    "tts": "Text to speech",
    "stt": "Speech to text",
    "audio": "Audio and SFX",
    "blender": "Blender 3D",
    "eval": "Custom functions",
    "install": "Model downloads",
}


def job_event_log(svc: Service) -> JobEventLog:
    """The shared job event log of a service's data dir."""
    return JobEventLog(svc.settings.data_dir / JOB_EVENTS_FILE)


def recent_job_events(svc: Service, limit: int = JOB_EVENTS_LIMIT) -> dict[str, list[JobEvent]]:
    """The newest ``limit`` events overall, grouped per job in file order (oldest first).

    One pass over the log for the whole page: a per-job read would rescan the file for
    every row.
    """
    grouped: dict[str, list[JobEvent]] = {}
    for item in job_event_log(svc).read(limit=limit):
        grouped.setdefault(item.job_id, []).append(item)
    return grouped


def _job_events_signature(svc: Service) -> tuple[int, int]:
    """(mtime_ns, size) of the event log: a change means new events to push over SSE."""
    try:
        stat = job_event_log(svc).path.stat()
    except OSError:
        return (0, 0)
    return (stat.st_mtime_ns, stat.st_size)


def _sse_event(name: str, payload: dict[str, Any]) -> str:
    return f"event: {name}\ndata: {json.dumps(payload)}\n\n"


class Guard:
    """Pure ASGI middleware (safe with streamed MCP responses): token checks, CSRF, the MCP on/off switch."""

    def __init__(self, app: ASGIApp, svc: Service) -> None:
        self.app, self.svc = app, svc
        token = svc.settings.token
        self.token = token.get_secret_value() if token else None

    def authorized(self, headers: dict[str, str], cookie: str | None) -> bool:
        if self.token is None:
            return True
        bearer = headers.get("authorization", "").removeprefix("Bearer ").strip()
        return any(hmac.compare_digest(x, self.token) for x in (bearer, cookie or "") if x)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request = Request(scope)
        path, headers = request.url.path, {k.lower(): v for k, v in request.headers.items()}
        response: Response | None = None
        if path in ("/healthz", "/login") or path.startswith("/favicon"):
            pass
        elif not self.authorized(headers, request.cookies.get(COOKIE)):
            if path.startswith(("/mcp", "/api")):
                response = JSONResponse({"error": "missing or wrong bearer token"}, status_code=401)
            elif "hx-request" in headers:
                response = Response(status_code=401, headers={"HX-Redirect": "/login"})
            else:
                response = RedirectResponse("/login", status_code=303)
        elif path.startswith("/ui/") and request.method == "POST" and headers.get("hx-request") != "true":
            response = JSONResponse({"error": "dashboard actions must come from the dashboard"}, status_code=403)
        elif path.startswith("/mcp"):
            await self.svc.refresh_runtime()
            if not self.svc.runtime.mcp_enabled:
                response = JSONResponse({"error": "the MCP server is switched off in the dashboard"}, status_code=503)
        if response is not None:
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)


def allowed_hosts(svc: Service) -> list[str]:
    hosts = ["localhost", "127.0.0.1", "[::1]", *svc.settings.allowed_hosts]
    if svc.settings.host not in ("0.0.0.0", "::"):  # noqa: S104 - a comparison, not a bind
        hosts.append(svc.settings.host)
    return hosts


def create_app(svc: Service) -> FastAPI:
    mcp = build_server(svc)
    # The Host allowlist below guards every route, /mcp included, so the SDK's own check is not duplicated.
    mcp_app = mcp.streamable_http_app(
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False)
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await svc.start()
        async with mcp.session_manager.run():
            yield
        await svc.stop()

    app = FastAPI(title="vicp", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.service = svc  # routes in included routers read the service from app.state

    def page(request: Request, name: str, **ctx: Any) -> HTMLResponse:
        return TEMPLATES.TemplateResponse(request, name, {"rt": svc.runtime, "settings": svc.settings, **ctx})

    def alert(request: Request, message: str, kind: str = "error") -> HTMLResponse:
        """A toast in the corner; the page underneath is left as it is."""
        response = page(request, "partials/alert.html", message=message, kind=kind)
        response.headers["HX-Reswap"] = "none"
        return response

    @app.exception_handler(NotFoundError)
    async def not_found(_request: Request, exc: NotFoundError) -> JSONResponse:
        return JSONResponse({"error": str(exc)}, status_code=404)

    @app.get("/healthz")
    async def healthz() -> dict[str, bool]:
        return {"ok": True}

    # ------------------------------------------------------------------------------------------ login
    @app.get("/login", response_class=HTMLResponse)
    async def login_form(request: Request) -> HTMLResponse:
        return page(request, "login.html", error=None)

    @app.post("/login", response_model=None)
    async def login(request: Request, token: Annotated[str, Form()]) -> Response:
        expected = svc.settings.token
        if expected and not hmac.compare_digest(token, expected.get_secret_value()):
            # M3: weak operator-set tokens get online guessing without a backstop.
            # Throttle failures per client IP with a small exponential delay, but
            # keep the message generic so success and failure stay indistinguishable.
            key = request.client.host if request.client else "unknown"
            now = time.monotonic()
            # Per-key eviction only: drop the oldest entry instead of flushing
            # everyone's backoff counters when the table grows past the cap.
            if len(_LOGIN_ATTEMPTS) > 1024:
                oldest = next(iter(_LOGIN_ATTEMPTS))
                _LOGIN_ATTEMPTS.pop(oldest, None)
            count, last = _LOGIN_ATTEMPTS.get(key, (0, 0.0))
            if now - last > _LOGIN_WINDOW_S:
                count = 0
            _LOGIN_ATTEMPTS[key] = (count + 1, now)
            await asyncio.sleep(min(_LOGIN_BASE_DELAY_S * 2**count, _LOGIN_MAX_DELAY_S))
            return page(request, "login.html", error="That token is not valid. Use the value of VICP_TOKEN.")
        _LOGIN_ATTEMPTS.pop(request.client.host if request.client else "unknown", None)
        response = RedirectResponse("/", status_code=303)
        response.set_cookie(COOKIE, token, httponly=True, samesite="strict", secure=request.url.scheme == "https")
        return response

    @app.post("/logout")
    async def logout() -> RedirectResponse:
        response = RedirectResponse("/login", status_code=303)
        response.delete_cookie(COOKIE)
        return response

    # ------------------------------------------------------------------------------------------ dashboard
    @app.get("/", response_class=HTMLResponse)
    async def index(request: Request) -> HTMLResponse:
        return page(request, "index.html")

    @app.get("/ui/overview", response_class=HTMLResponse)
    async def overview(request: Request) -> HTMLResponse:
        base = str(request.base_url).rstrip("/")
        return page(
            request,
            "partials/overview.html",
            h=svc.health(),
            endpoint=f"{base}/mcp",
            token_set=svc.settings.token is not None,
        )

    @app.post("/ui/mcp/toggle", response_class=HTMLResponse)
    async def toggle_mcp(request: Request) -> HTMLResponse:
        await svc.update_runtime({"mcp_enabled": not svc.runtime.mcp_enabled})
        return await overview(request)

    @app.get("/ui/sessions", response_class=HTMLResponse)
    async def sessions(request: Request) -> HTMLResponse:
        return page(request, "partials/sessions.html", sessions=svc.store.list_sessions(200))

    @app.post("/ui/sessions", response_class=HTMLResponse)
    async def session_new(request: Request, title: Annotated[str, Form()] = "untitled") -> HTMLResponse:
        svc.create_session(title)
        return await sessions(request)

    @app.get("/ui/sessions/{session_id}", response_class=HTMLResponse)
    async def session_detail(request: Request, session_id: str) -> HTMLResponse:
        return page(request, "partials/session.html", **svc.session_info(session_id))

    @app.post("/ui/sessions/{session_id}/delete", response_class=HTMLResponse)
    async def session_delete(request: Request, session_id: str) -> HTMLResponse:
        svc.delete_session(session_id)
        return await sessions(request)

    @app.post("/ui/sessions/{session_id}/upload", response_class=HTMLResponse)
    async def session_upload(
        request: Request, session_id: str, file: UploadFile, name: Annotated[str, Form()] = ""
    ) -> HTMLResponse:
        async def chunks() -> AsyncIterator[bytes]:
            while data := await file.read(1 << 20):
                yield data

        try:
            await svc.upload(session_id, name or file.filename or "upload.bin", chunks())
        except ValueError as exc:
            return alert(request, str(exc))
        return await session_detail(request, session_id)

    # ------------------------------------------------------------------------------------------ jobs
    def jobs_context() -> dict[str, Any]:
        jobs = svc.store.list_jobs(JOBS_LIMIT)
        return {
            "jobs": jobs,
            "queues": svc.jobs.stats(),
            "counts": {status.value: n for status, n in summarize_job_statuses(jobs).items()},
            "events": recent_job_events(svc),
            "per_job": JOB_EVENTS_PER_JOB,
        }

    @app.get("/ui/jobs", response_class=HTMLResponse)
    async def jobs_page(request: Request) -> HTMLResponse:
        return page(request, "jobs.html", **jobs_context())

    @app.get("/ui/jobs/panel", response_class=HTMLResponse)
    async def jobs_panel(request: Request) -> HTMLResponse:
        return page(request, "partials/jobs.html", **jobs_context())

    @app.post("/ui/jobs/{job_id}/cancel", response_class=HTMLResponse)
    async def job_cancel(request: Request, job_id: str) -> HTMLResponse:
        svc.jobs.cancel(job_id)
        return await jobs_panel(request)

    @app.get("/api/jobs/events")
    async def job_events(
        job_id: str | None = None, limit: Annotated[int, Query(ge=0, le=1000)] = JOB_EVENTS_LIMIT
    ) -> list[dict[str, Any]]:
        """Recent job events, oldest first, from the JSON-lines log under the data dir.

        ``job_id`` filters to one job; without it every job's events are returned. An
        unknown job (or no log at all) is an empty list, never an error.
        """
        return [to_dict(item) for item in job_event_log(svc).read(job_id, limit)]

    @app.get("/api/jobs/events/stream")
    async def job_events_stream(request: Request, job_id: str | None = None) -> StreamingResponse:
        """Server-sent events for job events: an initial ``events`` payload, then a fresh
        payload whenever the log grows, with a ``: ping`` heartbeat every ~15 s.

        Same bounded shape as /api/backlot/events: the stream stops after ~2 minutes and the
        client reconnects on its own. It re-sends the recent list on every change instead of
        tracking file offsets, which keeps the stream correct for free.
        """
        log = job_event_log(svc)

        def snapshot() -> dict[str, Any]:
            return {"job_id": job_id, "events": [to_dict(item) for item in log.read(job_id, JOB_EVENTS_LIMIT)]}

        async def stream() -> AsyncIterator[str]:
            deadline = time.monotonic() + EVENT_STREAM_MAX_S
            signature = _job_events_signature(svc)
            yield _sse_event("events", snapshot())
            last_beat = time.monotonic()
            while time.monotonic() < deadline:
                if await request.is_disconnected():
                    return
                await asyncio.sleep(EVENT_STREAM_POLL_S)
                current = _job_events_signature(svc)
                if current != signature:
                    signature = current
                    yield _sse_event("events", snapshot())
                    last_beat = time.monotonic()
                elif time.monotonic() - last_beat >= EVENT_STREAM_HEARTBEAT_S:
                    yield ": ping\n\n"
                    last_beat = time.monotonic()

        return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    @app.get("/ui/models", response_class=HTMLResponse)
    async def models(request: Request) -> HTMLResponse:
        return page(request, "partials/models.html", models=svc.model_catalog(), loaded=svc.cache.loaded())

    @app.post("/ui/models/install", response_class=HTMLResponse)
    async def model_install(request: Request, engine: EngineForm, name: NameForm) -> HTMLResponse:
        svc.install_model(engine, name)
        return alert(request, f"Downloading {name}. Follow it under Jobs.", "info")

    @app.post("/ui/models/remove", response_class=HTMLResponse)
    async def model_remove(request: Request, engine: EngineForm, name: NameForm) -> HTMLResponse:
        svc.remove_model(engine, name)
        return await models(request)

    @app.post("/ui/models/unload", response_class=HTMLResponse)
    async def model_unload(request: Request) -> HTMLResponse:
        n = svc.cache.clear()
        return alert(request, f"Unloaded {n} idle model{'s' if n != 1 else ''}.", "success")

    @app.get("/ui/functions", response_class=HTMLResponse)
    async def functions(request: Request) -> HTMLResponse:
        return page(request, "partials/functions.html", functions=svc.store.list_functions())

    @app.post("/ui/functions/{name}/delete", response_class=HTMLResponse)
    async def function_delete(request: Request, name: str) -> HTMLResponse:
        svc.store.delete_function(name)
        return await functions(request)

    @app.get("/ui/config", response_class=HTMLResponse)
    async def config(request: Request, saved: bool = False, error: str | None = None) -> HTMLResponse:
        return page(
            request,
            "partials/config.html",
            pools=list(PoolName),
            encoders=get_args(Encoder),
            presets=get_args(Preset),
            saved=saved,
            error=error,
        )

    @app.post("/ui/config", response_class=HTMLResponse)
    async def config_save(request: Request) -> HTMLResponse:
        form = await request.form()
        flags = ("eval_enabled", "auto_install_models", "coqui_tos_agreed")
        changes: dict[str, JsonValue] = {k: str(v) for k, v in form.items() if not k.startswith("concurrency.")}
        changes |= {flag: flag in form for flag in flags}
        concurrency: dict[str, JsonValue] = {}
        for k, v in form.items():
            if k.startswith("concurrency."):
                key = k.removeprefix("concurrency.")
                try:
                    concurrency[key] = int(v)  # type: ignore[arg-type]
                except (TypeError, ValueError):
                    concurrency[key] = str(v)
        changes["concurrency"] = concurrency
        try:
            await svc.update_runtime(changes)
        except ValidationError as exc:
            errors = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
            return await config(request, error=errors)
        return await config(request, saved=True)

    @app.post("/ui/gc", response_class=HTMLResponse)
    async def gc(request: Request) -> HTMLResponse:
        n = svc.assets.gc() + svc.uploads.gc()
        return alert(request, f"Removed {n} unused file{'s' if n != 1 else ''} from storage.", "success")

    # ------------------------------------------------------------------------------------------ asset API
    @app.put("/api/sessions/{session_id}/assets/{name}")
    async def api_upload(request: Request, session_id: str, name: str) -> JSONResponse:
        try:
            asset = await svc.upload(session_id, name, request.stream())
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return JSONResponse(asset.model_dump(mode="json"), status_code=201)

    @app.get("/api/sessions/{session_id}/assets/{name}", response_model=None)
    async def api_download(session_id: str, name: str) -> FileResponse | JSONResponse:
        # L2: validate before lookup so header-quoting edge cases in
        # FileResponse(filename=...) never see a hostile name. Legit assets
        # already satisfy NAME_RE, so behavior is unchanged for them.
        try:
            check_name(name)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return FileResponse(svc.resolve(session_id, name), filename=name)

    # -------------------------------------------------------------------------------- editor pages
    @app.get("/ui/screening", response_class=HTMLResponse)
    async def screening_page(request: Request) -> HTMLResponse:
        return page(request, "screening.html")

    @app.get("/ui/edit", response_class=HTMLResponse)
    async def edit_page(request: Request) -> HTMLResponse:
        return page(request, "edit.html")

    @app.get("/ui/canvas", response_class=HTMLResponse)
    async def canvas_page(request: Request) -> HTMLResponse:
        return page(request, "canvas.html")

    @app.get("/ui/color", response_class=HTMLResponse)
    async def color_page(request: Request) -> HTMLResponse:
        return page(request, "color.html")

    @app.get("/ui/backlot", response_class=HTMLResponse)
    async def backlot_page(request: Request) -> HTMLResponse:
        return page(request, "backlot.html")

    @app.get("/ui/library", response_class=HTMLResponse)
    async def library_page(request: Request) -> HTMLResponse:
        return page(request, "library.html")

    @app.get("/ui/plugins", response_class=HTMLResponse)
    async def plugins_page(request: Request) -> HTMLResponse:
        plugins_dir = Path(__file__).resolve().parents[3] / "plugins"
        return page(request, "plugins.html", plugins_dir=str(plugins_dir))

    # -------------------------------------------------------------------------------- editors/backlot
    from .backlot import router as backlot_router
    from .canvas_editor import editors_router as canvas_editors_router
    from .canvas_editor import router as canvas_router
    from .color_editor import editors_router as color_editors_router
    from .color_editor import router as color_router
    from .corpus_editor import router as corpus_router
    from .edit_editor import router as edit_router
    from .editors import plugin_router
    from .editors import router as editors_router
    from .finish_editor import router as finish_router
    from .pipeline_editor import router as pipeline_router
    from .screening_editor import editors_router as screening_editors_router
    from .screening_editor import router as screening_router

    app.include_router(backlot_router)
    app.include_router(canvas_router)
    app.include_router(canvas_editors_router)
    app.include_router(color_router)
    app.include_router(color_editors_router)
    app.include_router(corpus_router)
    app.include_router(edit_router)
    app.include_router(editors_router)
    app.include_router(plugin_router)
    app.include_router(finish_router)
    app.include_router(pipeline_router)
    app.include_router(screening_router)
    app.include_router(screening_editors_router)

    app.mount("/static", StaticFiles(directory=Path(__file__).with_name("static")), name="static")
    app.mount("/", mcp_app)  # serves /mcp; mounted last so the routes above win
    app.add_middleware(Guard, svc=svc)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts(svc))

    return app
