"""HTTP: the MCP endpoint (/mcp), the operator dashboard (FastAPI + daisyUI + htmx) and the asset upload API.

Security model: bind to localhost by default; set ``VICP_TOKEN`` before exposing the port. The token is
required as a bearer header on /mcp and /api, and as an HttpOnly SameSite=Strict cookie on the dashboard. A
Host allowlist blocks DNS rebinding, and every dashboard POST must carry htmx's ``HX-Request`` header, which a
cross-site form cannot send (CSRF).
"""

from __future__ import annotations

import asyncio
import hmac
import http.client
import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, get_args

from fastapi import FastAPI, Form, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import BaseModel, Field, ValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.types import ASGIApp, Receive, Scope, Send

from ...core.assets import check_name
from ...core.config import Encoder, PoolName, Preset
from ...core.db import JsonValue, NotFoundError
from ...core.engines.models import Engine
from ...core.schemas import Timeline
from ...core.service import Service
from ..mcp_server import build_server
from . import confine

TEMPLATES = Jinja2Templates(directory=Path(__file__).with_name("templates"))
COOKIE = "vicp_token"
EngineForm = Annotated[Engine, Form()]
NameForm = Annotated[str, Form()]


class TimelineSaveBody(BaseModel):
    timeline: dict[str, Any]


class DecisionBody(BaseModel):
    stage: str
    choice: str
    confidence: float = Field(1.0, ge=0, le=1)
    alternatives: list[str] = Field(default_factory=list)
    reasoning: str = ""


class SceneBody(BaseModel):
    session_id: str
    name: str
    script: dict[str, Any]


class RenderBody(BaseModel):
    session_id: str
    timeline: str
    output: str = "render.mp4"
    start_f: int = Field(0, ge=0)
    end_f: int | None = Field(None, gt=0)
    draft: bool = False


class StockDownloadBody(BaseModel):
    session_id: str
    url: str
    name: str
    max_bytes: int = 200 * 1024 * 1024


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


def _const_eq(a: str, b: str) -> bool:
    """Constant-time string compare; bytes avoid compare_digest's non-ASCII TypeError."""
    return hmac.compare_digest(a.encode("utf-8", "surrogatepass"), b.encode("utf-8", "surrogatepass"))


class Guard:
    """Pure ASGI middleware (safe with streamed MCP responses): token checks, CSRF, the MCP on/off switch."""

    def __init__(self, app: ASGIApp, svc: Service) -> None:
        self.app, self.svc = app, svc
        token = svc.settings.token
        # A blank secret is no token (Settings also normalizes it to None).
        self.token = token.get_secret_value() if token and token.get_secret_value() else None

    def authorized(self, headers: dict[str, str], cookie: str | None) -> bool:
        if self.token is None:
            return True
        bearer = headers.get("authorization", "").removeprefix("Bearer ").strip()
        return any(_const_eq(x, self.token) for x in (bearer, cookie or "") if x)

    def _hx_required(self, headers: dict[str, str]) -> bool:
        """True when an /api mutation must carry HX-Request (CSRF).

        With a token: always, unless a valid bearer authenticated the request
        (browsers cannot attach Authorization cross-site). Without a token
        (loopback-only mode): only for browser-shaped cross-site requests,
        identified by Sec-Fetch-Site - scripted loopback clients are unaffected.
        """
        bearer = headers.get("authorization", "").removeprefix("Bearer ").strip()
        if self.token is not None:
            return not (bearer and _const_eq(bearer, self.token))
        return headers.get("sec-fetch-site") in {"cross-site", "same-site"}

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
        elif (
            path.startswith("/api/")
            and request.method in {"POST", "PUT", "PATCH", "DELETE"}
            and self._hx_required(headers)
            and headers.get("hx-request") != "true"
        ):
            # Cookie-authenticated API mutations need htmx's header (CSRF): a
            # cross-site form cannot set it. Bearer clients are exempt - a
            # browser cannot attach Authorization cross-site either way.
            response = JSONResponse({"error": "API actions must carry the HX-Request header"}, status_code=403)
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
    confine.configure(svc.settings.import_roots)  # the dashboard's path boundary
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

    def page(request: Request, name: str, **ctx: Any) -> HTMLResponse:
        return TEMPLATES.TemplateResponse(request, name, {"rt": svc.runtime, "settings": svc.settings, **ctx})

    def fragment(request: Request, name: str, title: str, **ctx: Any) -> HTMLResponse:
        """A partial: raw for HTMX swaps, wrapped in the page shell when opened directly."""
        if request.headers.get("HX-Request") == "true":
            return page(request, name, **ctx)
        return page(request, "partials/_page.html", inner=name, title=title, **ctx)

    def alert(request: Request, message: str, kind: str = "error") -> HTMLResponse:
        """A toast in the corner; the page underneath is left as it is."""
        response = page(request, "partials/alert.html", message=message, kind=kind)
        response.headers["HX-Reswap"] = "none"
        return response

    @app.exception_handler(NotFoundError)
    async def not_found(_request: Request, exc: NotFoundError) -> JSONResponse:
        return JSONResponse({"error": str(exc)}, status_code=404)

    @app.exception_handler(ValidationError)
    async def invalid_payload(_request: Request, exc: ValidationError) -> JSONResponse:
        return JSONResponse({"error": exc.errors(include_url=False)}, status_code=422)

    @app.exception_handler(ValueError)
    async def bad_request(_request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse({"error": str(exc)}, status_code=400)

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
        if expected and expected.get_secret_value() and not _const_eq(token, expected.get_secret_value()):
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
        return fragment(
            request,
            "partials/overview.html",
            "Overview",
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
        return fragment(request, "partials/sessions.html", "Sessions", sessions=svc.store.list_sessions(200))

    @app.post("/ui/sessions", response_class=HTMLResponse)
    async def session_new(request: Request, title: Annotated[str, Form(max_length=200)] = "untitled") -> HTMLResponse:
        svc.create_session(title)
        return await sessions(request)

    @app.get("/ui/sessions/{session_id}", response_class=HTMLResponse)
    async def session_detail(request: Request, session_id: str) -> HTMLResponse:
        return fragment(request, "partials/session.html", "Session", **svc.session_info(session_id))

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

    @app.get("/ui/jobs", response_class=HTMLResponse)
    async def jobs(request: Request) -> HTMLResponse:
        return fragment(request, "partials/jobs.html", "Jobs", jobs=svc.store.list_jobs(100))

    @app.post("/ui/jobs/{job_id}/cancel", response_class=HTMLResponse)
    async def job_cancel(request: Request, job_id: str) -> HTMLResponse:
        svc.jobs.cancel(job_id)
        return await jobs(request)

    @app.get("/ui/models", response_class=HTMLResponse)
    async def models(request: Request) -> HTMLResponse:
        return fragment(
            request, "partials/models.html", "Models", models=svc.model_catalog(), loaded=svc.cache.loaded()
        )

    @app.post("/ui/models/install", response_class=HTMLResponse)
    async def model_install(request: Request, engine: EngineForm, name: NameForm) -> HTMLResponse:
        svc.install_model(engine, name)
        return alert(request, f"Downloading {name}. Follow it under Jobs.", "info")

    @app.post("/ui/models/remove", response_class=HTMLResponse)
    async def model_remove(request: Request, engine: EngineForm, name: NameForm) -> HTMLResponse:
        try:
            svc.remove_model(engine, name)
        except (ValueError, OSError) as exc:
            return alert(request, f"Could not remove {name}: {exc}", "error")
        return await models(request)

    @app.post("/ui/models/unload", response_class=HTMLResponse)
    async def model_unload(request: Request) -> HTMLResponse:
        n = svc.cache.clear()
        return alert(request, f"Unloaded {n} idle model{'s' if n != 1 else ''}.", "success")

    @app.get("/ui/functions", response_class=HTMLResponse)
    async def functions(request: Request) -> HTMLResponse:
        return fragment(request, "partials/functions.html", "Functions", functions=svc.store.list_functions())

    @app.post("/ui/functions/{name}/delete", response_class=HTMLResponse)
    async def function_delete(request: Request, name: str) -> HTMLResponse:
        svc.store.delete_function(name)
        return await functions(request)

    @app.get("/ui/config", response_class=HTMLResponse)
    async def config(request: Request, saved: bool = False, error: str | None = None) -> HTMLResponse:
        return fragment(
            request,
            "partials/config.html",
            "Settings",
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

    @app.get("/api/sessions/{session_id}/timelines/{name}", response_model=None)
    def api_get_timeline(session_id: str, name: str) -> JSONResponse:
        return JSONResponse(svc.get_timeline(session_id, name).model_dump(mode="json"))

    @app.put("/api/sessions/{session_id}/timelines/{name}")
    async def api_save_timeline(session_id: str, name: str, body: TimelineSaveBody) -> JSONResponse:
        try:
            info = svc.save_timeline(session_id, name, Timeline.model_validate(body.timeline))
        except ValidationError as exc:
            return JSONResponse({"error": str(exc)}, status_code=422)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return JSONResponse(info)

    @app.post("/api/editors/stock/download")
    async def api_stock_download(body: StockDownloadBody) -> JSONResponse:
        # Session-confined (the editors router has no Service): the caller
        # names a session asset, never a server path. SSRF + size caps live
        # in Service.stock_download / stock_fetch.
        try:
            asset = await asyncio.to_thread(svc.stock_download, body.session_id, body.url, body.name, body.max_bytes)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except (OSError, http.client.HTTPException):
            return JSONResponse({"error": "stock download failed"}, status_code=502)
        return JSONResponse(asset.model_dump(mode="json"))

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

    @app.get("/ui/shot", response_class=HTMLResponse)
    async def shot_page(request: Request) -> HTMLResponse:
        return page(request, "shot.html")

    @app.get("/ui/finish", response_class=HTMLResponse)
    async def finish_page(request: Request) -> HTMLResponse:
        return page(request, "finish.html")

    @app.get("/ui/corpus", response_class=HTMLResponse)
    async def corpus_page(request: Request) -> HTMLResponse:
        return page(request, "corpus.html")

    @app.get("/ui/pipeline", response_class=HTMLResponse)
    async def pipeline_page(request: Request) -> HTMLResponse:
        return page(request, "pipeline.html")

    @app.get("/ui/render", response_class=HTMLResponse)
    async def render_page(request: Request) -> HTMLResponse:
        return page(request, "render.html")

    @app.get("/ui/scene", response_class=HTMLResponse)
    async def scene_page(request: Request) -> HTMLResponse:
        return page(request, "scene.html")

    @app.get("/ui/decisions", response_class=HTMLResponse)
    async def decisions_page(request: Request) -> HTMLResponse:
        return page(request, "decisions.html")

    @app.get("/api/decisions/{session_id}")
    def api_decisions(session_id: str, stage: str | None = None) -> JSONResponse:
        return JSONResponse(svc.decision_list(session_id, stage))

    @app.post("/api/decisions/{session_id}")
    def api_decision_record(session_id: str, body: DecisionBody) -> JSONResponse:
        return JSONResponse(
            svc.decision_record(session_id, body.stage, body.choice, body.confidence, body.alternatives, body.reasoning)
        )

    @app.post("/api/scene")
    def apply_scene(body: SceneBody) -> JSONResponse:
        return JSONResponse(svc.scene_apply(body.session_id, body.name, body.script))

    @app.post("/api/render")
    async def submit_render(body: RenderBody) -> JSONResponse:
        # Jobs are scheduled on the running event loop, so this must not run in the threadpool.
        job = svc.render(
            body.session_id, body.timeline, body.output, start_f=body.start_f, end_f=body.end_f, draft=body.draft
        )
        return JSONResponse({"job": job.id, "status": job.status.value})

    @app.get("/api/jobs/{job_id}", response_model=None)
    def job_status(job_id: str) -> Response:
        job = svc.store.get_job(job_id)
        payload = {
            "id": job.id,
            "status": job.status.value,
            "progress": job.progress,
            "message": job.message,
            "result": job.result,
            "error": job.error,
        }
        # Same serializer as the store (default=str allows NaN/Infinity, which
        # JSONResponse would reject).
        return Response(content=json.dumps(payload, default=str), media_type="application/json")

    # -------------------------------------------------------------------------------- editors/backlot
    from .backlot import router as backlot_router
    from .canvas_editor import make_router as make_canvas_router
    from .color_editor import make_router as make_color_router
    from .corpus_editor import make_router as make_corpus_router
    from .edit_editor import make_router as make_edit_router
    from .editors import make_avatar_router, make_physics_router, make_remotion_router
    from .editors import router as editors_router
    from .finish_editor import make_router as make_finish_router
    from .pipeline_editor import router as pipeline_router
    from .screening_editor import make_router as make_screening_router
    from .shot_editor import make_router as make_shot_router

    app.include_router(backlot_router)
    app.include_router(make_canvas_router(svc))
    app.include_router(make_color_router(svc))
    app.include_router(make_corpus_router(svc))
    app.include_router(make_edit_router(svc))
    app.include_router(editors_router)
    app.include_router(make_avatar_router(svc))
    app.include_router(make_remotion_router(svc))
    app.include_router(make_physics_router(svc))
    app.include_router(make_finish_router(svc))
    app.include_router(pipeline_router)
    app.include_router(make_screening_router(svc))
    app.include_router(make_shot_router(svc))

    app.mount("/", mcp_app)  # serves /mcp; mounted last so the routes above win
    app.add_middleware(Guard, svc=svc)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts(svc))

    return app
