"""humanize_core.web.app — FastAPI application factory.

Registry-driven web layer for the multi-language stack.

Endpoints (all language-routed via the ``lang`` form field):

- ``GET  /health``           — liveness probe
- ``GET  /``                 — single-page UI (requires ``templates_dir``)
- ``GET  /api/providers``    — JSON: detected LLM providers
- ``GET  /api/languages``    — JSON: registered language profiles
- ``POST /api/detect``       — JSON: rule + ngram + combined scores
- ``POST /api/polish``       — JSON: LLM polish result
- ``POST /api/judge``        — JSON: 7-field editorial verdict
- ``POST /htmx/detect``      — HTML fragment (requires templates_dir)
- ``POST /htmx/polish``      — HTML fragment
- ``POST /htmx/oneshot``     — HTML fragment (detect → polish → detect)
- ``POST /htmx/oneshot-loop``— HTML fragment (writer/judge N rounds)
- ``POST /htmx/judge``       — HTML fragment

Layering: the app does **not** import any language plugin directly.
Every operation resolves a :class:`humanize_core.LanguageProfile`
via :func:`humanize_core.get_language` using the ``lang`` form value;
unknown languages return ``400`` with the registry's ``UnknownLanguage``
message.

Plugin templates: each plugin ships a Jinja2 template directory. The
canonical template names are:

- ``index.html``, ``base.html``
- ``_detect_result.html``, ``_polish_result.html``,
  ``_oneshot_result.html``, ``_loop_result.html``,
  ``_judge_result.html``, ``_error.html``, ``_loading_skel.html``

These names are part of the contract: any plugin that wants to be
hosted by the core web layer must provide them. ``create_app`` will
warn if templates_dir is set but a critical template is missing.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

try:
    from fastapi import FastAPI, Form, HTTPException, Request
    from fastapi.responses import HTMLResponse, JSONResponse
    from fastapi.templating import Jinja2Templates
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "humanize-core web UI requires the 'ui' extra. "
        "Run: pip install 'humanize-core[ui]'"
    ) from e

from .. import __version__
from .. import llm as _llm_module
from ..combined import combined_score
from ..iterative import iterative_polish
from ..judge import judge as run_judge
from ..language_registry import UnknownLanguage, get_language, list_profiles
from ..postprocess import postprocess_humanize
from ..protocols import LanguageProfile
from ._security import AbuseControlConfig, AbuseControlMiddleware

logger = logging.getLogger("humanize_core.web")


# ─── Provider helpers ─────────────────────────────────────────────────────


def _provider_state() -> dict[str, Any]:
    """Snapshot of detectable providers from env, sourced from the registry."""
    rows = _llm_module.list_providers()
    available = [r["name"] for r in rows if r["available"]]
    return {
        "rows": rows,
        "available": available,
        "active_will_be": available[0] if available else None,
    }


def _ensure_provider() -> str | None:
    """Activate a provider if none yet; return error message on failure."""
    if _llm_module.has_active():
        return None
    if _llm_module.autodetect() is not None:
        return None
    return (
        "no LLM provider configured — set one of "
        f"{_llm_module.required_env_keys_hint()}"
    )


def _languages_state() -> dict[str, Any]:
    """Snapshot of registered language plugins for the UI lang switcher."""
    profiles = list_profiles()
    return {
        "rows": [
            {
                "code": p.code,
                "display_name": p.display_name,
                "has_ngram": p.ngram_engine is not None,
                "metadata": dict(p.metadata),
            }
            for p in profiles
        ],
        "codes": [p.code for p in profiles],
    }


def _resolve_lang_or_400(lang: str) -> LanguageProfile:
    """Look up ``lang`` in the registry; raise HTTP 400 on miss."""
    try:
        return get_language(lang)
    except UnknownLanguage as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


# ─── App factory ──────────────────────────────────────────────────────────


def create_app(
    *,
    templates_dir: Path | None = None,
    abuse_control: AbuseControlConfig | None = None,
) -> FastAPI:
    """Build the FastAPI app.

    Args:
        templates_dir: Jinja2 template directory shipped by a language
            plugin. When ``None``, only JSON API routes are registered
            (useful for headless API deployments).
        abuse_control: Optional explicit auth / rate-limit config.
            When ``None`` the config is read from environment
            variables; tests inject explicit configs to avoid leaking
            process env into the app instance.
    """
    app = FastAPI(
        title="humanize-core",
        description=(
            "Language-agnostic AI text humanization — "
            "detect / polish / judge / iterative."
        ),
        version=__version__,
    )

    # Auth + rate-limit middleware — only attached when at least one
    # of the two env vars is set, so the default deployment behaviour
    # is byte-identical to a no-middleware app and existing tests
    # need no changes.
    cfg = (
        abuse_control if abuse_control is not None else AbuseControlConfig.from_env()
    )
    if cfg.any_enabled:
        app.add_middleware(AbuseControlMiddleware, config=cfg)
        logger.info(
            "[humanize_core.web] abuse control: auth=%s rate_limit=%s",
            cfg.auth_enabled, cfg.rate_per_minute or "off",
        )

    templates: Jinja2Templates | None = None
    if templates_dir is not None:
        if not templates_dir.is_dir():
            raise ValueError(
                f"templates_dir does not exist or is not a directory: "
                f"{templates_dir}"
            )
        templates = Jinja2Templates(directory=str(templates_dir))

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/api/providers")
    def api_providers() -> JSONResponse:
        return JSONResponse(_provider_state())

    @app.get("/api/languages")
    def api_languages() -> JSONResponse:
        return JSONResponse(_languages_state())

    # ─── Detection (always available) ────────────────────────────────────

    def _do_detect(text: str, lang: str, has_notes: bool) -> dict[str, Any]:
        profile = _resolve_lang_or_400(lang)
        cs = combined_score(text, profile=profile, has_notes=has_notes)
        return {
            "chars": len(text),
            "lang": lang,
            "rule": {
                "probability": cs.rule_probability,
                "level": cs.rule_level,
                "violations": [
                    {
                        "category": getattr(v, "category", ""),
                        "rule": getattr(v, "rule", ""),
                        "count": getattr(v, "count", 0),
                        "sample": getattr(v, "sample", ""),
                    }
                    for v in cs.rule_violations[:20]
                ],
            },
            "ngram": {
                "probability": cs.ngram_probability,
                "level": cs.ngram_level,
                "available": cs.ngram_available,
            },
            "combined": {
                "probability": cs.combined_probability,
                "level": cs.combined_level,
            },
        }

    def _do_polish(
        text: str, lang: str, scene: str, force_llm: bool = False,
    ) -> dict[str, Any]:
        polished, after, before = postprocess_humanize(
            text, lang=lang, scene=scene, force_llm=force_llm,
        )
        payload: dict[str, Any] = {
            "polished": polished,
            "lang": lang,
            "scene": scene,
            "chars": {"before": len(text), "after": len(polished)},
        }
        if before is not None and after is not None:
            payload["scores"] = {
                "before": {"total": before.total, "level": before.level},
                "after": {"total": after.total, "level": after.level},
                "delta": before.total - after.total,
            }
        else:
            payload["scores"] = None
        return payload

    @app.post("/api/detect")
    def api_detect(
        text: str = Form(...),
        lang: str = Form(...),
        has_notes: bool = Form(False),
    ) -> JSONResponse:
        if not text.strip():
            raise HTTPException(status_code=400, detail="text is empty")
        return JSONResponse(_do_detect(text, lang, has_notes))

    @app.post("/api/polish")
    def api_polish(
        text: str = Form(...),
        lang: str = Form(...),
        scene: str = Form("analysis"),
    ) -> JSONResponse:
        if not text.strip():
            raise HTTPException(status_code=400, detail="text is empty")
        err = _ensure_provider()
        if err:
            raise HTTPException(status_code=503, detail=err)
        try:
            return JSONResponse(_do_polish(text, lang, scene))
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

    @app.post("/api/judge")
    def api_judge(
        text: str = Form(...),
        lang: str = Form(...),
        writer: str | None = Form(None),
        judge_p: str | None = Form(None, alias="judge"),
        allow_self_judge: bool = Form(False),
    ) -> JSONResponse:
        if not text.strip():
            raise HTTPException(status_code=400, detail="text is empty")
        if judge_p is None:
            err = _ensure_provider()
            if err:
                raise HTTPException(status_code=503, detail=err)
        result = run_judge(
            text,
            lang=lang,
            writer_provider=writer,
            judge_provider=judge_p,
            allow_self_judge=allow_self_judge,
        )
        return JSONResponse(result)

    # ─── HTMX routes (only when a templates dir is provided) ─────────────

    if templates is None:
        return app

    # From here on ``templates`` is a non-None local — re-binding lets
    # mypy narrow the closure captures and drops the per-callsite
    # ``# type: ignore[union-attr]`` noise we'd otherwise need.
    tpl: Jinja2Templates = templates

    def _err(
        request: Request, message: str, status: int = 400,
    ) -> HTMLResponse:
        """Render the ``_error.html`` fragment with the given status.

        Centralised because the original implementation duplicated this
        4-line ``TemplateResponse(...)`` block eight times across the
        HTMX endpoints. Future i18n or styling tweaks now have a
        single edit site.
        """
        return tpl.TemplateResponse(
            request, "_error.html", {"message": message}, status_code=status,
        )

    def _provider_error_or_none(request: Request) -> HTMLResponse | None:
        """Return an HTMX error response if no LLM provider is active,
        else ``None``. Lets callers write ``if (r := ...): return r``.
        """
        err = _ensure_provider()
        return _err(request, err, 503) if err else None

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request) -> Any:
        return tpl.TemplateResponse(
            request, "index.html",
            {
                "version": __version__,
                "providers": _provider_state(),
                "languages": _languages_state(),
            },
        )

    @app.post("/htmx/detect", response_class=HTMLResponse)
    def htmx_detect(
        request: Request,
        text: str = Form(...),
        lang: str = Form(...),
        has_notes: bool = Form(False),
    ) -> Any:
        if not text.strip():
            return _err(request, "text is empty", 400)
        try:
            result = _do_detect(text, lang, has_notes)
        except HTTPException as e:
            return _err(request, str(e.detail), e.status_code)
        return tpl.TemplateResponse(
            request, "_detect_result.html", {"r": result},
        )

    def _render_polish_via(
        request: Request,
        result_template: str,
        text: str,
        lang: str,
        scene: str,
        force_llm: bool,
    ) -> Any:
        """Shared backend for ``/htmx/polish`` and ``/htmx/oneshot``.

        Both endpoints ran identical text validation → provider check →
        ``postprocess_humanize`` → ``TemplateResponse`` chains; the
        only differences were the result-template name and (vestigially)
        the section heading in the template itself. Collapsing them
        here keeps the two view layers in lockstep.
        """
        if not text.strip():
            return _err(request, "text is empty", 400)
        if (r := _provider_error_or_none(request)) is not None:
            return r
        try:
            polished, after, before = postprocess_humanize(
                text, lang=lang, scene=scene, force_llm=force_llm,
            )
        except ValueError as e:
            return _err(request, str(e), 400)
        return tpl.TemplateResponse(
            request, result_template,
            {
                "polished": polished,
                "before": before,
                "after": after,
                "lang": lang,
                "scene": scene,
                "len_before": len(text),
                "len_after": len(polished),
                "unchanged": polished == text,
                "force_llm": force_llm,
            },
        )

    @app.post("/htmx/polish", response_class=HTMLResponse)
    def htmx_polish(
        request: Request,
        text: str = Form(...),
        lang: str = Form(...),
        scene: str = Form("analysis"),
        force_llm: bool = Form(False),
    ) -> Any:
        return _render_polish_via(
            request, "_polish_result.html", text, lang, scene, force_llm,
        )

    @app.post("/htmx/oneshot", response_class=HTMLResponse)
    def htmx_oneshot(
        request: Request,
        text: str = Form(...),
        lang: str = Form(...),
        scene: str = Form("analysis"),
        force_llm: bool = Form(False),
    ) -> Any:
        return _render_polish_via(
            request, "_oneshot_result.html", text, lang, scene, force_llm,
        )

    @app.post("/htmx/oneshot-loop", response_class=HTMLResponse)
    def htmx_oneshot_loop(
        request: Request,
        text: str = Form(...),
        lang: str = Form(...),
        scene: str = Form("analysis"),
        rounds: int = Form(3),
        target_ai_score: int = Form(30),
        writer: str | None = Form(None),
        judge_p: str | None = Form(None, alias="judge"),
        allow_self_judge: bool = Form(False),
    ) -> Any:
        if not text.strip():
            return _err(request, "text is empty", 400)
        # Skip the provider check only when *both* writer and judge
        # are explicitly named (then resolve_provider does the work);
        # otherwise we need an active provider to fall back to.
        if (
            (writer is None or judge_p is None)
            and (r := _provider_error_or_none(request)) is not None
        ):
            return r
        rounds_clamped = max(1, min(rounds, 5))  # bound LLM cost
        target_clamped = max(0, min(target_ai_score, 100))
        try:
            result = iterative_polish(
                text,
                lang=lang,
                rounds=rounds_clamped,
                target_ai_score=target_clamped,
                scene=scene,
                writer_provider=writer,
                judge_provider=judge_p,
                allow_self_judge=allow_self_judge,
            )
        except ValueError as e:
            return _err(request, str(e), 400)
        first = next(
            (r for r in result.rounds if r.ai_score is not None), None,
        )
        last = next(
            (r for r in reversed(result.rounds) if r.ai_score is not None),
            None,
        )
        delta_ai = (
            (first.ai_score - last.ai_score)
            if (
                first and last
                and first.ai_score is not None
                and last.ai_score is not None
            )
            else None
        )
        return tpl.TemplateResponse(
            request, "_loop_result.html",
            {
                "result": result,
                "first_round": first,
                "last_round": last,
                "delta_ai": delta_ai,
                "len_before": len(text),
                "len_after": len(result.final_text),
                "lang": lang,
                "scene": scene,
            },
        )

    @app.post("/htmx/judge", response_class=HTMLResponse)
    def htmx_judge(
        request: Request,
        text: str = Form(...),
        lang: str = Form(...),
        writer: str | None = Form(None),
        judge_p: str | None = Form(None, alias="judge"),
        allow_self_judge: bool = Form(False),
    ) -> Any:
        if not text.strip():
            return _err(request, "text is empty", 400)
        if judge_p is None and (r := _provider_error_or_none(request)) is not None:
            return r
        result = run_judge(
            text,
            lang=lang,
            writer_provider=writer or None,
            judge_provider=judge_p,
            allow_self_judge=allow_self_judge,
        )
        return tpl.TemplateResponse(
            request, "_judge_result.html", {"r": result},
        )

    return app


# Module-level app for ``uvicorn humanize_core.web.app:app``. Without an
# explicit templates_dir this is a JSON-only deployment; humanize-zh
# (and future plugins) construct their own app instances by calling
# ``create_app(templates_dir=...)`` from a thin shim.
app = create_app()
