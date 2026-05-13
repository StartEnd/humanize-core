"""Tests for the language-agnostic FastAPI web layer.

Coverage focus:

- ``/health`` and ``/api/languages`` / ``/api/providers`` smoke
  tests — these are framework-only endpoints that must not depend
  on any registered plugin.
- ``/api/detect`` / ``/api/polish`` / ``/api/judge`` registry-driven
  routing: ``lang=`` resolves to a registered profile; unknown
  lang returns 400.
- HTMX endpoints registered iff ``templates_dir`` is provided.
- ``_security`` middleware: auth on/off, rate-limit on/off, public
  paths bypass, header vs query token, ``Retry-After`` plumbed.

LLM-touching endpoints stub the active provider via
``llm.use_callable``.
"""
from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from humanize_core import (
    PromptPack,
    register_language,
    reset_for_tests,
)
from humanize_core.llm import set_active, use_callable
from humanize_core.web import (
    AbuseControlConfig,
    create_app,
)
from tests.test_protocols import (  # type: ignore[import-not-found]
    _make_profile,
    _StubRuleResult,
)


class _ContentAwareDetector:
    """Detector that scores raw input HIGH and polished output LOW.

    Needed because the postprocess pipeline runs ``_best_candidate``
    over ``[article, cleanup(article), polished, cleanup(polished)]``
    and picks the lowest-scored entry. With a flat-scoring stub the
    selector would deterministically return the *first* candidate
    (the original article), making it impossible to assert that the
    LLM output reached the response.

    Discriminator: any text containing "POLISH" or "polish" scores
    10.0 (LOW); everything else scores 80.0 (HIGH). This is the
    minimum coupling needed to exercise the LLM path through the
    web endpoints without inventing a calibrated detector.
    """

    code = "xx"
    version = "0.0.1"

    def score(self, text: str, *, has_notes: bool = False) -> _StubRuleResult:
        is_polished = "polish" in text.lower()
        total = 10.0 if is_polished else 80.0
        return _StubRuleResult(
            total=total,
            level="LOW" if is_polished else "HIGH",
            violations=[],
            text_length=len(text),
        )


# ─── Fixtures ─────────────────────────────────────────────────────────────


@pytest.fixture
def clean_state(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Reset registry + LLM-active around each test and isolate env.

    Also forces ``_DISCOVERY_DONE = True`` after the registry reset so
    the next ``list_languages``/``get_language`` call doesn't trigger
    entry-point auto-discovery and silently re-register sibling
    plugins (e.g. ``humanize-zh`` installed in the same venv).
    """
    from humanize_core import language_registry as reg

    monkeypatch.delenv("HUMANIZE_CORE_WEB_TOKEN", raising=False)
    monkeypatch.delenv("HUMANIZE_CORE_WEB_RATE_LIMIT_PER_MINUTE", raising=False)
    reset_for_tests()
    with reg._LOCK:
        reg._DISCOVERY_DONE = True
    set_active(None)
    yield
    reset_for_tests()
    set_active(None)


def _make_test_profile(code: str = "xx"):  # type: ignore[no-untyped-def]
    """Build a stub profile with a usable writer/judge template."""
    pack = PromptPack(
        code=code,
        writer_system="w",
        writer_user_template="W::{ARTICLE}",
        judge_system="j",
        judge_user_template="J::{ARTICLE}",
        loop_judge_user_template="LJ::{ARTICLE}",
        rules_section="r",
    )
    profile = _make_profile(code, with_ngram=False)
    return replace(profile, prompt_pack=pack)


@pytest.fixture
def templates_dir(tmp_path: Path) -> Path:
    """Build a minimal templates dir matching the contract template names."""
    d = tmp_path / "tpl"
    d.mkdir()
    # Each template echoes its name + a couple of bindings so tests can
    # assert that the right one was picked.
    (d / "index.html").write_text("INDEX v={{ version }}")
    (d / "_detect_result.html").write_text(
        "DETECT lang={{ r.lang }} rule={{ r.rule.probability }}"
    )
    (d / "_polish_result.html").write_text(
        "POLISH polished={{ polished }} unchanged={{ unchanged }}"
    )
    (d / "_oneshot_result.html").write_text("ONESHOT polished={{ polished }}")
    (d / "_loop_result.html").write_text(
        "LOOP rounds={{ result.rounds | length }} stop={{ result.stopped_reason }}"
    )
    (d / "_judge_result.html").write_text(
        "JUDGE publishable={{ r.publishable }} error={{ r._error or '' }}"
    )
    (d / "_error.html").write_text("ERROR {{ message }}")
    return d


# ─── /health and metadata endpoints ──────────────────────────────────────


def test_health_endpoint_returns_ok(clean_state: None) -> None:
    app = create_app()
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "version" in body


def test_api_languages_lists_registered_profiles(clean_state: None) -> None:
    register_language(_make_test_profile("xx"))
    register_language(_make_test_profile("yy"))
    app = create_app()
    client = TestClient(app)
    resp = client.get("/api/languages")
    assert resp.status_code == 200
    body = resp.json()
    assert set(body["codes"]) == {"xx", "yy"}
    rows = {r["code"]: r for r in body["rows"]}
    assert rows["xx"]["has_ngram"] is False
    assert rows["xx"]["display_name"].startswith("Stub-")


def test_api_languages_empty_when_no_plugins(clean_state: None) -> None:
    app = create_app()
    client = TestClient(app)
    body = client.get("/api/languages").json()
    assert body["codes"] == []
    assert body["rows"] == []


def test_api_providers_returns_state(clean_state: None) -> None:
    app = create_app()
    client = TestClient(app)
    resp = client.get("/api/providers")
    assert resp.status_code == 200
    body = resp.json()
    assert "rows" in body and "available" in body


# ─── /api/detect ─────────────────────────────────────────────────────────


def test_api_detect_routes_by_lang(clean_state: None) -> None:
    register_language(_make_test_profile("xx"))
    app = create_app()
    client = TestClient(app)
    resp = client.post(
        "/api/detect", data={"text": "hello world", "lang": "xx"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["lang"] == "xx"
    assert body["chars"] == len("hello world")
    assert "probability" in body["rule"]
    assert "probability" in body["combined"]
    assert body["ngram"]["available"] is False


def test_api_detect_empty_text_returns_400(clean_state: None) -> None:
    register_language(_make_test_profile("xx"))
    app = create_app()
    client = TestClient(app)
    resp = client.post("/api/detect", data={"text": "   ", "lang": "xx"})
    assert resp.status_code == 400
    assert "empty" in resp.json()["detail"]


def test_api_detect_unknown_lang_returns_400(clean_state: None) -> None:
    app = create_app()
    client = TestClient(app)
    resp = client.post("/api/detect", data={"text": "body", "lang": "ja"})
    assert resp.status_code == 400


def test_api_detect_missing_lang_returns_422(clean_state: None) -> None:
    """``lang`` is required (no default); FastAPI emits 422 for missing
    form fields, which we want — silent default-to-zh would obscure
    bugs in caller code.
    """
    app = create_app()
    client = TestClient(app)
    resp = client.post("/api/detect", data={"text": "body"})
    assert resp.status_code == 422


# ─── /api/polish ─────────────────────────────────────────────────────────


def test_api_polish_returns_polished_text(clean_state: None) -> None:
    profile = replace(_make_test_profile("xx"), detector=_ContentAwareDetector())  # type: ignore[arg-type]
    register_language(profile)
    use_callable(lambda _p: "POLISHED body", name="probe", model="m1")
    app = create_app()
    client = TestClient(app)
    resp = client.post(
        "/api/polish",
        data={"text": "raw body", "lang": "xx"},
    )
    assert resp.status_code == 200
    body = resp.json()
    # Content-aware detector scores "raw body" HIGH (80) and the LLM
    # output "POLISHED body" LOW (10), so candidate selection picks
    # the LLM output.
    assert body["polished"] == "POLISHED body"
    assert body["lang"] == "xx"
    assert body["chars"]["after"] == len("POLISHED body")


def test_api_polish_503_when_no_provider(clean_state: None) -> None:
    register_language(_make_test_profile("xx"))
    app = create_app()
    client = TestClient(app)
    resp = client.post(
        "/api/polish", data={"text": "body", "lang": "xx"},
    )
    assert resp.status_code == 503
    assert "LLM" in resp.json()["detail"]


def test_api_polish_unknown_lang_propagates_as_400(clean_state: None) -> None:
    use_callable(lambda _p: "x", name="probe", model="m1")
    app = create_app()
    client = TestClient(app)
    resp = client.post(
        "/api/polish", data={"text": "body", "lang": "ja"},
    )
    assert resp.status_code == 400


# ─── /api/judge ──────────────────────────────────────────────────────────


def test_api_judge_returns_verdict_envelope(clean_state: None) -> None:
    register_language(_make_test_profile("xx"))
    use_callable(
        lambda _p: json.dumps(
            {
                "publishable": True,
                "worst_ai_sections": [],
                "best_theses": ["solid"],
                "rewrite_brief": "ok",
            }
        ),
        name="probe", model="m1",
    )
    app = create_app()
    client = TestClient(app)
    resp = client.post(
        "/api/judge",
        data={"text": "article body", "lang": "xx", "allow_self_judge": "true"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["publishable"] is True
    assert body["_meta"]["lang"] == "xx"


def test_api_judge_503_when_no_provider_and_no_judge_arg(
    clean_state: None,
) -> None:
    register_language(_make_test_profile("xx"))
    app = create_app()
    client = TestClient(app)
    resp = client.post(
        "/api/judge", data={"text": "body", "lang": "xx"},
    )
    assert resp.status_code == 503


# ─── HTMX endpoints (templates_dir wired) ───────────────────────────────


def test_index_route_only_present_with_templates(
    clean_state: None, templates_dir: Path
) -> None:
    """Without ``templates_dir``, GET / should 404; with it, render the
    index template.
    """
    app_no_tpl = create_app()
    client_no_tpl = TestClient(app_no_tpl)
    assert client_no_tpl.get("/").status_code == 404

    app_with_tpl = create_app(templates_dir=templates_dir)
    client_with_tpl = TestClient(app_with_tpl)
    resp = client_with_tpl.get("/")
    assert resp.status_code == 200
    assert resp.text.startswith("INDEX v=")


def test_htmx_detect_renders_template(
    clean_state: None, templates_dir: Path
) -> None:
    register_language(_make_test_profile("xx"))
    app = create_app(templates_dir=templates_dir)
    client = TestClient(app)
    resp = client.post(
        "/htmx/detect", data={"text": "body", "lang": "xx"},
    )
    assert resp.status_code == 200
    assert "DETECT lang=xx" in resp.text


def test_htmx_detect_unknown_lang_renders_error(
    clean_state: None, templates_dir: Path
) -> None:
    app = create_app(templates_dir=templates_dir)
    client = TestClient(app)
    resp = client.post(
        "/htmx/detect", data={"text": "body", "lang": "ja"},
    )
    assert resp.status_code == 400
    assert resp.text.startswith("ERROR ")


def test_htmx_polish_renders_template(
    clean_state: None, templates_dir: Path
) -> None:
    profile = replace(_make_test_profile("xx"), detector=_ContentAwareDetector())  # type: ignore[arg-type]
    register_language(profile)
    use_callable(lambda _p: "polished body", name="probe", model="m1")
    app = create_app(templates_dir=templates_dir)
    client = TestClient(app)
    resp = client.post(
        "/htmx/polish",
        data={"text": "raw body", "lang": "xx"},
    )
    assert resp.status_code == 200
    assert "POLISH polished=polished body" in resp.text


def test_htmx_judge_renders_template(
    clean_state: None, templates_dir: Path
) -> None:
    register_language(_make_test_profile("xx"))
    use_callable(
        lambda _p: json.dumps({"publishable": False, "rewrite_brief": "tweak"}),
        name="probe", model="m1",
    )
    app = create_app(templates_dir=templates_dir)
    client = TestClient(app)
    resp = client.post(
        "/htmx/judge",
        data={"text": "body", "lang": "xx", "allow_self_judge": "true"},
    )
    assert resp.status_code == 200
    assert "JUDGE publishable=False" in resp.text


def test_htmx_oneshot_renders_template(
    clean_state: None, templates_dir: Path
) -> None:
    profile = replace(_make_test_profile("xx"), detector=_ContentAwareDetector())  # type: ignore[arg-type]
    register_language(profile)
    use_callable(lambda _p: "polished", name="probe", model="m1")
    app = create_app(templates_dir=templates_dir)
    client = TestClient(app)
    resp = client.post(
        "/htmx/oneshot", data={"text": "raw", "lang": "xx"},
    )
    assert resp.status_code == 200
    assert "ONESHOT polished=polished" in resp.text


def test_htmx_oneshot_loop_renders_template(
    clean_state: None, templates_dir: Path
) -> None:
    """End-to-end iterative endpoint: writer and judge must be distinct
    providers; we use header-style provider lookup via ``writer=`` /
    ``judge=`` form fields plus the active fallback.
    """
    register_language(_make_test_profile("xx"))
    # Both writer and judge resolve via the active provider; use
    # ``allow_self_judge=true`` to bypass collusion.
    use_callable(
        lambda _p: json.dumps(
            {"ai_score": 10, "tells": [], "verdict": "HUMAN_LIKE"}
        ),
        name="probe", model="m1",
    )
    app = create_app(templates_dir=templates_dir)
    client = TestClient(app)
    resp = client.post(
        "/htmx/oneshot-loop",
        data={
            "text": "raw body",
            "lang": "xx",
            "rounds": "1",
            "target_ai_score": "30",
            "allow_self_judge": "true",
        },
    )
    assert resp.status_code == 200
    assert "LOOP rounds=1" in resp.text
    assert "stop=target_reached" in resp.text


def test_htmx_polish_error_template_on_empty_text(
    clean_state: None, templates_dir: Path
) -> None:
    register_language(_make_test_profile("xx"))
    app = create_app(templates_dir=templates_dir)
    client = TestClient(app)
    resp = client.post(
        "/htmx/polish", data={"text": "   ", "lang": "xx"},
    )
    assert resp.status_code == 400
    assert "ERROR text is empty" in resp.text


def test_templates_dir_does_not_exist_raises(
    clean_state: None, tmp_path: Path
) -> None:
    missing = tmp_path / "no-such-dir"
    with pytest.raises(ValueError, match="templates_dir"):
        create_app(templates_dir=missing)


# ─── Abuse control middleware ────────────────────────────────────────────


def test_auth_disabled_by_default(clean_state: None) -> None:
    app = create_app()
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.get("/api/languages").status_code == 200


def test_auth_blocks_missing_token(clean_state: None) -> None:
    cfg = AbuseControlConfig(token="secret123")
    app = create_app(abuse_control=cfg)
    client = TestClient(app)
    resp = client.get("/api/languages")
    assert resp.status_code == 401
    assert resp.headers["WWW-Authenticate"].startswith("Bearer ")


def test_auth_allows_correct_bearer_header(clean_state: None) -> None:
    cfg = AbuseControlConfig(token="secret123")
    app = create_app(abuse_control=cfg)
    client = TestClient(app)
    resp = client.get(
        "/api/languages", headers={"authorization": "Bearer secret123"},
    )
    assert resp.status_code == 200


def test_auth_allows_query_token(clean_state: None) -> None:
    cfg = AbuseControlConfig(token="abc")
    app = create_app(abuse_control=cfg)
    client = TestClient(app)
    resp = client.get("/api/languages?token=abc")
    assert resp.status_code == 200


def test_auth_rejects_wrong_token(clean_state: None) -> None:
    cfg = AbuseControlConfig(token="abc")
    app = create_app(abuse_control=cfg)
    client = TestClient(app)
    resp = client.get(
        "/api/languages", headers={"authorization": "Bearer wrong"},
    )
    assert resp.status_code == 401


def test_auth_health_bypasses_token(clean_state: None) -> None:
    """``/health`` must remain reachable for uptime probes even when
    auth is enabled.
    """
    cfg = AbuseControlConfig(token="abc")
    app = create_app(abuse_control=cfg)
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200


def test_rate_limit_returns_429_with_retry_after(clean_state: None) -> None:
    cfg = AbuseControlConfig(rate_per_minute=2)
    app = create_app(abuse_control=cfg)
    client = TestClient(app)
    assert client.get("/api/languages").status_code == 200
    assert client.get("/api/languages").status_code == 200
    resp = client.get("/api/languages")
    assert resp.status_code == 429
    assert "Retry-After" in resp.headers
    assert int(resp.headers["Retry-After"]) > 0


def test_config_from_env_reads_core_prefixed_vars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HUMANIZE_CORE_WEB_TOKEN", "envtok")
    monkeypatch.setenv("HUMANIZE_CORE_WEB_RATE_LIMIT_PER_MINUTE", "42")
    cfg = AbuseControlConfig.from_env()
    assert cfg.token == "envtok"
    assert cfg.rate_per_minute == 42
    assert cfg.any_enabled is True


def test_config_from_env_handles_invalid_rate_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HUMANIZE_CORE_WEB_RATE_LIMIT_PER_MINUTE", "not-an-int")
    cfg = AbuseControlConfig.from_env()
    assert cfg.rate_per_minute is None


def test_module_level_app_import_smoke() -> None:
    from humanize_core.web.app import app as module_app
    assert module_app is not None


# ─── python -m humanize_core.web ─────────────────────────────────────────


def test_web_module_main_missing_uvicorn_returns_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without the ``[ui]`` extra, the ``-m humanize_core.web`` launcher
    prints an install hint and exits with code 2.

    We fake the missing dependency by poisoning ``sys.modules["uvicorn"]``
    so the ``import uvicorn`` inside ``main`` raises ``ImportError``.
    """
    import sys

    from humanize_core.web.__main__ import main
    monkeypatch.setitem(sys.modules, "uvicorn", None)
    rc = main(["--host", "127.0.0.1", "--port", "9999"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "uvicorn" in err and "humanize-core[ui]" in err


def test_web_module_main_invokes_uvicorn_run(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The launcher forwards host/port/reload to ``uvicorn.run`` and
    returns 0. We stub ``uvicorn.run`` so the test doesn't bind a
    socket.
    """
    from humanize_core.web import __main__ as webmain

    calls: list[dict] = []

    class _FakeUvicorn:
        @staticmethod
        def run(app: str, **kwargs: object) -> None:
            calls.append({"app": app, **kwargs})

    import sys
    monkeypatch.setitem(sys.modules, "uvicorn", _FakeUvicorn())
    rc = webmain.main(["--host", "0.0.0.0", "--port", "9100", "--reload"])
    assert rc == 0
    assert calls == [{
        "app": "humanize_core.web.app:app",
        "host": "0.0.0.0",
        "port": 9100,
        "reload": True,
    }]
    out = capsys.readouterr().out
    assert "0.0.0.0:9100" in out
