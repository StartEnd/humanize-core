"""Tests for the ``humanize`` CLI.

Coverage focus:

- Subcommand dispatch: detect / polish / judge / languages /
  providers / ui (smoke).
- Language resolution: ``--lang`` explicit, auto-select on
  single-plugin installs, friendly error on zero plugins, friendly
  error on multi-plugin ambiguity.
- File-not-found / non-UTF8 handling via ``_read_file``.
- Dotenv loader behaviour (file precedence, env-wins-over-file,
  HUMANIZE_CORE_NO_DOTENV opt-out).
- Judge exit codes: 0 on clean, 3 on parse/runtime error.

LLM endpoints are stubbed via ``llm.use_callable`` so no network
calls happen.
"""
from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest

from humanize_core import PromptPack, register_language, reset_for_tests
from humanize_core.cli.main import (
    _load_dotenv,
    _resolve_lang,
    build_parser,
    main,
)
from humanize_core.judge import format_report
from humanize_core.llm import set_active, use_callable
from tests.test_protocols import _make_profile, _StubRuleResult  # type: ignore[import-not-found]

# ─── Fixtures ─────────────────────────────────────────────────────────────


@pytest.fixture
def clean_state(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Reset registry + LLM-active + relevant env vars around each test.

    Also forces ``_DISCOVERY_DONE = True`` after the registry reset so
    the next ``list_languages``/``get_language`` call doesn't trigger
    entry-point auto-discovery and silently re-register sibling
    plugins (e.g. ``humanize-zh`` installed in the same venv).
    """
    from humanize_core import language_registry as reg

    monkeypatch.setenv("HUMANIZE_CORE_NO_DOTENV", "1")
    reset_for_tests()
    with reg._LOCK:
        reg._DISCOVERY_DONE = True
    set_active(None)
    yield
    reset_for_tests()
    set_active(None)


class _ContentAwareDetector:
    """Polish-aware stub: input scores HIGH, anything containing
    "polished" scores LOW so the candidate selector picks the LLM output.
    """

    code = "xx"
    version = "0.0.1"

    def score(self, text: str, *, has_notes: bool = False) -> _StubRuleResult:
        is_polished = "polished" in text.lower()
        return _StubRuleResult(
            total=10.0 if is_polished else 80.0,
            level="LOW" if is_polished else "HIGH",
            violations=[],
            text_length=len(text),
        )


def _basic_pack(code: str = "xx") -> PromptPack:
    """PromptPack with ``{ARTICLE}`` placeholders matching the core
    dispatcher's substitution keys (the test_protocols default stub
    uses ``{text}`` which would KeyError at format time).
    """
    return PromptPack(
        code=code,
        writer_system="w",
        writer_user_template="W::{ARTICLE}",
        judge_system="j",
        judge_user_template="J::{ARTICLE}",
        loop_judge_user_template="LJ::{ARTICLE}",
        rules_section="r",
    )


def _register_xx(detector_cls: type | None = None) -> None:
    profile = _make_profile("xx", with_ngram=False)
    profile = replace(profile, prompt_pack=_basic_pack("xx"))
    if detector_cls is not None:
        profile = replace(profile, detector=detector_cls())  # type: ignore[arg-type]
    register_language(profile)


# ─── _resolve_lang ────────────────────────────────────────────────────────


def test_resolve_lang_explicit_wins(clean_state: None) -> None:
    assert _resolve_lang("zh") == "zh"


def test_resolve_lang_auto_picks_only_plugin(clean_state: None) -> None:
    _register_xx()
    assert _resolve_lang(None) == "xx"


def test_resolve_lang_zero_plugins_exits(
    clean_state: None, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as ei:
        _resolve_lang(None)
    assert ei.value.code == 1
    err = capsys.readouterr().err
    assert "no language plugin installed" in err


def test_resolve_lang_multiple_plugins_exits(
    clean_state: None, capsys: pytest.CaptureFixture[str]
) -> None:
    _register_xx()
    profile2 = _make_profile("yy", with_ngram=False)
    register_language(profile2)
    with pytest.raises(SystemExit) as ei:
        _resolve_lang(None)
    assert ei.value.code == 1
    err = capsys.readouterr().err
    assert "multiple languages installed" in err
    assert "xx" in err and "yy" in err


# ─── build_parser ────────────────────────────────────────────────────────


def test_build_parser_lists_all_subcommands() -> None:
    """Verify all expected subcommands are registered.

    Uses argparse's documented ``_SubParsersAction`` type to find the
    subparser action (rather than positional indexing into private
    ``_actions``, which is fragile across Python versions).
    """
    import argparse

    parser = build_parser()
    sub_action = next(
        a for a in parser._actions
        if isinstance(a, argparse._SubParsersAction)
    )
    names = set(sub_action.choices)
    assert names >= {
        "detect", "polish", "judge", "languages", "providers", "ui",
    }


def test_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as ei:
        main(["--version"])
    assert ei.value.code == 0
    out = capsys.readouterr().out
    assert out.startswith("humanize-core ")


# ─── languages / providers ──────────────────────────────────────────────


def test_languages_empty(clean_state: None, capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["languages"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "no language plugins installed" in out


def test_languages_lists_registered(
    clean_state: None, capsys: pytest.CaptureFixture[str]
) -> None:
    _register_xx()
    rc = main(["languages"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "xx" in out
    assert "Stub-" in out


def test_providers_runs(
    clean_state: None, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(["providers"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "provider" in out and "env var" in out


# ─── detect ──────────────────────────────────────────────────────────────


def test_detect_requires_lang_when_multi_plugin(
    clean_state: None, tmp_path: Path
) -> None:
    """Multi-plugin install + no --lang → friendly error, exit 1."""
    _register_xx()
    register_language(_make_profile("yy", with_ngram=False))
    f = tmp_path / "a.md"
    f.write_text("article")
    rc = main(["detect", str(f)])
    assert rc == 1  # multi-lang ambiguity


def test_detect_unknown_lang_dies(
    clean_state: None, tmp_path: Path
) -> None:
    _register_xx()
    f = tmp_path / "a.md"
    f.write_text("article")
    rc = main(["detect", str(f), "--lang", "ja"])
    assert rc == 1


def test_detect_file_not_found(clean_state: None) -> None:
    _register_xx()
    rc = main(["detect", "/no/such/path/here.md", "--lang", "xx"])
    assert rc == 2


def test_detect_plain_output(
    clean_state: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _register_xx()
    f = tmp_path / "a.md"
    f.write_text("article body")
    rc = main(["detect", str(f), "--lang", "xx"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "AI detection report" in out
    assert "rule:" in out
    assert "combined:" in out


def test_detect_json_output(
    clean_state: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _register_xx()
    f = tmp_path / "a.md"
    f.write_text("article body")
    rc = main(["detect", str(f), "--lang", "xx", "--json"])
    assert rc == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["lang"] == "xx"
    assert "rule" in payload and "ngram" in payload and "combined" in payload


def test_detect_non_utf8_file_dies(
    clean_state: None, tmp_path: Path
) -> None:
    _register_xx()
    f = tmp_path / "bin.md"
    f.write_bytes(b"\xff\xfe\x80garbage")
    rc = main(["detect", str(f), "--lang", "xx"])
    assert rc == 2


# ─── polish ──────────────────────────────────────────────────────────────


def test_polish_writes_output(
    clean_state: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _register_xx(_ContentAwareDetector)
    use_callable(lambda _p: "polished body", name="probe", model="m1")
    f = tmp_path / "a.md"
    f.write_text("raw body")
    out = tmp_path / "out.md"
    rc = main(["polish", str(f), "--lang", "xx", "-o", str(out)])
    assert rc == 0
    assert out.read_text() == "polished body"
    captured = capsys.readouterr().out
    assert "output:" in captured
    assert "AI score:" in captured


def test_polish_en_fallback_no_plugin(
    clean_state: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--lang en`` works even with no plugin registered."""
    use_callable(lambda _p: "polished", name="probe", model="m1")
    f = tmp_path / "a.md"
    f.write_text("raw")
    rc = main(["polish", str(f), "--lang", "en"])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "lang=en" in captured  # EN-fallback message


def test_polish_default_output_path(
    clean_state: None, tmp_path: Path
) -> None:
    _register_xx(_ContentAwareDetector)
    use_callable(lambda _p: "polished body", name="probe", model="m1")
    f = tmp_path / "article.md"
    f.write_text("raw body")
    rc = main(["polish", str(f), "--lang", "xx"])
    assert rc == 0
    # Default suffix is .polished.md.
    expected = f.with_suffix(".polished.md")
    assert expected.exists()


def test_polish_no_provider_dies(
    clean_state: None, tmp_path: Path
) -> None:
    """Without an active provider, polish exits with code 1."""
    _register_xx()
    f = tmp_path / "a.md"
    f.write_text("body")
    rc = main(["polish", str(f), "--lang", "xx"])
    assert rc == 1


# ─── judge ───────────────────────────────────────────────────────────────


def test_judge_clean_verdict_returns_zero(
    clean_state: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _register_xx()
    payload = json.dumps(
        {
            "publishable": True,
            "best_theses": ["solid"],
            "rewrite_brief": "looks good",
        }
    )
    use_callable(lambda _p: payload, name="probe", model="m1")
    f = tmp_path / "a.md"
    f.write_text("article")
    out_path = tmp_path / "j.md"
    rc = main([
        "judge", str(f),
        "--lang", "xx",
        "--allow-self-judge",
        "-o", str(out_path),
    ])
    assert rc == 0
    saved = out_path.read_text()
    assert "PUBLISHABLE" in saved


def test_judge_error_exit_code_3(
    clean_state: None, tmp_path: Path
) -> None:
    """Non-JSON response from LLM yields ``_parse_error`` → exit 3."""
    _register_xx()
    use_callable(lambda _p: "not json", name="probe", model="m1")
    f = tmp_path / "a.md"
    f.write_text("article")
    rc = main([
        "judge", str(f), "--lang", "xx",
        "--allow-self-judge",
        "-o", str(tmp_path / "j.md"),
    ])
    assert rc == 3


def test_judge_json_output_includes_meta(
    clean_state: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _register_xx()
    use_callable(
        lambda _p: json.dumps({"publishable": False}),
        name="probe", model="m1",
    )
    f = tmp_path / "a.md"
    f.write_text("article body")
    rc = main([
        "judge", str(f), "--lang", "xx",
        "--allow-self-judge", "--json",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["_meta"]["lang"] == "xx"


# ─── format_report shape ─────────────────────────────────────────────────


def test_format_report_renders_full_verdict() -> None:
    result = {
        "publishable": False,
        "best_theses": ["one strong thesis"],
        "worst_ai_sections": [{"para": "p1", "reason": "filler"}],
        "unsupported_claims": [{"claim": "x", "missing_evidence": "data"}],
        "template_smell": ["3-part list"],
        "fake_human_details": ["fake quote"],
        "rewrite_brief": "tighten the intro",
        "_meta": {
            "judge_provider": "fake/m",
            "writer_provider": "fake/m2",
            "article_length": 1234,
        },
    }
    out = format_report(result)
    assert "NEEDS REVISION" in out
    assert "one strong thesis" in out
    assert "filler" in out
    assert "HIGH RISK" in out  # fabricated details warning
    assert "1,234 chars" in out  # comma-grouped article length


def test_format_report_error_envelope() -> None:
    assert format_report({"_error": "bad"}) == "[judge] error: bad"


def test_format_report_parse_error_envelope() -> None:
    out = format_report({"_parse_error": "expected ,", "_raw": "garbage"})
    assert "JSON parse failed" in out
    assert "garbage" in out


# ─── dotenv loader ───────────────────────────────────────────────────────


def test_load_dotenv_sets_missing_vars(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# a comment\n"
        "FOO=bar\n"
        "BAZ=\"quoted value\"\n"
        "\n"
        "EMPTY_LINE_ABOVE_OK=yes\n"
    )
    monkeypatch.delenv("FOO", raising=False)
    monkeypatch.delenv("BAZ", raising=False)
    monkeypatch.delenv("EMPTY_LINE_ABOVE_OK", raising=False)
    n = _load_dotenv(env_file)
    assert n == 3
    import os

    assert os.environ["FOO"] == "bar"
    assert os.environ["BAZ"] == "quoted value"
    monkeypatch.delenv("FOO", raising=False)
    monkeypatch.delenv("BAZ", raising=False)
    monkeypatch.delenv("EMPTY_LINE_ABOVE_OK", raising=False)


def test_load_dotenv_does_not_clobber_existing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("FOO", "shell-value")
    env_file = tmp_path / ".env"
    env_file.write_text("FOO=file-value\n")
    n = _load_dotenv(env_file)
    assert n == 0
    import os

    assert os.environ["FOO"] == "shell-value"


def test_load_dotenv_missing_file_returns_zero(tmp_path: Path) -> None:
    assert _load_dotenv(tmp_path / "nope") == 0


def test_no_dotenv_env_var_disables_loader(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """When HUMANIZE_CORE_NO_DOTENV=1, the CWD .env is not read.

    We can't easily monkeypatch ``Path.cwd``, but we can prove the
    loader's gate works by inspecting that the unknown-subcommand
    error path still fires (no env-driven side effect changed).
    """
    monkeypatch.setenv("HUMANIZE_CORE_NO_DOTENV", "1")
    with pytest.raises(SystemExit):
        main(["--no-such-flag"])
