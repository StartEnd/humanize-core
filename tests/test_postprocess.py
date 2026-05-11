"""Tests for the language-agnostic postprocess pipeline.

Coverage focus:

- Profile/lang resolution (same matrix as judge.py — should behave
  identically).
- EN fallback path (no plugin): LLM-only polish, no detector calls,
  scores are ``None``.
- Plugin path: detector → publish-threshold gate → LLM polish →
  candidate selection → re-score.
- ``writer_prompt_builder`` precedence over ``writer_user_template``.
- Deterministic-cleanup fallback when the LLM fails.
- Number-backtick scrub is applied regardless of language.
- Protected spans (quotes, inline code) are not mangled by
  replacements.

LLM calls go through ``CallableProvider`` for full determinism.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from humanize_core import PromptPack, register_language, reset_for_tests
from humanize_core.language_registry import UnknownLanguage
from humanize_core.llm import set_active
from humanize_core.llm.callable_provider import CallableProvider
from humanize_core.postprocess import (
    _build_writer_prompt,
    _deterministic_cleanup,
    _protect_spans,
    _resolve_profile,
    _restore_spans,
    _strip_number_backticks,
    postprocess_humanize,
)
from humanize_core.prompt import POSTPROCESS_PROMPT_EN
from tests.test_protocols import _make_profile, _StubRuleResult  # type: ignore[import-not-found]

# ─── Fixtures ─────────────────────────────────────────────────────────────


@pytest.fixture
def clean_registry():
    reset_for_tests()
    yield
    reset_for_tests()


@pytest.fixture
def clean_llm_active():
    set_active(None)
    yield
    set_active(None)


def _provider(name: str, fn) -> CallableProvider:  # type: ignore[no-untyped-def]
    return CallableProvider(fn, name=name, model="m1")


# ─── Profile + writer-prompt builder helpers ─────────────────────────────


def _profile_with_pack(code: str, pack: PromptPack):  # type: ignore[no-untyped-def]
    """Build a stub profile and swap its prompt_pack."""
    base = _make_profile(code)
    return replace(base, prompt_pack=pack)


def _basic_pack(code: str) -> PromptPack:
    return PromptPack(
        code=code,
        writer_system="w",
        writer_user_template="W::{ARTICLE}",
        judge_system="j",
        judge_user_template="J::{ARTICLE}",
        loop_judge_user_template="L::{ARTICLE}",
        rules_section="r",
    )


# ─── _resolve_profile (parity with judge.py) ─────────────────────────────


def test_resolve_profile_profile_only(clean_registry: None) -> None:
    p = _make_profile("xx")
    out, code = _resolve_profile(p, None)
    assert out is p and code == "xx"


def test_resolve_profile_en_no_plugin_returns_none(clean_registry: None) -> None:
    out, code = _resolve_profile(None, "en")
    assert out is None and code == "en"


def test_resolve_profile_unknown_lang_raises(clean_registry: None) -> None:
    with pytest.raises(UnknownLanguage):
        _resolve_profile(None, "ja")


def test_resolve_profile_neither_raises() -> None:
    with pytest.raises(ValueError, match="provide either"):
        _resolve_profile(None, None)


# ─── Protected spans ──────────────────────────────────────────────────────


def test_protect_and_restore_round_trip() -> None:
    s = 'foo "bar" baz `code` qux 「中文」 end'
    protected, spans = _protect_spans(s)
    assert "bar" not in protected
    assert "code" not in protected
    assert "中文" not in protected
    assert _restore_spans(protected, spans) == s


def test_replacements_skip_protected_spans() -> None:
    """A pair that would otherwise wipe a quoted word must not fire."""
    profile = _make_profile("xx")
    # Inject a replacement that targets a word inside protected spans.

    class _Repl:
        code = "xx"

        def ordered_pairs(self) -> tuple[tuple[str, str], ...]:
            return (("bar", "QUUX"),)

    profile = replace(profile, replacements=_Repl())  # type: ignore[arg-type]
    text = 'foo "bar" bar tail'
    cleaned = _deterministic_cleanup(text, profile=profile)
    # Quoted "bar" survives; bare bar is replaced.
    assert cleaned == 'foo "bar" QUUX tail'


# ─── Number-backtick scrubbing ────────────────────────────────────────────


@pytest.mark.parametrize(
    ("inp", "expected"),
    [
        ("growth was `78%` last year", "growth was 78% last year"),
        ("total `47,594` users", "total 47,594 users"),
        ("at `2026-04-08` we shipped", "at 2026-04-08 we shipped"),
        ("`>5%` of cases", ">5% of cases"),
        # Legit code-spans must survive.
        ("see `robots.txt` for rules", "see `robots.txt` for rules"),
        ("update `<meta>` tag", "update `<meta>` tag"),
    ],
)
def test_strip_number_backticks(inp: str, expected: str) -> None:
    assert _strip_number_backticks(inp) == expected


# ─── _build_writer_prompt routing ─────────────────────────────────────────


def test_build_writer_prompt_no_profile_uses_en_fallback() -> None:
    out = _build_writer_prompt(None, "BODY", [], scene="x", aggressive=False)
    assert out == POSTPROCESS_PROMPT_EN.format(ARTICLE="BODY")


def test_build_writer_prompt_template_path() -> None:
    profile = _profile_with_pack("xx", _basic_pack("xx"))
    out = _build_writer_prompt(profile, "BODY", [], scene="x", aggressive=False)
    assert out == "W::BODY"


def test_build_writer_prompt_calls_plugin_builder_when_present() -> None:
    seen: dict[str, Any] = {}

    def _builder(*, article: str, violations: list[Any], scene: str, aggressive: bool) -> str:
        seen.update(
            article=article, violations=list(violations), scene=scene, aggressive=aggressive
        )
        return f"BUILT::{scene}::agg={aggressive}::{article}"

    pack = PromptPack(
        code="xx",
        writer_system="w",
        writer_user_template="UNUSED::{ARTICLE}",
        judge_system="j",
        judge_user_template="J::{ARTICLE}",
        loop_judge_user_template="L::{ARTICLE}",
        rules_section="r",
        writer_prompt_builder=_builder,
    )
    profile = _profile_with_pack("xx", pack)
    out = _build_writer_prompt(
        profile, "BODY", ["v1", "v2"], scene="essay", aggressive=True
    )
    assert out == "BUILT::essay::agg=True::BODY"
    assert seen["scene"] == "essay" and seen["aggressive"] is True
    assert seen["violations"] == ["v1", "v2"]


# ─── EN no-plugin fallback flow ───────────────────────────────────────────


def test_postprocess_en_fallback_polishes_and_strips_backticks(
    clean_registry: None, clean_llm_active: None
) -> None:
    """No profile, ``lang='en'``, LLM returns text with stray number
    backticks — the framework cleans them.
    """
    captured: list[str] = []

    def _llm(p: str) -> str:
        captured.append(p)
        return "polished version with `42%` of users"

    polished, after, before = postprocess_humanize(
        "raw article body",
        lang="en",
        provider=_provider("fake-en", _llm),
    )
    assert after is None and before is None
    assert polished == "polished version with 42% of users"
    # The EN fallback template was rendered.
    assert captured == [POSTPROCESS_PROMPT_EN.format(ARTICLE="raw article body")]


def test_postprocess_en_fallback_llm_failure_returns_scrubbed_input(
    clean_registry: None, clean_llm_active: None
) -> None:
    """LLM crashes → return the raw article with number-backtick scrub
    applied. Never re-raise into the caller's pipeline.
    """

    def _llm(_p: str) -> str:
        raise RuntimeError("simulated")

    article = "we hit `78%` adoption"
    polished, after, before = postprocess_humanize(
        article, lang="en", provider=_provider("broken", _llm)
    )
    assert after is None and before is None
    assert polished == "we hit 78% adoption"


def test_postprocess_unknown_lang_raises_valueerror(
    clean_registry: None, clean_llm_active: None
) -> None:
    """Unknown lang surfaces a clean ValueError (no LLM call)."""
    with pytest.raises(ValueError):
        postprocess_humanize("body", lang="ja")


# ─── Plugin-path: publish-threshold gate ─────────────────────────────────


class _LowScoreDetector:
    """Detector that always returns a publishable score."""

    code = "xx"
    version = "0.0.1"

    def score(self, text: str, *, has_notes: bool = False) -> _StubRuleResult:
        return _StubRuleResult(total=10.0, level="LOW", text_length=len(text))


def test_postprocess_skips_llm_when_already_publishable(
    clean_registry: None, clean_llm_active: None
) -> None:
    """Low rule score + no violations + no ngram-signal → no LLM call,
    returns original. (The stub ngram from _make_profile reports a
    default 50.0 ai_probability, which would clear the combined gate;
    using ``with_ngram=False`` exercises the rule-only publish path.)
    """
    profile = _make_profile("xx", with_ngram=False)
    profile = replace(
        profile,
        detector=_LowScoreDetector(),  # type: ignore[arg-type]
        prompt_pack=_basic_pack("xx"),
    )

    called: list[str] = []

    def _llm(p: str) -> str:
        called.append(p)
        return "should not be used"

    polished, after, before = postprocess_humanize(
        "clean article",
        profile=profile,
        provider=_provider("never", _llm),
    )
    assert called == []
    assert polished == "clean article"
    # Publish-gate semantics (preserved from humanize_zh.postprocess): the
    # article did not change, so ``before`` is None and the current score
    # goes in the ``after`` slot.
    assert before is None
    assert after is not None and after.total == 10.0


def test_postprocess_force_llm_overrides_publish_threshold(
    clean_registry: None, clean_llm_active: None
) -> None:
    """``force_llm=True`` ignores the publish-threshold short-circuit."""
    profile = _make_profile("xx")
    profile = replace(
        profile,
        detector=_LowScoreDetector(),  # type: ignore[arg-type]
        prompt_pack=_basic_pack("xx"),
    )

    called: list[str] = []

    def _llm(p: str) -> str:
        called.append(p)
        return "rewritten"

    polished, _, _ = postprocess_humanize(
        "clean article",
        profile=profile,
        provider=_provider("yes-call", _llm),
        force_llm=True,
    )
    assert len(called) == 1
    assert polished == "rewritten"


# ─── Plugin-path: LLM failure falls back to deterministic cleanup ────────


class _HighScoreDetector:
    """Detector that reports a clearly-AI score to force the LLM path."""

    code = "xx"
    version = "0.0.1"

    def score(self, text: str, *, has_notes: bool = False) -> _StubRuleResult:
        return _StubRuleResult(
            total=80.0,
            level="HIGH",
            violations=[],
            text_length=len(text),
        )


def test_postprocess_llm_failure_runs_deterministic_cleanup(
    clean_registry: None, clean_llm_active: None
) -> None:
    profile = _make_profile("xx")

    class _Repl:
        code = "xx"

        def ordered_pairs(self) -> tuple[tuple[str, str], ...]:
            return (("foo", "BAR"),)

    profile = replace(
        profile,
        detector=_HighScoreDetector(),  # type: ignore[arg-type]
        replacements=_Repl(),  # type: ignore[arg-type]
        prompt_pack=_basic_pack("xx"),
    )

    def _llm(_p: str) -> str:
        raise RuntimeError("down")

    polished, after, before = postprocess_humanize(
        "foo and foo again",
        profile=profile,
        provider=_provider("broken", _llm),
    )
    assert polished == "BAR and BAR again"
    assert before is not None and after is not None
    assert before.total == 80.0


def test_postprocess_uses_plugin_builder_when_provided(
    clean_registry: None, clean_llm_active: None
) -> None:
    """The full pipeline must pass ``scene`` / ``aggressive`` through to
    the plugin's builder.
    """
    seen: dict[str, Any] = {}

    def _builder(*, article: str, violations: list[Any], scene: str, aggressive: bool) -> str:
        seen.update(scene=scene, aggressive=aggressive)
        return f"PROMPT::{article}"

    pack = PromptPack(
        code="xx",
        writer_system="w",
        writer_user_template="UNUSED",
        judge_system="j",
        judge_user_template="J::{ARTICLE}",
        loop_judge_user_template="L::{ARTICLE}",
        rules_section="r",
        writer_prompt_builder=_builder,
    )
    profile = _make_profile("xx")
    profile = replace(
        profile,
        detector=_HighScoreDetector(),  # type: ignore[arg-type]
        prompt_pack=pack,
    )

    called: list[str] = []

    def _llm(p: str) -> str:
        called.append(p)
        return "OK"

    postprocess_humanize(
        "body",
        profile=profile,
        scene="essay",
        force_llm=True,
        provider=_provider("yes", _llm),
    )
    assert seen == {"scene": "essay", "aggressive": True}
    assert called == ["PROMPT::body"]


# ─── Plugin-path: registry lookup via lang= ──────────────────────────────


def test_postprocess_lang_lookup_uses_registered_profile(
    clean_registry: None, clean_llm_active: None
) -> None:
    profile = _make_profile("xx", with_ngram=False)
    profile = replace(
        profile,
        detector=_LowScoreDetector(),  # type: ignore[arg-type]
        prompt_pack=_basic_pack("xx"),
    )
    register_language(profile)

    polished, after, before = postprocess_humanize(
        "anything",
        lang="xx",
        provider=_provider("ok", lambda _p: "unused"),
    )
    # Low score → publish gate fires, returns original; ``after`` carries
    # the unchanged-article score, ``before`` is None (no rewrite).
    assert polished == "anything"
    assert before is None
    assert after is not None and after.total == 10.0


def test_postprocess_profile_lang_mismatch_raises() -> None:
    profile = _make_profile("xx")
    with pytest.raises(ValueError, match="profile.code='xx' but lang='yy'"):
        postprocess_humanize("body", profile=profile, lang="yy")
