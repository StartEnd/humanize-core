"""Tests for the language-agnostic LLM judge layer.

These tests focus on the *framework* behaviour of ``judge()``:

- Profile-vs-lang resolution (the new ``_resolve_profile`` seam).
- Framework fallback to ``JUDGE_PROMPT_EN`` when ``lang="en"`` and no
  plugin is registered.
- Collusion guard (same writer/judge identity).
- JSON extraction tolerance (markdown fences, prose, bad JSON).
- The 7-field verdict envelope (``_meta`` plumbed correctly).

LLM calls are stubbed through ``CallableProvider`` so the tests have
zero network/IO dependencies and run deterministically.
"""
from __future__ import annotations

import json
from typing import Any

import pytest

from humanize_core import register_language, reset_for_tests
from humanize_core.judge import _parse_json, _resolve_profile, judge
from humanize_core.language_registry import UnknownLanguage
from humanize_core.llm import LLMResponse, set_active
from humanize_core.llm.callable_provider import CallableProvider
from humanize_core.prompt import JUDGE_PROMPT_EN
from tests.test_protocols import _make_profile  # type: ignore[import-not-found]

# ─── Fixtures ─────────────────────────────────────────────────────────────


@pytest.fixture
def clean_registry():
    reset_for_tests()
    yield
    reset_for_tests()


@pytest.fixture
def clean_llm_active():
    """Drop any active provider around the test (set_active(None))."""
    set_active(None)
    yield
    set_active(None)


def _ok_judge_provider(name: str = "fake-judge", model: str = "j1") -> CallableProvider:
    """Provider that returns a valid 7-field JSON verdict."""
    payload = json.dumps(
        {
            "publishable": True,
            "worst_ai_sections": [],
            "unsupported_claims": [],
            "template_smell": [],
            "fake_human_details": [],
            "best_theses": ["clearly written"],
            "rewrite_brief": "no changes needed",
        }
    )

    def _fn(prompt: str) -> str:
        return payload

    return CallableProvider(_fn, name=name, model=model)


def _writer_provider(name: str = "fake-writer", model: str = "w1") -> CallableProvider:
    return CallableProvider(lambda _p: "unused", name=name, model=model)


def _failing_provider() -> CallableProvider:
    def _fn(_p: str) -> str:
        raise RuntimeError("simulated LLM crash")

    return CallableProvider(_fn, name="boom", model="b1")


# ─── _resolve_profile contract ────────────────────────────────────────────


def test_resolve_profile_with_profile_only(clean_registry: None) -> None:
    profile = _make_profile("xx")
    resolved, lang_code = _resolve_profile(profile, None)
    assert resolved is profile
    assert lang_code == "xx"


def test_resolve_profile_with_lang_only_uses_registry(clean_registry: None) -> None:
    profile = _make_profile("xx")
    register_language(profile)
    resolved, lang_code = _resolve_profile(None, "xx")
    assert resolved is profile
    assert lang_code == "xx"


def test_resolve_profile_en_lang_with_no_plugin_returns_none(
    clean_registry: None,
) -> None:
    """The framework guarantees an EN fallback even with zero plugins."""
    resolved, lang_code = _resolve_profile(None, "en")
    assert resolved is None
    assert lang_code == "en"


def test_resolve_profile_unknown_lang_raises(clean_registry: None) -> None:
    """Unknown languages other than ``en`` get no free pass."""
    with pytest.raises(UnknownLanguage):
        _resolve_profile(None, "ja")


def test_resolve_profile_mismatch_raises() -> None:
    profile = _make_profile("xx")
    with pytest.raises(ValueError, match="profile.code='xx' but lang='yy'"):
        _resolve_profile(profile, "yy")


def test_resolve_profile_neither_raises() -> None:
    with pytest.raises(ValueError, match="provide either"):
        _resolve_profile(None, None)


# ─── _parse_json tolerance ────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("raw", "expected_publishable"),
    [
        ('{"publishable": true}', True),
        ('```json\n{"publishable": false}\n```', False),
        ('prose before {"publishable": true} prose after', True),
    ],
)
def test_parse_json_extracts_from_various_wrappers(
    raw: str, expected_publishable: bool
) -> None:
    parsed = _parse_json(raw)
    assert "_parse_error" not in parsed
    assert parsed.get("publishable") is expected_publishable


def test_parse_json_empty_input_returns_empty_dict() -> None:
    assert _parse_json("") == {}


def test_parse_json_no_braces_flags_parse_error() -> None:
    parsed = _parse_json("just prose, no json here")
    assert parsed.get("_parse_error") == "no json found"
    assert "_raw" in parsed


def test_parse_json_invalid_json_flags_parse_error() -> None:
    # Has matching braces so the brace-scan succeeds, but the content
    # between them is not valid JSON — exercises the json.JSONDecodeError
    # branch rather than the "no json found" sentinel.
    parsed = _parse_json('{"publishable": tru}')
    assert "_parse_error" in parsed
    assert parsed["_parse_error"] != "no json found"


def test_parse_json_non_object_flags_parse_error() -> None:
    parsed = _parse_json("[1, 2, 3]")
    # ``[`` is not ``{`` so the dispatcher returns "no json found" — that
    # is the correct framework answer (judge prompts always demand
    # objects).
    assert "_parse_error" in parsed


# ─── judge() — error paths ────────────────────────────────────────────────


def test_judge_returns_error_when_neither_profile_nor_lang(
    clean_llm_active: None,
) -> None:
    result = judge("article", judge_provider=_ok_judge_provider())
    assert "_error" in result
    assert "profile=" in result["_error"]


def test_judge_returns_error_on_unknown_lang(
    clean_registry: None, clean_llm_active: None
) -> None:
    result = judge("article", lang="ja", judge_provider=_ok_judge_provider())
    assert "_error" in result


def test_judge_returns_error_on_lang_profile_mismatch(
    clean_llm_active: None,
) -> None:
    profile = _make_profile("xx")
    result = judge(
        "article",
        profile=profile,
        lang="yy",
        judge_provider=_ok_judge_provider(),
    )
    assert "_error" in result
    assert "xx" in result["_error"] and "yy" in result["_error"]


def test_judge_returns_error_without_judge_provider(
    clean_registry: None, clean_llm_active: None
) -> None:
    """No active provider + no judge_provider arg → friendly error."""
    result = judge("article", lang="en")
    assert "_error" in result
    assert "judge provider" in result["_error"]


def test_judge_returns_error_when_writer_provider_unresolvable(
    clean_llm_active: None,
) -> None:
    result = judge(
        "article",
        lang="en",
        writer_provider="not-a-real-provider-xyz",
        judge_provider=_ok_judge_provider(),
    )
    assert "_error" in result
    assert "writer_provider" in result["_error"]


def test_judge_collusion_blocks_same_writer_and_judge(
    clean_llm_active: None,
) -> None:
    same = _ok_judge_provider(name="solo", model="m1")
    result = judge(
        "article",
        lang="en",
        writer_provider=same,
        judge_provider=same,
    )
    assert "_error" in result
    assert "Collusion" in result["_error"]


def test_judge_allow_self_judge_bypasses_collusion(
    clean_llm_active: None,
) -> None:
    same = _ok_judge_provider(name="solo", model="m1")
    result = judge(
        "article",
        lang="en",
        writer_provider=same,
        judge_provider=same,
        allow_self_judge=True,
    )
    assert "_error" not in result
    assert result["publishable"] is True


def test_judge_llm_failure_returns_error(clean_llm_active: None) -> None:
    result = judge("article", lang="en", judge_provider=_failing_provider())
    assert "_error" in result
    assert "boom" in result["_error"]


# ─── judge() — happy paths and prompt routing ────────────────────────────


def test_judge_with_lang_en_no_plugin_uses_fallback_prompt(
    clean_registry: None, clean_llm_active: None
) -> None:
    """When ``lang="en"`` and no plugin is registered, the framework
    must render :data:`JUDGE_PROMPT_EN` (not crash, not blank).
    """
    seen_prompts: list[str] = []

    def _capture(prompt: str) -> str:
        seen_prompts.append(prompt)
        return '{"publishable": true}'

    provider = CallableProvider(_capture, name="probe", model="p1")
    result = judge("ARTICLE-BODY", lang="en", judge_provider=provider)

    assert "_error" not in result
    assert len(seen_prompts) == 1
    # The fallback template was rendered with ARTICLE substituted.
    expected = JUDGE_PROMPT_EN.format(ARTICLE="ARTICLE-BODY")
    assert seen_prompts[0] == expected


def test_judge_with_profile_uses_profile_judge_template(
    clean_registry: None, clean_llm_active: None
) -> None:
    """Profile takes priority: its ``judge_user_template`` is rendered,
    not the EN fallback.
    """
    profile = _make_profile("xx")
    # The stub profile from test_protocols uses ``{text}`` placeholder;
    # we need a profile whose template uses ``{ARTICLE}`` so we patch.
    from dataclasses import replace

    from humanize_core import PromptPack

    custom_pack = PromptPack(
        code="xx",
        writer_system="w",
        writer_user_template="{ARTICLE}",
        judge_system="j",
        judge_user_template="XX-JUDGE::{ARTICLE}",
        loop_judge_user_template="{ARTICLE}",
        rules_section="r",
    )
    profile = replace(profile, prompt_pack=custom_pack)

    seen: list[str] = []

    def _capture(prompt: str) -> str:
        seen.append(prompt)
        return '{"publishable": false, "best_theses": []}'

    provider = CallableProvider(_capture, name="probe", model="p2")
    result = judge("ARTICLE-BODY", profile=profile, judge_provider=provider)

    assert "_error" not in result
    assert seen == ["XX-JUDGE::ARTICLE-BODY"]
    # Profile lang flowed into _meta correctly.
    assert result["_meta"]["lang"] == "xx"


def test_judge_with_lang_lookup_uses_registered_profile_template(
    clean_registry: None, clean_llm_active: None
) -> None:
    """``lang="xx"`` should trigger registry lookup and use its template."""
    from dataclasses import replace

    from humanize_core import PromptPack

    profile = _make_profile("xx")
    profile = replace(
        profile,
        prompt_pack=PromptPack(
            code="xx",
            writer_system="w",
            writer_user_template="{ARTICLE}",
            judge_system="j",
            judge_user_template="XX-LOOKUP::{ARTICLE}",
            loop_judge_user_template="{ARTICLE}",
            rules_section="r",
        ),
    )
    register_language(profile)

    seen: list[str] = []
    provider = CallableProvider(
        lambda p: (seen.append(p) or '{"publishable": true}'),  # type: ignore[func-returns-value]
        name="probe2",
        model="p3",
    )

    result = judge("ART", lang="xx", judge_provider=provider)
    assert "_error" not in result
    assert seen == ["XX-LOOKUP::ART"]


def test_judge_meta_contains_provider_ids_and_lang(
    clean_llm_active: None,
) -> None:
    judge_p = _ok_judge_provider(name="judge-x", model="m1")
    writer_p = _writer_provider(name="writer-y", model="m2")
    result = judge(
        "article",
        lang="en",
        writer_provider=writer_p,
        judge_provider=judge_p,
    )
    meta: dict[str, Any] = result["_meta"]
    assert meta["lang"] == "en"
    assert meta["article_length"] == len("article")
    assert "judge-x" in (meta["judge_provider"] or "")
    assert "writer-y" in (meta["writer_provider"] or "")


def test_judge_parse_error_propagates_without_meta(clean_llm_active: None) -> None:
    """LLM emits invalid JSON → caller gets ``_parse_error`` (not crash),
    and ``_meta`` is *not* attached because the response was never a
    real verdict.
    """
    provider = CallableProvider(
        lambda _p: "not json at all, just prose",
        name="confused", model="c1",
    )
    result = judge("article", lang="en", judge_provider=provider)
    assert "_parse_error" in result
    assert "_meta" not in result


def test_judge_handles_unexpected_llm_response_object(
    clean_llm_active: None,
) -> None:
    """If a provider's ``complete`` returns an empty LLMResponse, we
    must surface a clean ``_error`` rather than crash on attribute
    access.
    """

    class _EmptyResponseProvider:
        name = "empty"
        model = "e1"

        def complete(self, _prompt: str) -> LLMResponse:
            return LLMResponse(text="", model="e1", raw={})

    result = judge(
        "article", lang="en", judge_provider=_EmptyResponseProvider(),  # type: ignore[arg-type]
    )
    assert "_error" in result
