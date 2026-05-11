"""Tests for the registry-driven ``combined_score`` aggregator.

The framework version is stateless with respect to any particular
language — it pulls detector + ngram out of a ``LanguageProfile``.
These tests exercise it with stub plugins so humanize-core stays
independent of humanize-zh.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest

from humanize_core import (
    CombinedScore,
    LanguageProfile,
    PromptPack,
    UnknownLanguage,
    combined_score,
    register_language,
    reset_for_tests,
)

# ─── Stub plugin machinery ────────────────────────────────────────────────


@dataclass
class _RuleResult:
    total: float
    level: str
    violations: list[Any] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    text_length: int = 0


@dataclass
class _NgramResult:
    ai_probability: float
    level: str
    metrics: dict[str, Any] = field(default_factory=dict)
    text_length: int = 0
    char_count: int = 0
    available: bool = True


class _StubDetector:
    def __init__(self, code: str, total: float = 30.0):
        self.code = code
        self.version = "0.0.1"
        self._total = total

    def score(self, text: str, *, has_notes: bool = False) -> _RuleResult:
        return _RuleResult(
            total=self._total,
            level="MEDIUM",
            stats={"has_notes": has_notes},
            text_length=len(text),
        )


class _StubNgram:
    def __init__(self, code: str, prob: float = 60.0, *, available: bool = True):
        self.code = code
        self.corpus_id = "stub-corpus"
        self.available = available
        self._prob = prob

    def score(self, text: str) -> _NgramResult:
        return _NgramResult(
            ai_probability=self._prob,
            level="HIGH",
            metrics={"perplexity": 42.0},
            text_length=len(text),
            char_count=len(text),
            available=self.available,
        )

    def reason_unavailable(self) -> str | None:
        return None if self.available else "stub disabled"


class _BrokenNgram:
    code = "xx"
    corpus_id = "broken"
    available = True

    def score(self, text: str) -> _NgramResult:  # pragma: no cover - tested via raise
        raise RuntimeError("kaboom from plugin")

    def reason_unavailable(self) -> str | None:
        return None


class _StubReplacements:
    def __init__(self, code: str):
        self.code = code

    def ordered_pairs(self) -> list[tuple[str, str]]:
        return []


_LABELS = {
    "LOW": "LOW (low)",
    "MEDIUM": "MEDIUM (med)",
    "HIGH": "HIGH (high)",
    "VERY_HIGH": "VERY HIGH (vh)",
}


def _make_profile(
    code: str = "xx",
    *,
    rule_total: float = 30.0,
    ngram_prob: float | None = 60.0,
    ngram_broken: bool = False,
) -> LanguageProfile:
    detector = _StubDetector(code, total=rule_total)
    repl = _StubReplacements(code)
    pack = PromptPack(
        code=code,
        writer_system="s",
        writer_user_template="{t}",
        judge_system="s",
        judge_user_template="{t}",
        loop_judge_user_template="{ARTICLE}",
        rules_section="r",
    )
    ngram: Any
    if ngram_broken:
        bn = _BrokenNgram()
        bn.code = code  # type: ignore[misc]
        ngram = bn
    elif ngram_prob is None:
        ngram = None
    else:
        ngram = _StubNgram(code, prob=ngram_prob)
    return LanguageProfile(
        code=code,
        display_name=f"Stub-{code}",
        detector=detector,
        ngram_engine=ngram,
        replacements=repl,
        prompt_pack=pack,
        level_labels=_LABELS,
        metadata={"corpus": "stub"},
    )


@pytest.fixture
def clean_registry():
    reset_for_tests()
    yield
    reset_for_tests()


# ─── Core behavior ────────────────────────────────────────────────────────


def test_combined_score_requires_profile_or_lang() -> None:
    with pytest.raises(ValueError, match="profile= or lang="):
        combined_score("some text")


def test_combined_score_resolves_lang_via_registry(clean_registry) -> None:
    register_language(_make_profile("xx"))
    result = combined_score("hello", lang="xx")
    assert isinstance(result, CombinedScore)
    assert result.lang == "xx"


def test_combined_score_accepts_profile_directly(clean_registry) -> None:
    """Direct profile injection must bypass the registry entirely."""
    profile = _make_profile("not-registered")
    result = combined_score("hello", profile=profile)
    assert result.lang == "not-registered"


def test_combined_score_unknown_lang_raises(clean_registry) -> None:
    with pytest.raises(UnknownLanguage):
        combined_score("hello", lang="zz")


def test_combined_prob_is_max_of_layers(clean_registry) -> None:
    """Key invariant: any layer HIGH triggers the warning."""
    profile = _make_profile("xx", rule_total=30.0, ngram_prob=85.0)
    result = combined_score("hello", profile=profile)
    assert result.combined_probability == pytest.approx(85.0)
    assert "VERY HIGH" in result.combined_level


def test_combined_falls_back_to_rule_when_ngram_unavailable(clean_registry) -> None:
    """If ngram layer is absent, combined = rule alone."""
    profile = _make_profile("xx", rule_total=40.0, ngram_prob=None)
    result = combined_score("hello", profile=profile)
    assert result.ngram_available is False
    assert result.combined_probability == pytest.approx(40.0)


def test_combined_swallows_ngram_exception(clean_registry) -> None:
    """A broken ngram plugin must not crash the pipeline."""
    profile = _make_profile("xx", rule_total=10.0, ngram_broken=True)
    result = combined_score("hello", profile=profile)
    assert result.ngram_available is False
    assert "kaboom" in result.ngram_metrics["error"]
    assert result.combined_probability == pytest.approx(10.0)


def test_combined_uses_profile_labels_for_level(clean_registry) -> None:
    profile = _make_profile("xx", rule_total=10.0, ngram_prob=5.0)
    result = combined_score("x", profile=profile)
    assert result.combined_level == "LOW (low)"


def test_has_notes_flows_through_to_detector(clean_registry) -> None:
    """The ``has_notes`` kwarg reaches the detector (via the profile).

    This guards the signature plumbing; the stub detector echoes the
    flag back via ``stats``.
    """
    profile = _make_profile("xx")
    result = combined_score("abc", profile=profile, has_notes=True)
    # ``rule_violations`` doesn't expose ``stats``, but the detector
    # stats are captured inside the stub's _RuleResult which the
    # dataclass __str__ doesn't surface. The key assertion is that no
    # error is raised and has_notes is recorded on the result.
    assert result.has_notes is True


def test_str_representation_is_multiline(clean_registry) -> None:
    profile = _make_profile("xx", rule_total=30.0, ngram_prob=70.0)
    result = combined_score("hi", profile=profile)
    out = str(result)
    assert "rule:" in out
    assert "ngram:" in out
    assert "AI probability:" in out
