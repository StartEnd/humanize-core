"""humanize_core.combined — three-layer AI detection aggregator (rule + ngram + LLM judge).

Design philosophy:
    - Layer 1 (rule):  rule-based detection — "AI vocabulary + template
                       blocks + sentence patterns" — semantic axis.
    - Layer 2 (ngram): statistical detection — "character-level
                       perplexity + burstiness + entropy" — statistical axis.
    - Layer 3 (LLM):   final review (in ``humanize_core.judge``) — "which
                       paragraph reads as AI + which claims lack evidence"
                       — semantic + explanation.

The three axes catch different things — a piece can pass rule and fail
ngram, or vice versa.

Combined AI probability uses a *max-style* combiner:
    combined = max(rule, ngram)

Any layer reporting HIGH triggers the warning. This is more
conservative than averaging and is appropriate for a release gate.

Compared to ``humanize_zh.combined`` (v0.1.0a1), this version is
*language-agnostic*: instead of importing ZH-specific
``rule_score`` / ``ngram_score`` directly, it looks up the
:class:`~humanize_core.LanguageProfile` from the registry and
delegates to that profile's :attr:`detector` / :attr:`ngram_engine`.
Label strings come from :attr:`profile.level_labels`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ._format import level_label
from .language_registry import get_language
from .protocols import LanguageProfile


@dataclass
class CombinedScore:
    """Result of three-layer detection."""

    combined_probability: float  # 0-100 combined AI probability (max combiner)
    combined_level: str  # localized LOW / MEDIUM / HIGH / VERY HIGH label

    rule_probability: float  # Layer 1: rule detector 0-100
    rule_level: str

    ngram_probability: float  # Layer 2: ngram detector 0-100
    ngram_level: str
    ngram_available: bool  # whether the ngram resources loaded successfully

    rule_violations: list[Any] = field(default_factory=list)
    ngram_metrics: dict[str, Any] = field(default_factory=dict)

    text_length: int = 0
    char_count: int = 0
    has_notes: bool = False

    lang: str = ""  # the language code the score was computed against

    def __str__(self) -> str:
        return (
            f"AI probability: {self.combined_probability:.1f}/100  ({self.combined_level})\n"
            f"  rule:  {self.rule_probability:.1f}/100  ({self.rule_level})\n"
            f"  ngram: {self.ngram_probability:.1f}/100  ({self.ngram_level})"
            + ("  [resources unavailable]" if not self.ngram_available else "")
        )


def combined_score(
    text: str,
    *,
    has_notes: bool = False,
    profile: LanguageProfile | None = None,
    lang: str | None = None,
) -> CombinedScore:
    """Run rule + ngram detection and return a unified score.

    Designed as a release gate — any layer reporting HIGH triggers the
    warning.

    Args:
        text:      Text to score.
        has_notes: Whether the document has real operation notes
                   attached (affects the rule layer's fake-human heuristics
                   when the plugin supports them).
        profile:   Optional pre-resolved :class:`LanguageProfile`. Wins
                   over ``lang`` when both are supplied.
        lang:      Language code (e.g. ``"zh"``, ``"en"``). Resolved via
                   :func:`humanize_core.get_language`. Required when
                   ``profile`` is ``None``.

    Returns:
        :class:`CombinedScore` with each layer's score plus the combined value.

    Raises:
        ValueError: when neither ``profile`` nor ``lang`` is provided.
        UnknownLanguage: when ``lang`` is not registered.
    """
    if profile is None:
        if lang is None:
            raise ValueError(
                "combined_score requires either profile= or lang= "
                "(no default language; install a plugin like humanize-zh "
                "and pass lang='zh')"
            )
        profile = get_language(lang)

    # Layer 1: rule detector
    rs = profile.detector.score(text, has_notes=has_notes)

    # Layer 2: ngram statistical detector (optional per plugin)
    ngram_prob: float
    ngram_lvl: str
    ngram_avail: bool
    ngram_metrics: dict[str, Any]
    char_count: int

    if profile.ngram_engine is None:
        ngram_prob = 0.0
        ngram_lvl = "UNAVAILABLE"
        ngram_avail = False
        ngram_metrics = {"reason": "plugin ships no ngram engine"}
        char_count = 0
    else:
        try:
            ns = profile.ngram_engine.score(text)
            ngram_prob = ns.ai_probability
            ngram_lvl = ns.level
            ngram_avail = ns.available
            ngram_metrics = dict(ns.metrics)
            char_count = ns.char_count
        except Exception as e:  # plugin-side breakage must not crash the rule layer
            ngram_prob = 0.0
            ngram_lvl = "UNAVAILABLE"
            ngram_avail = False
            ngram_metrics = {"error": str(e)}
            char_count = 0

    # Combine: max-style (any layer HIGH → warning)
    combined_prob = max(rs.total, ngram_prob) if ngram_avail else rs.total

    return CombinedScore(
        combined_probability=round(combined_prob, 1),
        combined_level=level_label(combined_prob, profile.level_labels),
        rule_probability=round(rs.total, 1),
        rule_level=rs.level,
        ngram_probability=round(ngram_prob, 1),
        ngram_level=ngram_lvl,
        ngram_available=ngram_avail,
        rule_violations=list(rs.violations),
        ngram_metrics=ngram_metrics,
        text_length=len(text),
        char_count=char_count,
        has_notes=has_notes,
        lang=profile.code,
    )


__all__ = ["CombinedScore", "combined_score"]
