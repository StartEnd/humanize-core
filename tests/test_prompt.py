"""Tests for the framework-level EN placeholder templates.

These tests pin the *shape* of the placeholder English templates so a
typo or accidental edit cannot silently break the framework fallback
path. Once a real ``humanize-en`` plugin is registered (Phase 3), the
dispatcher prefers the plugin templates and these constants become a
last-resort safety net — but the safety net still has to be valid.

What we check:

1. **Required substitution markers** — the templates use ``{ARTICLE}``
   etc., and ``str.format(...)`` would raise ``KeyError`` if a caller
   misses one. We sanity-check that the marker is present *exactly
   once* (multiple ``{ARTICLE}`` occurrences would silently produce
   the same content twice and bloat the prompt).
2. **Format-string safety** — every ``{`` that is *not* a marker must
   be doubled (``{{``) so ``.format()`` doesn't blow up. This is
   easy to break when copy-pasting JSON examples.
3. **Round-trip** — every template renders cleanly when called with
   the documented marker set.
"""
from __future__ import annotations

import re

import pytest

from humanize_core import (
    JUDGE_PROMPT_EN,
    LOOP_JUDGE_PROMPT_EN,
    POSTPROCESS_PROMPT_EN,
)


def _count_format_markers(template: str) -> dict[str, int]:
    """Return the multiset of ``{IDENTIFIER}`` markers in ``template``.

    Ignores literal ``{{`` / ``}}`` escapes — those are the JSON-example
    braces and do not participate in formatting.
    """
    # Strip escaped braces first so they don't confuse the marker regex.
    stripped = template.replace("{{", "").replace("}}", "")
    markers = re.findall(r"\{([A-Z_][A-Z_0-9]*)\}", stripped)
    counts: dict[str, int] = {}
    for m in markers:
        counts[m] = counts.get(m, 0) + 1
    return counts


@pytest.mark.parametrize(
    ("template", "expected_markers"),
    [
        (POSTPROCESS_PROMPT_EN, {"ARTICLE": 1}),
        (JUDGE_PROMPT_EN, {"ARTICLE": 1}),
        (LOOP_JUDGE_PROMPT_EN, {"ARTICLE": 1}),
    ],
)
def test_template_has_exactly_one_article_marker(
    template: str, expected_markers: dict[str, int]
) -> None:
    """Each placeholder template must accept exactly the documented
    markers — extras break callers, duplicates bloat the prompt.
    """
    assert _count_format_markers(template) == expected_markers


@pytest.mark.parametrize(
    "template",
    [POSTPROCESS_PROMPT_EN, JUDGE_PROMPT_EN, LOOP_JUDGE_PROMPT_EN],
    ids=["postprocess", "judge", "loop_judge"],
)
def test_template_format_succeeds_with_article_only(template: str) -> None:
    """Every template must render cleanly when given just ``ARTICLE``.

    A KeyError here would indicate an undeclared marker; a ValueError
    would indicate a stray unescaped ``{`` from a copied JSON example
    that was not doubled in the template source. The act of
    successfully calling ``.format(...)`` is the contract we care
    about — single ``{`` / ``}`` in the *rendered* string are fine
    (they come from the JSON examples' ``{{`` ... ``}}`` escapes).
    """
    rendered = template.format(ARTICLE="<the article body>")
    assert "<the article body>" in rendered


def test_postprocess_template_mentions_core_rules() -> None:
    """Pin the five-principle skeleton — these are the contract for
    callers who reach for the framework EN fallback expecting a
    reasonable polish prompt.
    """
    must_contain = [
        "Filler openers",
        "Template shapes",
        "Rhythm",
        "Trust the reader",
        "fake human details",
    ]
    for needle in must_contain:
        assert needle in POSTPROCESS_PROMPT_EN, f"missing principle: {needle!r}"


def test_judge_template_requires_json_keys() -> None:
    """The judge template must request the canonical review JSON
    schema. If a future edit drops a field, downstream parsers will
    silently fail.
    """
    required_keys = [
        "publishable",
        "worst_ai_sections",
        "unsupported_claims",
        "template_smell",
        "fake_human_details",
        "best_theses",
        "rewrite_brief",
    ]
    for key in required_keys:
        assert key in JUDGE_PROMPT_EN, f"missing JSON key: {key!r}"


def test_loop_judge_template_requires_score_and_verdict() -> None:
    """The iterative-polish loop reads ``ai_score`` and ``verdict``."""
    assert "ai_score" in LOOP_JUDGE_PROMPT_EN
    assert "verdict" in LOOP_JUDGE_PROMPT_EN
    assert "tells" in LOOP_JUDGE_PROMPT_EN
