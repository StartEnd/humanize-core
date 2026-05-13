"""humanize_core.postprocess — language-agnostic de-AI polish pipeline.

Adapted from ``humanize_zh.postprocess``. Key differences from the
ZH-coupled original:

- All language-specific work is delegated to a
  :class:`LanguageProfile`. The detector, replacements table, and
  prompt assembly come from the profile — never from a hardcoded
  import.
- ``lang="en"`` with no registered plugin falls back to LLM-only
  polish using :data:`humanize_core.prompt.POSTPROCESS_PROMPT_EN`.
  The deterministic cleanup step is skipped in that path (there is
  no replacement table to apply).
- A plugin can ship a ``prompt_pack.writer_prompt_builder`` callable
  to assemble the writer prompt with full freedom (scene-specific
  rule injection, aggressive/non-aggressive template switching,
  etc.). When absent, the framework uses
  ``writer_user_template.format(ARTICLE=...)`` as a safe minimum.

Usage::

    from humanize_core import llm, get_language
    from humanize_core.postprocess import postprocess_humanize

    llm.autodetect()
    profile = get_language("zh")  # or "en", or whatever is registered
    polished, after, before = postprocess_humanize(article, profile=profile)

The function returns ``(polished_text, score_after, score_before)``.
``score_before``/``score_after`` are ``None`` when no detector ran
(EN fallback path) — callers that surface AI scores should check for
``None`` and degrade gracefully.
"""
from __future__ import annotations

import logging
import re
from typing import Any

from .combined import combined_score
from .language_registry import UnknownLanguage, get_language
from .llm import (
    LLMError,
    LLMNotConfiguredError,
    ProviderArg,
    resolve_provider,
)
from .prompt import POSTPROCESS_PROMPT_EN
from .protocols import LanguageProfile, RuleScoreResult

logger = logging.getLogger(__name__)


# ─── Protected-span / number-backtick scrubbing ───────────────────────────
#
# Both of these are *language-neutral* concerns. Quote marks (zh / en /
# smart) and inline-code spans must never have their inner words
# replaced — that would mangle quotes and technical identifiers
# regardless of the article's language. The number-backtick cleanup is
# also generic: LLMs across languages pick up the technical-docs habit
# of wrapping numerals in backticks, and stripping them is always safe.

_PROTECTED_SPAN_RE = re.compile(
    r'(「[^」]*」|『[^』]*』|“[^”]*”|"[^"]*"|《[^》]*》|`[^`\n]+`)'
)


def _protect_spans(text: str) -> tuple[str, list[str]]:
    """Replace protected spans with placeholders. Returns ``(text, spans)``."""
    spans: list[str] = []

    def _replace(m: re.Match[str]) -> str:
        spans.append(m.group(0))
        return f"\x00QSPAN{len(spans) - 1}\x00"

    return _PROTECTED_SPAN_RE.sub(_replace, text), spans


def _restore_spans(text: str, spans: list[str]) -> str:
    for i, s in enumerate(spans):
        text = text.replace(f"\x00QSPAN{i}\x00", s)
    return text


_BACKTICK_NUMBER_PATTERNS = [
    # `670` `1.87` `78%` `43.5%` — plain numbers w/ optional decimal / %.
    re.compile(r"`(\d+(?:\.\d+)?%?)`"),
    # `47,594` `984,282` — thousands separators.
    re.compile(r"`(\d{1,3}(?:,\d{3})+(?:\.\d+)?%?)`"),
    # `670 万` `1.5 亿` — number + CJK unit (still safe in EN context: rare).
    re.compile(r"`(\d+(?:\.\d+)?\s*[万亿千百]+)`"),
    # `2026-03` `2026-04-08` — ISO dates.
    re.compile(r"`(\d{4}-\d{1,2}(?:-\d{1,2})?)`"),
    # `2026 年 3 月 2 日` — Chinese-format dates.
    re.compile(r"`((?:\d{4}\s*年\s*)?\d{1,2}\s*月(?:\s*\d{1,2}\s*日)?)`"),
    # `104.3s` `30s` `2.5min` — durations.
    re.compile(r"`(\d+(?:\.\d+)?(?:s|ms|min|h)\b)`"),
    # `65.6K` `1.5M` `0.6 KB` — number + tech unit.
    re.compile(r"`(\d+(?:\.\d+)?\s*(?:K|M|G|T|KB|MB|GB|TB|Hz|ms)\b)`"),
    # `~670` `>78%` `<5%` — symbol-prefixed numbers.
    re.compile(r"`([~><=±]?\d+(?:\.\d+)?%?)`"),
    # `0/5` `3/10` — ratios.
    re.compile(r"`(\d+/\d+)`"),
]


def _strip_number_backticks(text: str) -> str:
    r"""Strip backticks from naturally-occurring numerals.

    LLMs learn this from technical-docs corpora and overuse it in
    long-form prose. Stripping is a universally-safe cleanup —
    legitimate inline-code citations (``\`robots.txt\```,
    ``\`<meta>\```) do not match these patterns.
    """
    out = text
    for pat in _BACKTICK_NUMBER_PATTERNS:
        out = pat.sub(r"\1", out)
    return out


# ─── Profile-aware deterministic cleanup ──────────────────────────────────


def _deterministic_cleanup(text: str, *, profile: LanguageProfile) -> str:
    """Apply the plugin's ordered replacements (quotes/code-spans preserved)."""
    text = _strip_number_backticks(text)
    pairs = profile.replacements.ordered_pairs()
    protected, spans = _protect_spans(text)
    for old, new in pairs:
        protected = protected.replace(old, new)
    return _restore_spans(protected, spans)


# ─── Profile / lang resolution ────────────────────────────────────────────


def _resolve_profile(
    profile: LanguageProfile | None,
    lang: str | None,
) -> tuple[LanguageProfile | None, str]:
    """Same contract as the judge module — see its docstring."""
    if profile is not None:
        if lang is not None and profile.code != lang:
            raise ValueError(
                f"profile.code={profile.code!r} but lang={lang!r}; "
                "pass a profile matching the requested language or "
                "omit one of the two args"
            )
        return profile, profile.code
    if lang is None:
        raise ValueError("provide either `profile=` or `lang=`")
    try:
        return get_language(lang), lang
    except UnknownLanguage:
        if lang == "en":
            return None, "en"
        raise


# ─── Candidate selection ──────────────────────────────────────────────────


def _release_distance(
    text: str, *, profile: LanguageProfile
) -> tuple[float, float, float]:
    """Distance-from-publishable triple used to rank candidates.

    Larger first element = further from publishable. Tied scores fall
    back to ``combined`` then ``rule`` for a stable, deterministic
    ordering across runs.
    """
    try:
        s = combined_score(text, profile=profile)
        combined = s.combined_probability
        rule = s.rule_probability
        ngram = s.ngram_probability if s.ngram_available else 0.0
    except Exception:  # noqa: BLE001 — fall back to rule-only on any failure
        rule = profile.detector.score(text).total
        combined = rule
        ngram = 0.0
    distance = max(combined - 30, rule - 25, ngram - 30, 0)
    return (distance, combined, rule)


def _best_candidate(candidates: list[str], *, profile: LanguageProfile) -> str:
    """Pick the candidate whose worst signal is furthest below threshold."""
    uniq: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        if not item or item in seen:
            continue
        seen.add(item)
        uniq.append(item)
    return min(uniq, key=lambda t: _release_distance(t, profile=profile))


# ─── Writer-prompt assembly ───────────────────────────────────────────────


def _build_writer_prompt(
    profile: LanguageProfile | None,
    article: str,
    violations: list[Any],
    *,
    scene: str,
    aggressive: bool,
) -> str:
    """Build the writer prompt, preferring the plugin's builder if any.

    Resolution order:

    1. ``profile.prompt_pack.writer_prompt_builder`` if set — the
       plugin owns full assembly (scene, aggressive, rules section).
    2. ``profile.prompt_pack.writer_user_template`` with naive
       ``str.format(ARTICLE=...)`` substitution — minimal but always
       safe.
    3. ``POSTPROCESS_PROMPT_EN`` when no profile is registered for
       ``lang="en"``. The EN placeholder is self-contained (5
       principles inlined) and ignores ``violations`` / ``scene`` /
       ``aggressive``.
    """
    if profile is None:
        return POSTPROCESS_PROMPT_EN.format(ARTICLE=article)
    builder = profile.prompt_pack.writer_prompt_builder
    if builder is not None:
        return builder(
            article=article,
            violations=violations,
            scene=scene,
            aggressive=aggressive,
        )
    # Fallback: naive ``str.format`` substitution. The PromptPack
    # docstring promises four placeholder names — substitute each
    # *only* if the template contains it, so plugins using a strict
    # subset (e.g. just ``{ARTICLE}``) don't trip ``KeyError`` on the
    # placeholders they did not claim. ``{ARTICLE}`` is supported as
    # an alias for ``{text}`` for back-compat with v0.1.0a1 ZH.
    template = profile.prompt_pack.writer_user_template
    aggressive_block = "[aggressive rewrite mode]" if aggressive else ""
    violations_text = "\n".join(
        f"- {getattr(v, 'category', '')}.{getattr(v, 'rule', '')}: {getattr(v, 'sample', '')}"
        for v in (violations or [])
    )
    substitutions = {
        "ARTICLE": article,
        "text": article,
        "scene": scene,
        "violations": violations_text,
        "aggressive_block": aggressive_block,
    }
    # ``str.format_map`` with a defaultdict-style fallback would be
    # cleaner but would also paper over plugin typos. We instead
    # substitute placeholders one at a time, matching only what the
    # template explicitly references — typos surface as un-rendered
    # ``{whatever}`` literals in the output (visible to the plugin author).
    rendered = template
    for key, value in substitutions.items():
        token = "{" + key + "}"
        if token in rendered:
            rendered = rendered.replace(token, str(value))
    return rendered


# ─── LLM dispatch ────────────────────────────────────────────────────────


def _call_llm(prompt: str, *, provider: ProviderArg = None) -> str | None:
    """Call the active LLM. Returns ``None`` on failure (logged)."""
    try:
        p = resolve_provider(provider, autodetect_on_none=True)
    except LLMNotConfiguredError as e:
        logger.error("[humanize_core] no LLM provider configured: %s", e)
        return None
    except (ValueError, TypeError) as e:
        logger.error("[humanize_core] bad provider arg: %s", e)
        return None
    try:
        resp = p.complete(prompt)
    except LLMError as e:
        logger.error("[humanize_core] LLM call failed (%s): %s", p.name, e)
        return None
    except Exception as e:  # noqa: BLE001 — defend against rogue SDKs
        logger.exception("[humanize_core] unexpected LLM error (%s): %s", p.name, e)
        return None
    return resp.text or None


# ─── Main entry point ────────────────────────────────────────────────────


def postprocess_humanize(
    article: str,
    *,
    profile: LanguageProfile | None = None,
    lang: str | None = None,
    scene: str = "analysis",
    violations: list[Any] | None = None,
    provider: ProviderArg = None,
    detect_first: bool = True,
    force_llm: bool = False,
) -> tuple[str, RuleScoreResult | None, RuleScoreResult | None]:
    """Run a one-pass de-AI polish on ``article``.

    Args:
        article: Source text.
        profile: Language plugin. Takes priority over ``lang=``.
        lang: ISO 639-1 code, looked up via the registry. ``"en"``
            with no registered plugin falls through to a framework
            LLM-only polish path (no detector / replacements).
        scene: Plugin-defined scene tag (analysis/essay/...). Ignored
            on the EN-fallback path.
        violations: Pre-computed violations from a prior detector run.
            When ``None``, the function calls ``profile.detector.score``
            itself (only meaningful with a plugin).
        provider: LLM provider for the polish call.
        detect_first: When ``True`` (default) and a plugin is
            available, score before polishing so the caller can see
            the delta.
        force_llm: Skip the "already publishable" short-circuit and
            always call the LLM. Useful for explicit UI "force rewrite"
            buttons.

    Returns:
        ``(polished_text, score_after, score_before)``. The two score
        fields are ``None`` on the EN-fallback path (no detector).
    """
    try:
        resolved_profile, lang_code = _resolve_profile(profile, lang)
    except (ValueError, UnknownLanguage) as e:
        raise ValueError(str(e)) from None

    # ─── EN no-plugin fallback path ─────────────────────────────────────
    if resolved_profile is None:
        prompt = _build_writer_prompt(
            None, article, [], scene=scene, aggressive=False,
        )
        logger.info(
            "[humanize_core] %s LLM polish (prompt %d chars)",
            lang_code, len(prompt),
        )
        polished = _call_llm(prompt, provider=provider)
        if not polished:
            logger.warning(
                "[humanize_core] %s LLM failed; returning input with "
                "number-backtick scrub only", lang_code,
            )
            return _strip_number_backticks(article), None, None
        return _strip_number_backticks(polished), None, None

    # ─── Plugin path ────────────────────────────────────────────────────
    score_before: RuleScoreResult | None = None
    if detect_first:
        score_before = resolved_profile.detector.score(article)
        logger.info(
            "[humanize_core] pre-polish score: %.1f (%s)",
            score_before.total, score_before.level,
        )

    if violations is None and score_before is not None:
        violations = list(score_before.violations)

    if score_before is None:
        # detect_first=False — re-score after polish only.
        return article, resolved_profile.detector.score(article), None

    try:
        combined_before = combined_score(article, profile=resolved_profile)
        combined_v = combined_before.combined_probability
    except Exception:  # noqa: BLE001
        combined_v = score_before.total

    if (
        not force_llm
        and (not violations or score_before.total < 25)
        and combined_v < 30
    ):
        logger.info(
            "[humanize_core] already at publish threshold "
            "(rule %.1f, combined %.1f); skipping LLM polish",
            score_before.total, combined_v,
        )
        return article, score_before, None

    prompt = _build_writer_prompt(
        resolved_profile, article, violations or [],
        scene=scene, aggressive=force_llm,
    )
    logger.info(
        "[humanize_core] LLM polish pass (prompt %d chars, aggressive=%s)",
        len(prompt), force_llm,
    )

    polished = _call_llm(prompt, provider=provider)
    if not polished:
        fallback = _deterministic_cleanup(article, profile=resolved_profile)
        score_after = resolved_profile.detector.score(fallback)
        logger.warning(
            "[humanize_core] LLM failed; using deterministic cleanup: "
            "%.1f (%s)", score_after.total, score_after.level,
        )
        return fallback, score_after, score_before

    if force_llm:
        # Caller explicitly asked for LLM rewrite; trust it.
        best = _best_candidate(
            [polished, _deterministic_cleanup(polished, profile=resolved_profile)],
            profile=resolved_profile,
        )
        logger.info(
            "[humanize_core] force_llm=True; skipping original-text "
            "fallback candidate"
        )
    else:
        best = _best_candidate(
            [
                article,
                _deterministic_cleanup(article, profile=resolved_profile),
                polished,
                _deterministic_cleanup(polished, profile=resolved_profile),
            ],
            profile=resolved_profile,
        )
        if best != polished:
            logger.info(
                "[humanize_core] LLM not optimal; selected a lower-scored "
                "candidate by combined score"
            )

    score_after = resolved_profile.detector.score(best)
    logger.info(
        "[humanize_core] post-polish score: %.1f (%s)",
        score_after.total, score_after.level,
    )
    if score_before is not None:
        delta = score_before.total - score_after.total
        logger.info("[humanize_core] delta: %+.1f", delta)

    return best, score_after, score_before


__all__ = ["postprocess_humanize"]
