"""humanize_core.judge — language-agnostic LLM final-review layer.

The rule-based detector is fast and cheap, suited for CI. The LLM
judge is slow and expensive, suited for final-review. **Never blend
their scores into a single number** — keep them separate and let the
caller (human or pipeline) decide.

The judge emits a strict 7-field JSON verdict (design pinned in
``humanize_zh/.agent-chat/dialogue.md`` Turn 003 — preserved across
the multi-language refactor):

.. code-block:: json

    {
      "publishable": false,
      "worst_ai_sections": [
        {"para": "...", "reason": "..."}
      ],
      "unsupported_claims": [
        {"claim": "...", "missing_evidence": "..."}
      ],
      "template_smell": ["..."],
      "fake_human_details": ["..."],
      "best_theses": ["..."],
      "rewrite_brief": "..."
    }

Collusion guard: ``writer_provider`` and ``judge_provider`` must
differ on ``(name, model)`` unless ``allow_self_judge=True``.

Language routing:

- Pass a :class:`LanguageProfile` — its
  ``prompt_pack.judge_user_template`` is used.
- Or pass ``lang=`` — the registry is queried; if no plugin is
  registered and ``lang == "en"``, the framework fallback
  :data:`humanize_core.prompt.JUDGE_PROMPT_EN` is used. Any other
  unknown ``lang`` raises ``UnknownLanguage``.
"""
from __future__ import annotations

import json
import logging
from typing import Any

from .language_registry import UnknownLanguage, get_language
from .llm import (
    LLMError,
    LLMNotConfiguredError,
    LLMProvider,
    ProviderArg,
    provider_id,
    resolve_provider,
)
from .prompt import JUDGE_PROMPT_EN
from .protocols import LanguageProfile

logger = logging.getLogger(__name__)


def _resolve_profile(
    profile: LanguageProfile | None,
    lang: str | None,
) -> tuple[LanguageProfile | None, str]:
    """Reconcile ``profile`` and ``lang`` into ``(profile, lang_code)``.

    Behavior:

    - Both given and consistent → return as-is.
    - Both given but mismatched → ``ValueError``.
    - Only ``profile`` → derive ``lang_code`` from it.
    - Only ``lang`` → look up the registry. Missing plugin is OK
      *iff* ``lang == "en"`` (the framework guarantees an EN fallback
      via :data:`humanize_core.prompt.JUDGE_PROMPT_EN`); otherwise
      raise :class:`humanize_core.language_registry.UnknownLanguage`.
    - Neither → raise ``ValueError``.
    """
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
            return None, "en"  # framework-fallback path
        raise


def _call_llm(prompt: str, *, provider: LLMProvider) -> str | None:
    """Call the LLM with the judge prompt. Returns ``None`` on failure."""
    try:
        resp = provider.complete(prompt)
    except LLMError as e:
        logger.error("[humanize_core.judge] LLM call failed (%s): %s", provider.name, e)
        return None
    except Exception as e:  # noqa: BLE001 — defend against rogue third-party SDKs
        logger.exception(
            "[humanize_core.judge] unexpected LLM error (%s): %s", provider.name, e,
        )
        return None
    return resp.text or None


def _parse_json(raw: str) -> dict[str, Any]:
    """Tolerant JSON extraction from an LLM response.

    Strips markdown fences, finds outermost ``{...}``, parses. On
    failure returns a sentinel dict with ``_parse_error`` and a
    truncated ``_raw`` field — callers must check before treating
    the dict as a verdict.
    """
    if not raw:
        return {}
    s = raw.strip()
    if s.startswith("```"):
        i = s.find("{")
        j = s.rfind("}")
        if i >= 0 and j > i:
            s = s[i:j + 1]
    elif s.startswith("{") and s.endswith("}"):
        pass
    else:
        i = s.find("{")
        j = s.rfind("}")
        if i >= 0 and j > i:
            s = s[i:j + 1]
        else:
            return {"_parse_error": "no json found", "_raw": raw[:500]}

    try:
        parsed = json.loads(s)
    except json.JSONDecodeError as e:
        return {"_parse_error": str(e), "_raw": raw[:500]}
    if not isinstance(parsed, dict):
        return {"_parse_error": "expected JSON object", "_raw": raw[:500]}
    return parsed


def judge(
    article: str,
    *,
    profile: LanguageProfile | None = None,
    lang: str | None = None,
    writer_provider: ProviderArg = None,
    judge_provider: ProviderArg = None,
    allow_self_judge: bool = False,
) -> dict[str, Any]:
    """Run an LLM final-review pass on ``article``.

    Args:
        article: Raw markdown article to review.
        profile: Language plugin to source the judge prompt from. When
            provided, its ``prompt_pack.judge_user_template`` is used.
        lang: ISO 639-1 language code (alternative to ``profile``).
            When given without a registered plugin, only ``"en"``
            falls back to the framework's
            :data:`humanize_core.prompt.JUDGE_PROMPT_EN`.
        writer_provider: Provider identity used for the collusion
            check (not actually called). Accepts ``LLMProvider`` |
            ``str`` | ``None``.
        judge_provider: Provider that runs the review. Required to
            resolve to a concrete provider. Accepts ``LLMProvider`` |
            ``str`` | ``None`` (active / autodetected).
        allow_self_judge: Bypass the writer-vs-judge identity check
            (not recommended — same model judging itself produces
            biased verdicts).

    Returns:
        Either the 7-field verdict dict (plus ``_meta``) or a
        sentinel dict with ``_error`` / ``_parse_error``.
    """
    try:
        resolved_profile, lang_code = _resolve_profile(profile, lang)
    except (ValueError, UnknownLanguage) as e:
        return {"_error": str(e)}

    writer_resolved: LLMProvider | None = None
    if writer_provider is not None:
        try:
            writer_resolved = resolve_provider(writer_provider)
        except (LLMNotConfiguredError, ValueError, TypeError) as e:
            return {"_error": f"cannot resolve writer_provider: {e}"}

    try:
        judge_resolved = resolve_provider(judge_provider)
    except LLMNotConfiguredError as e:
        return {
            "_error": (
                "no judge provider configured; pass judge_provider= or call "
                f"llm.autodetect() / llm.use(...) first ({e})"
            )
        }
    except (ValueError, TypeError) as e:
        return {"_error": f"cannot resolve judge_provider: {e}"}

    writer_id = provider_id(writer_resolved)
    judge_id = provider_id(judge_resolved)
    if writer_id is not None and writer_id == judge_id and not allow_self_judge:
        return {
            "_error": (
                f"writer and judge are both {judge_id}. Collusion risk is high. "
                f"Pass a different judge_provider or set allow_self_judge=True to force."
            )
        }

    # Profile wins; otherwise we are on the lang=="en" no-plugin path
    # and the framework guarantees a fallback template.
    template = (
        resolved_profile.prompt_pack.judge_user_template
        if resolved_profile is not None
        else JUDGE_PROMPT_EN
    )
    prompt = template.format(ARTICLE=article)
    logger.info(
        "[humanize_core.judge] calling %s (lang=%s, prompt %d chars)",
        judge_resolved.name, lang_code, len(prompt),
    )

    raw = _call_llm(prompt, provider=judge_resolved)
    if not raw:
        return {"_error": f"LLM ({judge_resolved.name}) call failed"}

    result = _parse_json(raw)
    if "_parse_error" in result:
        logger.warning(
            "[humanize_core.judge] JSON parse failed: %s", result["_parse_error"],
        )
        return result

    result["_meta"] = {
        "judge_provider": judge_id,
        "writer_provider": writer_id,
        "lang": lang_code,
        "article_length": len(article),
    }
    return result


def format_report(result: dict[str, Any]) -> str:
    """Render a :func:`judge` result dict as a human-readable Markdown report.

    The output is plain English — language plugins can ship their own
    localized formatter (e.g. ``humanize_zh.judge.format_report``
    preserves the original ZH wording). The CLI defaults to this
    framework formatter when no plugin override is wired.

    Error envelopes (``_error`` / ``_parse_error``) get short
    single-line renderings so they're visible in terminal output;
    well-formed verdicts produce a six-section report (publishable
    headline → best theses → worst AI sections → unsupported
    claims → template smells → fake human details → rewrite brief →
    meta line).
    """
    if "_error" in result:
        return f"[judge] error: {result['_error']}"
    if "_parse_error" in result:
        raw = result.get("_raw", "")
        return f"[judge] JSON parse failed: {result['_parse_error']}\n\nraw:\n{raw}"

    lines: list[str] = []
    publishable = bool(result.get("publishable", False))
    headline = "PUBLISHABLE" if publishable else "NEEDS REVISION"
    lines.append(f"## Editorial verdict: {headline}")
    lines.append("")

    if best := result.get("best_theses"):
        lines.append(f"### Strongest claims ({len(best)})")
        for t in best:
            lines.append(f"- {t}")
        lines.append("")

    if worst := result.get("worst_ai_sections"):
        lines.append(f"### Most AI-flavored sections ({len(worst)})")
        for w in worst:
            if isinstance(w, dict):
                para = w.get("para", "?")
                reason = w.get("reason", "?")
                lines.append(f"- \"{para}...\" — {reason}")
            else:
                lines.append(f"- {w}")
        lines.append("")

    if claims := result.get("unsupported_claims"):
        lines.append(f"### Unsupported claims ({len(claims)})")
        for c in claims:
            if isinstance(c, dict):
                claim = c.get("claim", "?")
                missing = c.get("missing_evidence", "?")
                lines.append(f"- \"{claim}\" missing: {missing}")
            else:
                lines.append(f"- {c}")
        lines.append("")

    if smell := result.get("template_smell"):
        lines.append(f"### Template smells ({len(smell)})")
        for s in smell:
            lines.append(f"- {s}")
        lines.append("")

    if fake := result.get("fake_human_details"):
        lines.append(f"### Fabricated human details ({len(fake)}) [HIGH RISK]")
        for f in fake:
            lines.append(f"- {f}")
        lines.append("")

    if brief := result.get("rewrite_brief"):
        lines.append("### Rewrite brief")
        lines.append(brief)

    if meta := result.get("_meta"):
        lines.append("")
        lines.append(
            f"---\n*judge: {meta.get('judge_provider')} | "
            f"writer: {meta.get('writer_provider')} | "
            f"article: {meta.get('article_length', 0):,} chars*"
        )

    return "\n".join(lines)


__all__ = ["format_report", "judge"]
