"""humanize_core.iterative — closed-loop writer/judge polish.

Why this exists
===============

A single LLM polish pass yields limited improvement against
transformer-perplexity third-party detectors (Zhuque / Originality /
GPTZero):

1. Rule + n-gram scoring lives in a different signal family than
   transformer perplexity. Local detectors saying "21/100, looks
   human" can co-exist with Zhuque saying "73% AI".
2. LLMs tend to play it safe on a single rewrite. One pass is rarely
   "enough" even with an aggressive prompt.

Loop design
-----------

::

    Round N:   writer rewrites → judge returns ai_score + tells
    Round N+1: prior tells become synthetic violations → writer
               rewrites again

Each round's judge output is not just a number — it lists concrete
passages (``tells``) that smell AI-generated. The next round's writer
prompt incorporates those as targeted violations, so polishing
becomes increasingly specific rather than another blind pass.

Collusion guard
---------------

The writer and judge providers must differ on ``(name, model)``
unless ``allow_self_judge=True``. Same model judging its own output
produces optimistically biased scores — the loop will declare
victory while a third-party detector still flags the article.
"""
from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from .judge import _call_llm as _judge_call_llm
from .judge import _parse_json, _resolve_profile
from .language_registry import UnknownLanguage
from .llm import (
    LLMError,
    LLMNotConfiguredError,
    LLMProvider,
    ProviderArg,
    provider_id,
    resolve_provider,
)
from .postprocess import _build_writer_prompt, postprocess_humanize
from .postprocess import _call_llm as _writer_call_llm
from .prompt import LOOP_JUDGE_PROMPT_EN
from .protocols import LanguageProfile
from .types import LoopTellViolation

logger = logging.getLogger(__name__)

Verdict = Literal["HUMAN_LIKE", "BORDERLINE", "AI_LIKE", "UNKNOWN"]


@dataclass
class RoundResult:
    """Outcome of a single polish + judge round."""

    round: int  # 1-indexed
    polished: str
    polished_len: int
    rule_score: float | None
    """Local rule-detector probability — populated when the profile is
    available (plugin path), ``None`` on EN-fallback rounds (no
    detector)."""

    ai_score: int | None
    """Judge's 0-100 AI probability; ``None`` if the judge call or
    JSON parse failed."""

    verdict: Verdict
    tells: list[str] = field(default_factory=list)
    error: str | None = None


@dataclass
class IterativeResult:
    """Bundled outcome of an :func:`iterative_polish` invocation."""

    final_text: str
    rounds: list[RoundResult]
    writer_provider: str | None
    judge_provider: str | None
    target_ai_score: int
    stopped_reason: Literal["target_reached", "rounds_exhausted", "judge_failed"]
    self_judge: bool
    """``True`` when writer and judge resolve to the same
    ``(name, model)`` — collusion-warning flag."""

    def to_dict(self) -> dict[str, Any]:
        return {
            "final_text": self.final_text,
            "rounds": [asdict(r) for r in self.rounds],
            "writer_provider": self.writer_provider,
            "judge_provider": self.judge_provider,
            "target_ai_score": self.target_ai_score,
            "stopped_reason": self.stopped_reason,
            "self_judge": self.self_judge,
        }


# ─── Round helpers ────────────────────────────────────────────────────────


def _judge_one_round(
    text: str,
    *,
    judge_provider: LLMProvider,
    profile: LanguageProfile | None,
) -> tuple[int | None, list[str], Verdict]:
    """Render the loop-judge prompt for this language and parse the result.

    Args:
        text: Article body to evaluate.
        judge_provider: Resolved provider that runs the judge call.
        profile: When provided, uses
            ``profile.prompt_pack.loop_judge_user_template``. ``None``
            triggers the framework EN fallback
            (:data:`humanize_core.prompt.LOOP_JUDGE_PROMPT_EN`).

    Returns:
        ``(ai_score, tells, verdict)``. On any failure (LLM error,
        bad JSON, missing fields) returns ``(None, [], "UNKNOWN")``
        so the caller can log a ``judge_failed`` round without
        crashing.
    """
    template = (
        profile.prompt_pack.loop_judge_user_template
        if profile is not None
        else LOOP_JUDGE_PROMPT_EN
    )
    prompt = template.format(ARTICLE=text)
    raw = _judge_call_llm(prompt, provider=judge_provider)
    if not raw:
        return None, [], "UNKNOWN"

    parsed = _parse_json(raw)
    if "_parse_error" in parsed:
        logger.warning(
            "[humanize_core.iterative] judge json parse failed: %s",
            parsed["_parse_error"],
        )
        return None, [], "UNKNOWN"

    raw_score = parsed.get("ai_score")
    score_v: int | None = (
        max(0, min(100, int(raw_score)))
        if isinstance(raw_score, (int, float))
        else None
    )

    tells_raw = parsed.get("tells") or []
    tells: list[str] = (
        [str(t)[:200] for t in tells_raw if t]
        if isinstance(tells_raw, list)
        else []
    )

    raw_verdict = parsed.get("verdict")
    verdict: Verdict = (
        raw_verdict
        if raw_verdict in ("HUMAN_LIKE", "BORDERLINE", "AI_LIKE")
        else "UNKNOWN"
    )
    return score_v, tells, verdict


def _build_round_violations(prior_tells: Sequence[str], round_n: int) -> list[Any]:
    """Wrap a previous round's tells as violation-shaped objects.

    The plugin's ``writer_prompt_builder`` reads ``.category /
    .rule / .count / .sample`` to format them into the next round's
    writer prompt — see
    :class:`humanize_core.types.LoopTellViolation`.
    """
    return [
        LoopTellViolation(
            sample=t[:200],
            rule=f"round{round_n}",
        )
        for t in prior_tells[:8]
    ]


# ─── Main entry point ────────────────────────────────────────────────────


def iterative_polish(
    article: str,
    *,
    profile: LanguageProfile | None = None,
    lang: str | None = None,
    rounds: int = 3,
    target_ai_score: int = 30,
    scene: str = "analysis",
    writer_provider: ProviderArg = None,
    judge_provider: ProviderArg = None,
    allow_self_judge: bool = False,
) -> IterativeResult:
    """Run a closed-loop polish.

    Each round runs ``postprocess_humanize`` (writer) then the
    lightweight loop-judge prompt. The judge's ``tells`` from round
    ``N`` feed into round ``N+1``'s writer prompt as synthetic
    violations.

    The loop terminates when:

    1. ``judge ai_score <= target_ai_score`` — clean exit
       (``stopped_reason="target_reached"``).
    2. ``rounds`` is exhausted — soft cap
       (``stopped_reason="rounds_exhausted"``).
    3. Judge returns no usable score — abort to avoid running
       blind (``stopped_reason="judge_failed"``).

    Args:
        article: Source text.
        profile: Language plugin. Takes priority over ``lang=``.
        lang: ISO 639-1 code; same resolution rules as
            :func:`humanize_core.judge.judge`.
        rounds: Max rounds (recommended 2–4; each round costs two
            LLM calls).
        target_ai_score: Judge score at or below which the loop
            exits.
        scene: Forwarded to ``postprocess_humanize`` for plugins
            that distinguish scenes.
        writer_provider: Provider that runs the writer.
        judge_provider: Provider that runs the judge — must differ
            from ``writer_provider`` unless ``allow_self_judge``.
        allow_self_judge: Disable the same-provider collusion guard.

    Returns:
        :class:`IterativeResult` carrying every round's outcome and
        the final selected text (lowest ``ai_score`` round; ties
        broken by latest round).
    """
    if rounds < 1:
        raise ValueError(f"rounds must be ≥ 1, got {rounds}")
    if not 0 <= target_ai_score <= 100:
        raise ValueError(f"target_ai_score must be 0-100, got {target_ai_score}")

    try:
        resolved_profile, lang_code = _resolve_profile(profile, lang)
    except (ValueError, UnknownLanguage) as e:
        raise ValueError(str(e)) from None

    writer_resolved = resolve_provider(writer_provider)
    judge_resolved = resolve_provider(judge_provider)
    writer_id = provider_id(writer_resolved)
    judge_id = provider_id(judge_resolved)
    self_judge = writer_id == judge_id and writer_id is not None
    if self_judge and not allow_self_judge:
        raise ValueError(
            f"writer and judge are both {writer_id}. Collusion risk is high. "
            "Pass a different judge_provider or set allow_self_judge=True."
        )
    if self_judge:
        logger.warning(
            "[humanize_core.iterative] self-judge enabled "
            "(writer == judge == %s); judge scores are unreliable",
            writer_id,
        )

    history: list[RoundResult] = []
    current = article
    prior_tells: list[str] = []
    stopped: Literal["target_reached", "rounds_exhausted", "judge_failed"] = (
        "rounds_exhausted"
    )

    for r in range(1, rounds + 1):
        # Round 1: standard aggressive polish on ``current``.
        # Round ≥2: same polish, then a targeted refine using prior_tells.
        try:
            polished, _after, _before = postprocess_humanize(
                current,
                profile=resolved_profile,
                lang=lang_code if resolved_profile is None else None,
                scene=scene,
                provider=writer_resolved,
                force_llm=True,
            )
        except (LLMError, LLMNotConfiguredError, ValueError) as e:
            history.append(
                RoundResult(
                    round=r, polished=current, polished_len=len(current),
                    rule_score=None, ai_score=None, verdict="UNKNOWN",
                    tells=[], error=f"writer error: {e}",
                )
            )
            break

        if prior_tells and r >= 2:
            synthetic = _build_round_violations(prior_tells, r - 1)
            targeted_prompt = _build_writer_prompt(
                resolved_profile, polished, synthetic,
                scene=scene, aggressive=True,
            )
            refined = _writer_call_llm(targeted_prompt, provider=writer_resolved)
            if refined:
                polished = refined

        rule_v: float | None = None
        if resolved_profile is not None:
            rule_v = resolved_profile.detector.score(polished).total

        ai_score_v, tells, verdict = _judge_one_round(
            polished, judge_provider=judge_resolved, profile=resolved_profile,
        )
        history.append(
            RoundResult(
                round=r, polished=polished, polished_len=len(polished),
                rule_score=rule_v, ai_score=ai_score_v, verdict=verdict,
                tells=tells,
            )
        )

        current = polished
        prior_tells = tells

        if ai_score_v is None:
            stopped = "judge_failed"
            break
        if ai_score_v <= target_ai_score:
            stopped = "target_reached"
            break

    # Pick best round (lowest ai_score; ties → latest round).
    rated = [h for h in history if h.ai_score is not None and not h.error]
    if rated:
        best = min(rated, key=lambda h: (h.ai_score or 999, -h.round))
        final_text = best.polished
    elif history:
        final_text = history[-1].polished
    else:
        final_text = article

    return IterativeResult(
        final_text=final_text,
        rounds=history,
        writer_provider=writer_id,
        judge_provider=judge_id,
        target_ai_score=target_ai_score,
        stopped_reason=stopped,
        self_judge=self_judge,
    )


__all__ = [
    "IterativeResult",
    "RoundResult",
    "Verdict",
    "iterative_polish",
]
