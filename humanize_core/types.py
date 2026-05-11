"""humanize_core.types — small cross-module value objects.

These are *internal* helpers that ``humanize_core.postprocess`` /
``humanize_core.iterative`` use to avoid reaching into any language
plugin's concrete dataclasses. Plugins satisfy the protocols via
*structural* typing (see :mod:`humanize_core.protocols`) but the core
sometimes needs to *construct* a violation-shaped object itself — for
example when the iterative loop turns a judge's ``tells`` list back
into synthetic violations for the next writer round. That construction
cannot depend on any plugin's package, so we ship a minimal shape
here.

The shape is *duck-compatible* with ``humanize_zh.detect.Violation`` —
anything reading ``.category`` / ``.rule`` / ``.weight`` / ``.count`` /
``.sample`` will work against either type.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LoopTellViolation:
    """Synthetic violation constructed from a judge ``tell`` string.

    Emitted by :func:`humanize_core.iterative.iterative_polish` round
    ``N+1`` to feed the previous round's judge-identified weak spots
    back into the writer prompt — see design notes in the iterative
    module docstring.

    Fields mirror ``humanize_zh.detect.Violation`` so a plugin's
    ``writer_prompt_builder`` can format it without distinguishing
    source-of-origin. Default ``category`` / ``rule`` values reflect
    the provenance so plugin logs remain legible.
    """

    sample: str
    """A concrete passage from the previous round's judge output
    (≤200 chars, pre-truncated by the caller). This is what the
    writer is being told to fix next round."""

    category: str = "judge_tell"
    rule: str = ""
    """Typically ``f"round{N}"`` so a plugin's logs can see which
    iteration produced the tell."""

    weight: int = 10
    """Nominal weight — the iterative loop does not re-score these
    against a rule library, so the number is advisory only. ``10``
    matches the ZH convention for a medium-severity hit."""

    count: int = 1


__all__ = ["LoopTellViolation"]
