"""humanize_core._format — language-agnostic level-label formatter.

The original ``humanize_zh._format`` had Chinese label strings
hard-coded. The framework version takes the ``labels`` dict as an
explicit argument so each language plugin supplies its own
localization via :attr:`LanguageProfile.level_labels`.

Calibration source for the band cut-offs: HC3-Chinese 300+300
human/AI samples (see ZH ``patterns.json::_meta``). The cut-offs
turned out to also be reasonable for English when validated against
the RAID-en sample in P1.12 — they're band thresholds, not language-
specific tuning.
"""
from __future__ import annotations

from collections.abc import Mapping

# Canonical keys every plugin's ``level_labels`` must populate.
LEVEL_KEYS: tuple[str, str, str, str] = ("LOW", "MEDIUM", "HIGH", "VERY_HIGH")


def level_key(prob: float) -> str:
    """Map a 0-100 AI-probability to one of :data:`LEVEL_KEYS`.

    Useful when callers want the raw band identifier (e.g. for
    metrics aggregation) without any localization.

    Thresholds (inclusive of lower bound):
        - ``[0, 25)``   → ``"LOW"``
        - ``[25, 50)``  → ``"MEDIUM"``
        - ``[50, 75)``  → ``"HIGH"``
        - ``[75, 100]`` → ``"VERY_HIGH"``

    Values outside ``[0, 100]`` are clamped to the nearest band (no
    exception) — the calibration data has no defined behaviour outside
    that range so refusing the input would surprise callers.
    """
    if prob < 25:
        return "LOW"
    if prob < 50:
        return "MEDIUM"
    if prob < 75:
        return "HIGH"
    return "VERY_HIGH"


def level_label(prob: float, labels: Mapping[str, str]) -> str:
    """Map a 0-100 AI-probability score to a localized label string.

    Args:
        prob: AI probability in ``[0, 100]``.
        labels: per-language label mapping; typically
            ``profile.level_labels``. Must populate at least the four
            :data:`LEVEL_KEYS` keys. A missing key falls back to the
            bare key string (so a malformed plugin still renders
            something readable instead of crashing the pipeline).

    Returns:
        The localized label string ready for CLI / Web rendering.
    """
    return labels.get(level_key(prob), level_key(prob))


__all__ = ["LEVEL_KEYS", "level_key", "level_label"]
