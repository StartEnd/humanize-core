"""Tests for the language-agnostic level-label formatter.

Compared to the original ZH ``_format.level_label`` (which had Chinese
labels baked in), the framework version takes the labels as an
explicit argument. These tests pin:

1. **Band cut-offs** — the four thresholds (25 / 50 / 75) must not
   drift; both ``level_key`` and ``level_label`` rely on them.
2. **Localization fallback** — when the supplied labels dict is missing
   a band's key, ``level_label`` must return the bare key rather than
   raising — so a malformed plugin still renders something readable.
3. **Out-of-range inputs** — values outside ``[0, 100]`` get clamped
   to the nearest band rather than raising (the calibration data has
   no defined behaviour out there, and refusing the input would
   surprise callers).
"""
from __future__ import annotations

import pytest

from humanize_core import LEVEL_KEYS, level_key, level_label

ZH_LABELS = {
    "LOW": "LOW (基本像人写的)",
    "MEDIUM": "MEDIUM (有些 AI 痕迹)",
    "HIGH": "HIGH (大概率 AI 生成)",
    "VERY_HIGH": "VERY HIGH (几乎确定是 AI)",
}
EN_LABELS = {
    "LOW": "LOW (looks human-written)",
    "MEDIUM": "MEDIUM (some AI tells)",
    "HIGH": "HIGH (likely AI-generated)",
    "VERY_HIGH": "VERY HIGH (almost certainly AI)",
}


def test_level_keys_constant_is_stable() -> None:
    """Plugins read these keys verbatim — must not drift."""
    assert LEVEL_KEYS == ("LOW", "MEDIUM", "HIGH", "VERY_HIGH")


@pytest.mark.parametrize(
    ("prob", "expected"),
    [
        (-1.0, "LOW"),  # clamped from below
        (0.0, "LOW"),
        (24.99, "LOW"),
        (25.0, "MEDIUM"),  # band boundary inclusive of lower bound
        (49.99, "MEDIUM"),
        (50.0, "HIGH"),
        (74.99, "HIGH"),
        (75.0, "VERY_HIGH"),
        (100.0, "VERY_HIGH"),
        (200.0, "VERY_HIGH"),  # clamped from above
    ],
)
def test_level_key_band_boundaries(prob: float, expected: str) -> None:
    assert level_key(prob) == expected


def test_level_label_uses_zh_labels() -> None:
    assert level_label(10, ZH_LABELS) == "LOW (基本像人写的)"
    assert level_label(40, ZH_LABELS) == "MEDIUM (有些 AI 痕迹)"
    assert level_label(60, ZH_LABELS) == "HIGH (大概率 AI 生成)"
    assert level_label(80, ZH_LABELS) == "VERY HIGH (几乎确定是 AI)"


def test_level_label_uses_en_labels_for_same_bands() -> None:
    """The bands are language-agnostic; only the label strings differ."""
    assert level_label(10, EN_LABELS) == "LOW (looks human-written)"
    assert level_label(40, EN_LABELS) == "MEDIUM (some AI tells)"
    assert level_label(60, EN_LABELS) == "HIGH (likely AI-generated)"
    assert level_label(80, EN_LABELS) == "VERY HIGH (almost certainly AI)"


def test_level_label_falls_back_to_key_for_missing_label() -> None:
    """A malformed plugin (missing key) must not crash the pipeline."""
    partial = {"LOW": "low"}
    assert level_label(10, partial) == "low"
    assert level_label(50, partial) == "HIGH"  # missing key → bare key string


def test_level_label_falls_back_for_empty_mapping() -> None:
    """Completely empty mapping still renders something."""
    assert level_label(10, {}) == "LOW"
    assert level_label(90, {}) == "VERY_HIGH"
