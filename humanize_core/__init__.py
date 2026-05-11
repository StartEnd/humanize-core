"""humanize-core — language-agnostic AI-text humanization framework.

This package is the framework half of the original ``humanize_zh``
v0.1.0a1 codebase. It owns:

- the protocol / plugin contracts (``Detector`` / ``NgramEngine`` /
  ``ReplacementsTable`` / ``PromptPack`` / ``LanguageProfile``)
- the language registry (``register_language`` / ``get_language``)
- the LLM provider layer (``humanize_core.llm``)
- the level-label formatter (``humanize_core._format.level_label``)
- the rule+ngram aggregator (``humanize_core.combined_score``)
- the polish / judge / iterative dispatchers                  [P2.4-P2.5]
- the ``humanize`` CLI and the FastAPI Web UI                 [P2.6-P2.7]

Each language ships as a separate plugin package (e.g. ``humanize-zh``)
that registers a ``LanguageProfile`` either via direct
``register_language(...)`` call or via the ``humanize_core.languages``
entry-point group.

Public API surface is built up incrementally as Phase 2 (P2.1 → P2.8)
moves modules across from ``humanize-zh``.
"""
from __future__ import annotations

from ._format import LEVEL_KEYS, level_key, level_label
from .combined import CombinedScore, combined_score
from .iterative import IterativeResult, RoundResult, Verdict, iterative_polish
from .judge import format_report, judge
from .language_registry import (
    ENTRY_POINT_GROUP,
    LanguageAlreadyRegistered,
    UnknownLanguage,
    get_language,
    list_languages,
    list_profiles,
    register_language,
    reset_for_tests,
    unregister_language,
)
from .postprocess import postprocess_humanize
from .prompt import (
    JUDGE_PROMPT_EN,
    LOOP_JUDGE_PROMPT_EN,
    POSTPROCESS_PROMPT_EN,
)
from .protocols import (
    Detector,
    LanguageProfile,
    NgramEngine,
    NgramScoreResult,
    PromptPack,
    ReplacementsTable,
    RuleScoreResult,
)

__version__ = "0.1.0a1"

__all__ = [
    "__version__",
    # protocols
    "Detector",
    "NgramEngine",
    "NgramScoreResult",
    "PromptPack",
    "ReplacementsTable",
    "RuleScoreResult",
    "LanguageProfile",
    # registry
    "ENTRY_POINT_GROUP",
    "LanguageAlreadyRegistered",
    "UnknownLanguage",
    "get_language",
    "list_languages",
    "list_profiles",
    "register_language",
    "reset_for_tests",
    "unregister_language",
    # formatting
    "LEVEL_KEYS",
    "level_key",
    "level_label",
    # combined detector
    "CombinedScore",
    "combined_score",
    # dispatchers
    "postprocess_humanize",
    "judge",
    "format_report",
    "iterative_polish",
    "IterativeResult",
    "RoundResult",
    "Verdict",
    # EN placeholder templates (fallback until humanize-en plugin lands)
    "POSTPROCESS_PROMPT_EN",
    "JUDGE_PROMPT_EN",
    "LOOP_JUDGE_PROMPT_EN",
]
