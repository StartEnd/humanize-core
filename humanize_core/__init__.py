"""humanize-core — language-agnostic AI-text humanization framework.

This package is the framework half of the original ``humanize_zh``
v0.1.0a1 codebase. It owns:

- the protocol / plugin contracts (``Detector`` / ``NgramEngine`` /
  ``ReplacementsTable`` / ``PromptPack`` / ``LanguageProfile``)
- the language registry (``register_language`` / ``get_language``)
- the LLM provider layer (``humanize_core.llm``)
- the polish / judge / iterative dispatchers
- the ``humanize`` CLI and the FastAPI Web UI

Each language ships as a separate plugin package (e.g. ``humanize-zh``)
that registers a ``LanguageProfile`` either via direct
``register_language(...)`` call or via the ``humanize_core.languages``
entry-point group.

Public API surface is built up incrementally as Phase 2 (P2.1 → P2.8)
moves modules across from ``humanize-zh``.
"""
from __future__ import annotations

__version__ = "0.1.0a1"

__all__ = [
    "__version__",
]
