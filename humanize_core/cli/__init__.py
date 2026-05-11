"""humanize_core.cli — top-level ``humanize`` command.

Run via the installed entry point::

    humanize detect article.md --lang zh
    humanize polish article.md --lang en --provider deepseek
    humanize judge  article.md --lang zh --writer deepseek --judge anthropic
    humanize languages          # list installed plugins
    humanize providers          # list detectable LLM providers
    humanize ui                 # launch the JSON-only API server

or, equivalently::

    python -m humanize_core.cli detect article.md --lang zh
"""
from .main import main

__all__ = ["main"]
