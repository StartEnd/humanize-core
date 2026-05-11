"""humanize_core.web — language-agnostic FastAPI + HTMX UI.

The core web module is registry-driven: every endpoint takes a
``lang`` form field, looks up the corresponding
:class:`humanize_core.LanguageProfile`, and routes
``detect / polish / judge / iterative`` through the profile.

Templates live in language plugins (e.g. ``humanize-zh`` ships its
own ``templates/`` dir with ZH UI text). The core ``create_app``
factory accepts a ``templates_dir`` argument; pass ``None`` to get a
JSON-only API server with zero UI surface.

Run::

    humanize-core ui                              # CLI subcommand
    python -m humanize_core.web                   # equivalent
    uvicorn humanize_core.web.app:app             # production
"""
from ._security import AbuseControlConfig, AbuseControlMiddleware
from .app import create_app

__all__ = [
    "AbuseControlConfig",
    "AbuseControlMiddleware",
    "create_app",
]
