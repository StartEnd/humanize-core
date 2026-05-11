"""Allow ``python -m humanize_core.web`` to launch a dev server.

This entry point spins up the *JSON-only* core app — no UI templates
are wired in. To get the full HTMX UI use the bundled plugin's CLI
(e.g. ``humanize-zh ui``) which calls ``create_app`` with its own
templates directory.
"""
from __future__ import annotations

import argparse
import logging
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m humanize_core.web",
        description=(
            "Run the humanize-core web API (FastAPI, JSON-only). "
            "For the HTMX UI, install a language plugin "
            "(e.g. humanize-zh) and run its CLI."
        ),
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--reload", action="store_true",
        help="auto-reload on code change (dev only)",
    )
    args = parser.parse_args(argv)

    try:
        import uvicorn
    except ImportError:
        print(
            "error: 'uvicorn' is required. "
            "Install with: pip install 'humanize-core[ui]'",
            file=sys.stderr,
        )
        return 2

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print(f"humanize-core JSON API: http://{args.host}:{args.port}/")
    print("  endpoints: /api/detect /api/polish /api/judge /api/providers /api/languages")
    uvicorn.run(
        "humanize_core.web.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
