"""humanize_core.cli.main — language-agnostic ``humanize`` CLI.

Subcommands:

- ``humanize detect FILE --lang LANG [--json] [--has-notes]``
- ``humanize polish FILE --lang LANG [-o OUT] [--scene S] [--provider P]``
- ``humanize judge FILE --lang LANG [-o OUT] [--writer W] [--judge J]
                    [--json] [--allow-self-judge]``
- ``humanize languages``        — list registered language plugins
- ``humanize providers``        — list detectable LLM providers
- ``humanize ui [--host H --port P]`` — launch the JSON-only API server

Language resolution:

- ``--lang`` is required *unless* exactly one plugin is registered, in
  which case it auto-defaults to that plugin (with an INFO log when
  ``-v`` is set).
- Zero plugins registered: every subcommand that needs a profile
  exits with a hint to install one (e.g. ``pip install humanize-zh``).
- ``polish --lang en`` and ``judge --lang en`` keep working with no
  plugin via the framework's EN fallback prompts.

Environment:

- ``HUMANIZE_CORE_NO_DOTENV=1`` disables the dotenv loader (used by
  tests to keep process env hermetic).
- Loaded dotenv files: ``./.env`` then ``~/.humanize-core.env``.
  Variables already in ``os.environ`` are *not* overwritten.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import NoReturn

from .. import __version__
from .. import llm as _llm_module
from ..combined import combined_score
from ..judge import format_report, judge
from ..language_registry import UnknownLanguage, get_language, list_languages
from ..postprocess import postprocess_humanize
from ..protocols import LanguageProfile

logger = logging.getLogger("humanize_core")


# ─── Small helpers ────────────────────────────────────────────────────────


def _die(msg: str, code: int = 1) -> NoReturn:
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(code)


def _read_file(path_str: str) -> tuple[Path, str]:
    """Read a UTF-8 file or exit with a friendly error."""
    path = Path(path_str)
    if not path.exists():
        _die(f"file not found: {path}", code=2)
    if not path.is_file():
        _die(f"not a file: {path}", code=2)
    try:
        return path, path.read_text(encoding="utf-8")
    except UnicodeDecodeError as e:
        _die(f"cannot read {path} as UTF-8: {e}", code=2)


def _ensure_provider(name: str | None = None) -> None:
    """Ensure an LLM provider is active. Try explicit name then autodetect."""
    if _llm_module.has_active():
        return
    if name:
        detected = _llm_module.autodetect(prefer=[name])
        if detected is None:
            _die(
                f"provider {name!r} not available from env. Set its API key "
                f"or pass an LLMProvider instance via SDK."
            )
        return
    if _llm_module.autodetect() is None:
        _die(
            "no LLM provider configured. Set one of "
            f"{_llm_module.required_env_keys_hint()}."
        )


def _resolve_lang(arg_lang: str | None) -> str:
    """Resolve the effective language code for this invocation.

    Rules:

    1. ``--lang`` explicit → use it (validity checked by callers when
       they look up the registry).
    2. ``--lang`` absent + exactly one plugin → that plugin's code.
    3. ``--lang`` absent + zero plugins → exit with an install hint.
    4. ``--lang`` absent + multiple plugins → exit asking the user to
       disambiguate.
    """
    if arg_lang:
        return arg_lang
    codes = list_languages()
    if len(codes) == 1:
        logger.info("[humanize] auto-selecting only-installed language: %s", codes[0])
        return codes[0]
    if not codes:
        _die(
            "no language plugin installed. Install one with e.g. "
            "`pip install humanize-zh`, or pass --lang en to use the "
            "framework LLM-only fallback (polish / judge only)."
        )
    _die(
        f"multiple languages installed ({', '.join(codes)}); "
        f"please pass --lang to disambiguate."
    )


def _require_profile(lang: str) -> LanguageProfile:
    """Look up ``lang`` in the registry; die with a friendly message on miss."""
    try:
        return get_language(lang)
    except UnknownLanguage as e:
        _die(str(e))


# ─── detect ──────────────────────────────────────────────────────────────


def cmd_detect(args: argparse.Namespace) -> int:
    """Rule + ngram + combined detection. Requires a registered profile.

    Per the multi-lang plan, ``detect`` is the *only* subcommand that
    has no EN-fallback: rule scoring and ngram scoring are both
    plugin-supplied data, so without a plugin there is nothing to
    score against.
    """
    lang = _resolve_lang(args.lang)
    profile = _require_profile(lang)
    path, text = _read_file(args.file)

    cs = combined_score(text, profile=profile, has_notes=args.has_notes)

    if args.json:
        payload = {
            "file": str(path),
            "lang": lang,
            "chars": len(text),
            "rule": {
                "probability": cs.rule_probability,
                "level": cs.rule_level,
                "violations": [
                    {
                        "category": getattr(v, "category", ""),
                        "rule": getattr(v, "rule", ""),
                        "count": getattr(v, "count", 0),
                        "sample": getattr(v, "sample", ""),
                    }
                    for v in cs.rule_violations
                ],
            },
            "ngram": {
                "probability": cs.ngram_probability,
                "level": cs.ngram_level,
                "available": cs.ngram_available,
            },
            "combined": {
                "probability": cs.combined_probability,
                "level": cs.combined_level,
            },
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    print("# AI detection report")
    print(f"file:    {path}")
    print(f"lang:    {lang}")
    print(f"chars:   {len(text):,}")
    print()
    print(f"rule:      {cs.rule_probability:>5.1f} / 100  ({cs.rule_level})")
    suffix = "" if cs.ngram_available else "  [resources missing]"
    print(
        f"ngram:     {cs.ngram_probability:>5.1f} / 100  "
        f"({cs.ngram_level}){suffix}"
    )
    print(
        f"combined:  {cs.combined_probability:>5.1f} / 100  "
        f"({cs.combined_level})"
    )

    if cs.rule_violations:
        print()
        print("top violations:")
        for v in cs.rule_violations[:10]:
            sample = getattr(v, "sample", "")
            sample = sample[:50] + ("..." if len(sample) > 50 else "")
            cat = getattr(v, "category", "?")
            rule = getattr(v, "rule", "?")
            count = getattr(v, "count", 0)
            print(f"  - {cat}.{rule} x{count}: {sample!r}")

    return 0


# ─── polish ──────────────────────────────────────────────────────────────


def cmd_polish(args: argparse.Namespace) -> int:
    """LLM polish pass. Works for any registered language and for
    ``--lang en`` even with no EN plugin (framework fallback path).
    """
    lang = _resolve_lang(args.lang)
    _ensure_provider(args.provider)
    path, text = _read_file(args.file)

    out_path = Path(args.out) if args.out else path.with_suffix(".polished.md")

    try:
        polished, after, before = postprocess_humanize(
            text,
            lang=lang,
            scene=args.scene,
            provider=args.provider,
        )
    except ValueError as e:
        _die(str(e))

    out_path.write_text(polished, encoding="utf-8")
    print(f"output: {out_path}")
    if before is not None and after is not None:
        delta = before.total - after.total
        print(
            f"  AI score: {before.total:.1f} -> {after.total:.1f} "
            f"(delta {delta:+.1f})"
        )
    elif lang == "en":
        print("  (lang=en: rule/ngram scoring skipped; LLM-only polish)")
    return 0


# ─── judge ───────────────────────────────────────────────────────────────


def cmd_judge(args: argparse.Namespace) -> int:
    """LLM editorial review. Returns exit-code 3 on parse/runtime errors so
    CI pipelines can distinguish a clean "needs revision" verdict
    (exit 0) from a broken pipeline (exit 3).
    """
    lang = _resolve_lang(args.lang)
    if args.judge is None:
        _ensure_provider(None)
    path, text = _read_file(args.file)

    result = judge(
        text,
        lang=lang,
        writer_provider=args.writer,
        judge_provider=args.judge,
        allow_self_judge=args.allow_self_judge,
    )

    out_path = Path(args.out) if args.out else path.with_suffix(".judge.md")

    # Exit 3 covers both error envelopes — ``_error`` (pre-LLM
    # validation / collusion / provider failure) and ``_parse_error``
    # (LLM responded but JSON was unusable). Both are pipeline
    # failures distinct from a clean "needs revision" verdict.
    is_error = "_error" in result or "_parse_error" in result

    if args.json:
        rendered = json.dumps(result, ensure_ascii=False, indent=2)
        print(rendered)
        if args.out:
            out_path.write_text(rendered, encoding="utf-8")
            print(f"\nreport saved: {out_path}", file=sys.stderr)
        return 3 if is_error else 0

    report = format_report(result)
    print(report)
    out_path.write_text(report, encoding="utf-8")
    print(f"\nreport saved: {out_path}", file=sys.stderr)
    return 3 if is_error else 0


# ─── languages / providers ───────────────────────────────────────────────


def cmd_languages(args: argparse.Namespace) -> int:
    """Print the registered language plugins."""
    codes = list_languages()
    if not codes:
        print(
            "no language plugins installed.\n"
            "  install one with e.g.: pip install humanize-zh"
        )
        return 0
    print(f"{'code':<8} {'display name':<28} ngram  metadata")
    print("-" * 80)
    for code in codes:
        profile = get_language(code)
        has_ngram = "yes" if profile.ngram_engine is not None else "no"
        meta = ", ".join(f"{k}={v}" for k, v in sorted(profile.metadata.items()))
        print(
            f"{code:<8} {profile.display_name:<28} {has_ngram:<6} {meta}"
        )
    return 0


def cmd_providers(args: argparse.Namespace) -> int:
    """List providers auto-detectable from environment variables."""
    rows = _llm_module.list_providers()
    print(f"{'provider':<12} {'env var':<22} {'status':<12}")
    print("-" * 48)
    available: list[str] = []
    for row in rows:
        marker = "available" if row["available"] else "(not set)"
        print(f"{row['name']:<12} {row['env']:<22} {marker}")
        if row["available"]:
            available.append(row["name"])
    print()
    if available:
        print(f"active provider will autodetect: {available[0]}")
    else:
        print("no providers detected. Set at least one env var above.")
    return 0


def cmd_ui(args: argparse.Namespace) -> int:
    """Launch the framework JSON-only API server.

    The full HTMX UI lives in language plugins; install a plugin
    (e.g. ``humanize-zh``) and run its ``ui`` CLI to get the
    template-rendered surface.
    """
    try:
        import uvicorn
    except ImportError:
        _die(
            "the 'ui' extra is required to run the web UI. "
            "Install with: pip install 'humanize-core[ui]'"
        )
    print(f"humanize-core JSON API: http://{args.host}:{args.port}/")
    print(
        "  endpoints: /api/detect /api/polish /api/judge "
        "/api/providers /api/languages"
    )
    uvicorn.run(
        "humanize_core.web.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


# ─── Argparse construction ───────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="humanize",
        description=(
            "Language-agnostic AI text humanization — "
            "detect / polish / judge / iterative."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  humanize detect article.md --lang zh\n"
            "  humanize polish article.md --lang zh -o polished.md\n"
            "  humanize polish article.md --lang en --provider openai\n"
            "  humanize judge  article.md --lang zh --judge anthropic\n"
            "  humanize languages\n"
            "  humanize providers\n"
            "  humanize ui --port 8765\n"
        ),
    )
    p.add_argument(
        "--version", action="version", version=f"humanize-core {__version__}"
    )
    p.add_argument(
        "-v", "--verbose", action="store_true", help="enable INFO logging",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # detect
    sp = sub.add_parser("detect", help="rule + ngram + combined detection")
    sp.add_argument("file", help="path to .md / .txt file")
    sp.add_argument("--json", action="store_true", help="emit JSON")
    sp.add_argument(
        "--has-notes", action="store_true",
        help="article has a notes file (relaxes fake_human-style rules)",
    )
    sp.add_argument(
        "--lang", default=None,
        help="language code; required unless exactly one plugin is installed",
    )
    sp.set_defaults(func=cmd_detect)

    # polish
    sp = sub.add_parser("polish", help="LLM polish (de-AI rewrite)")
    sp.add_argument("file", help="path to .md / .txt file")
    sp.add_argument("-o", "--out", help="output path (default: <file>.polished.md)")
    sp.add_argument(
        "--scene", default="analysis",
        help="plugin-defined scene tag (default: analysis)",
    )
    sp.add_argument("--lang", default=None, help="language code; see `humanize languages`")
    sp.add_argument(
        "--provider", default=None,
        help="LLM provider name (openai / anthropic / deepseek / ...)",
    )
    sp.set_defaults(func=cmd_polish)

    # judge
    sp = sub.add_parser("judge", help="LLM editorial review")
    sp.add_argument("file", help="path to .md / .txt file")
    sp.add_argument("-o", "--out", help="output report path")
    sp.add_argument("--lang", default=None, help="language code")
    sp.add_argument(
        "--writer", default=None,
        help="writer provider (collusion-check only; not invoked)",
    )
    sp.add_argument("--judge", default=None, help="judge provider")
    sp.add_argument("--json", action="store_true", help="emit JSON instead of report")
    sp.add_argument(
        "--allow-self-judge", action="store_true",
        help="bypass writer-vs-judge collusion guard (not recommended)",
    )
    sp.set_defaults(func=cmd_judge)

    # languages
    sp = sub.add_parser("languages", help="list registered language plugins")
    sp.set_defaults(func=cmd_languages)

    # providers
    sp = sub.add_parser("providers", help="list auto-detectable LLM providers")
    sp.set_defaults(func=cmd_providers)

    # ui
    sp = sub.add_parser(
        "ui", help="launch the framework JSON-only API server",
    )
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=8765)
    sp.add_argument(
        "--reload", action="store_true",
        help="auto-reload on code change (dev only)",
    )
    sp.set_defaults(func=cmd_ui)

    return p


# ─── dotenv loader ───────────────────────────────────────────────────────


def _load_dotenv(path: Path) -> int:
    """Minimal .env loader. Returns # of vars set.

    Only sets keys not already present in ``os.environ`` so the
    shell env always wins over file-based defaults.
    """
    if not path.is_file():
        return 0
    n = 0
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
            n += 1
    return n


# ─── Main entry ──────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    The dotenv loader runs first so subsequent provider-resolution
    calls see the file-supplied API keys. Set
    ``HUMANIZE_CORE_NO_DOTENV=1`` in test environments to keep the
    process env hermetic.
    """
    loaded = 0
    if os.environ.get("HUMANIZE_CORE_NO_DOTENV") != "1":
        loaded += _load_dotenv(Path.cwd() / ".env")
        loaded += _load_dotenv(Path.home() / ".humanize-core.env")

    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(message)s",
    )
    if loaded and args.verbose:
        logger.info("[humanize] loaded %d vars from .env files", loaded)

    try:
        return args.func(args) or 0
    except KeyboardInterrupt:
        print("\n[humanize] interrupted", file=sys.stderr)
        return 130
    except SystemExit as e:
        # ``_die()`` uses ``sys.exit()`` so SystemExit reaches here when
        # ``main`` is invoked programmatically (tests, library users).
        # Convert to an integer return code so callers do not need to
        # wrap ``main()`` in ``pytest.raises(SystemExit)``. ``argparse``
        # SystemExit (e.g. ``--version``) is raised earlier inside
        # ``parse_args`` and therefore bypasses this handler.
        code = e.code
        if isinstance(code, int):
            return code
        return 0 if code is None else 1
    except Exception as e:  # noqa: BLE001 — top-level safety net
        if args.verbose:
            logger.exception("unexpected error")
        else:
            print(f"error: {e}", file=sys.stderr)
            print("run with -v to see the full traceback", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
