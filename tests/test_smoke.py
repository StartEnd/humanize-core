"""Smoke test for the empty humanize-core skeleton.

Once Phase 2 finishes moving the framework over, this file gets
replaced by the real protocol / registry / pipeline tests. For now it
just guards the package import + the version pin so that ``make test``
on a freshly cloned ``humanize-core`` does not return zero collected
items (which CI configurations may treat as failure).
"""
from __future__ import annotations


def test_package_imports() -> None:
    """The bare package must import without side effects."""
    import humanize_core

    assert humanize_core.__version__ == "0.1.0a1"


def test_version_matches_pyproject() -> None:
    """``__version__`` must agree with the version declared in
    ``pyproject.toml``; otherwise wheel builds and ``pip show`` diverge.
    """
    from pathlib import Path

    import tomllib

    import humanize_core  # noqa: I001  — local import to avoid bringing this name into module scope

    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    assert data["project"]["version"] == humanize_core.__version__
