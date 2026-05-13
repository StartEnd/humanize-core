# Changelog

All notable changes to `humanize-core` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0a1] — 2026-05-11

First alpha release, published to TestPyPI. Framework feature-complete;
two plugins (`humanize-zh` 0.2.0a1, `humanize-en` 0.1.0a1) ship against
this version.

### Added

- **P2.0** — Repository skeleton (`pyproject.toml`, hatchling build,
  Makefile, ruff + mypy + pytest config).
- **P2.1** — `protocols.py` (Detector / NgramEngine / ReplacementsTable /
  PromptPack / LanguageProfile) + `language_registry.py` (register /
  get / list / entry-point discovery).
- **P2.2** — `llm/` provider layer (OpenAI, Anthropic, OpenAI-compat,
  callable, auto-detect registry).
- **P2.3** — `_format.py` (level-label helper) + `combined.py`
  (registry-driven rule + ngram aggregator).
- **P2.4** — `prompt.py` with EN placeholder writer/judge templates.
- **P2.5a** — `judge.py` (language-agnostic LLM editorial review,
  7-field verdict, `format_report`).
- **P2.5b** — `postprocess.py` (registry-driven LLM polish pipeline,
  deterministic fallback, lang dispatch).
- **P2.5c** — `iterative.py` (closed-loop writer/judge polish,
  self-judge detection, round history).
- **P2.6** — `web/` FastAPI + HTMX app factory (`create_app`),
  JSON API endpoints, optional token auth + rate limiting.
- **P2.7** — `cli/` `humanize` command-line entry point
  (`detect`, `polish`, `judge`, `languages`, `providers`, `ui`).
- 260 tests, 92% coverage.

[0.1.0a1]: https://test.pypi.org/project/humanize-core/0.1.0a1/
