# humanize-core

Language-agnostic framework for AI-text humanization. The runtime
detects, polishes, judges, and iterates on text — but it knows
*nothing* about Chinese, English, or any other language. Each language
ships as a separate plugin package that registers a `LanguageProfile`.

## Status

**Phase 2 spike — not yet published**.

This package is the framework half of the
[`humanize-zh`](https://github.com/song/humanize-zh) v0.1.0a1 codebase,
extracted to allow sibling plugins (e.g. an English `humanize-en`
package) to share the rule + ngram + LLM-polish + iterative loop +
Web UI machinery. See `humanize-zh/docs/plan-multilang.md` for the
full extraction roadmap.

## Architecture

```
humanize_core/
├── _core/                 # protocols + language registry
│   ├── protocols.py       # Detector / NgramEngine / ReplacementsTable / PromptPack / LanguageProfile
│   └── language_registry.py
├── llm/                   # provider layer (openai / anthropic / openai-compat / callable)
├── combined.py            # rule + ngram aggregator
├── postprocess.py         # LLM polish dispatcher (accepts LanguageProfile)
├── judge.py               # LLM judge dispatcher
├── iterative.py           # closed-loop polish + judge
├── _format.py             # level-label formatting helper
├── cli/                   # `humanize` entry point (lang routing)
└── web/                   # FastAPI app (lang routing)
```

A real plugin (e.g. `humanize-zh`) ships:

```
humanize_zh/
├── _lang/zh/
│   ├── detector.py        # implements humanize_core.Detector
│   ├── ngram.py           # implements humanize_core.NgramEngine
│   ├── replacements.py    # implements humanize_core.ReplacementsTable
│   ├── prompts.py         # writer/judge templates
│   ├── profile.py         # assembles LanguageProfile + registers
│   └── data/              # rules.json, replacements.json, ngram tables
└── pyproject.toml         # entry point: humanize_core.languages = "zh = humanize_zh._lang.zh.profile:zh_profile"
```

The framework looks plugins up via `importlib.metadata.entry_points`.

## Public API (incomplete during Phase 2 spike)

```python
from humanize_core import (
    LanguageProfile,
    register_language,
    get_language,
    list_languages,
    Detector,
    NgramEngine,
    ReplacementsTable,
    PromptPack,
)
```

Every dispatcher (`judge`, `iterative_polish`, `postprocess_humanize`)
takes an optional `profile: LanguageProfile` argument; when omitted,
it looks up by `lang=` code via the registry.

## Development

```bash
uv sync --extra dev --extra ui --extra openai --extra anthropic
make test
make lint
make typecheck
```

## License

MIT.
