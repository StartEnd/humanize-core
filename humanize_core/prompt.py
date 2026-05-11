"""humanize_core.prompt — framework-level prompt templates.

These are *placeholder* English templates that the framework falls
back to when ``lang="en"`` is requested but no real ``humanize-en``
plugin has been registered. They live in the core package (rather
than in any per-language plugin) because:

1. They have to ship with the framework so that ``humanize-core`` is
   useful by itself for English LLM-only polishing — even when no
   plugin is installed.
2. They are deliberately self-contained — no rule-list injection, no
   detector dependency — so they work without a plugin.
3. Once a real ``humanize-en`` plugin lands (Phase 3), these constants
   move to that plugin's ``PromptPack`` and the dispatcher prefers
   the plugin templates over these fallbacks.

When ZH is the target language, callers go through
``humanize_zh.prompt.build_humanize_postprocess_prompt`` which is
plugin-internal and uses the rich rule-list builder. The framework
dispatcher (added in P2.5) routes between the two.
"""
from __future__ import annotations

# ── Postprocess placeholder (EN, LLM-only) ──────────────────────────────
# No rule-list injection — the 5 principles are inlined so the prompt
# is self-contained even when no detector / replacement table exists.
POSTPROCESS_PROMPT_EN = """# Task: De-AI polishing pass

You are a senior English editor trained to spot and strip AI-generated tell-signs.

## Input

Below is a long-form English article produced by an LLM. It may still carry AI
writing tics such as filler openers, templated structure, metaphor overload,
and sanitized neutrality.

---
{ARTICLE}
---

## Fix these categories (each is a retraction-level signal)

1. **Filler openers & bureaucratic hedging** — remove "It's worth noting",
   "In conclusion", "To put it simply", "At its core", "In today's world",
   "One might argue", "Needless to say".
2. **Template shapes** — no three-part enumerations ("First, Second, Finally"),
   no mechanical "On one hand / On the other hand", no uniformly-sized paragraphs.
3. **Rhythm** — mix sentence lengths. At least three distinct paragraph
   openings (concrete number / rhetorical question / contrast / quote /
   narrative / blunt claim). No brick-wall paragraphs.
4. **Trust the reader** — state facts directly. Cut metaphors that translate
   data into abstractions ("signal and noise", "the canvas", "a spectrum").
5. **No fake human details** — remove fabricated scenes ("at 3am last Tuesday"),
   invented first-person experience ("I spoke to a founder"), and made-up
   quotes unless explicitly grounded in the source material.

## Also watch for

- Sanitized hedges stacked together ("perhaps", "might", "could be").
- Collaborative chat residue ("Let me know if you need more!", "Hope this helps").
- Empty uplift ("the future looks bright", "a promising frontier").
- Universal claims dressed up as insight ("at the end of the day", "ultimately").

## Output

Return the **full polished article** only. No preface, no explanation.

**Preserve exactly**:
- All markdown structure (headings, lists, tables, fenced code)
- All inline code and URLs
- All numbers, percentages, currency, and dates (do not round or restate)
- Named entities (domains, usernames, product names)
- The final references / sources section, if any — every link must survive

**Only rewrite**: phrasing, transitions, sentence shape, AI-flavored clichés.
**Do not rewrite**: facts, numbers, section order, links.
"""


# ── Judge placeholder (EN, structured-JSON output) ──────────────────────
JUDGE_PROMPT_EN = """# Task: Final editorial review of a long-form English article

You are an independent editor reviewing deep-analysis long-form articles.
You do not rewrite the piece. You output a **structured JSON review only**.

## Bar for publication

Publishable = a reader will believe it, share it, and remember 1-2 concrete
takeaways after closing the tab.

Concrete criteria:
1. **Falsifiable claims** — not universal truisms, but specific assertions
   that a counter-example could refute.
2. **Each claim has evidence chain** — every core assertion backed by ≥2
   specific numbers or facts.
3. **Structure driven by questions** — not template filling (intro / body /
   conclusion / 5W2H shell).
4. **No fabricated human flavor** — no invented scenes ("at 3am last Tuesday"),
   no fake first-person experience ("a founder told me"), no made-up quotes.
5. **Memorable takeaways** — reader can restate ≥1 counter-intuitive concrete
   conclusion from memory.

## Required JSON output (no markdown wrapper)

```
{{
  "publishable": <bool>,
  "worst_ai_sections": [
    {{"para": "<first 30 chars of paragraph>", "reason": "<specific AI tell>"}}
  ],
  "unsupported_claims": [
    {{"claim": "<claim from article>", "missing_evidence": "<what's missing>"}}
  ],
  "template_smell": ["<concrete templated structure, not vague>"],
  "fake_human_details": ["<fabricated scene / experience quoted from article>"],
  "best_theses": ["<strongest claim, quoted, why it works>"],
  "rewrite_brief": "<3-5 sentences telling the author what to change, <200 chars>"
}}
```

## Field notes

- `publishable`: true only if all issues are minor AND ≥1 best_thesis.
- `worst_ai_sections`: pick the worst 2-5 (not all paragraphs).
- `unsupported_claims`: up to 5.
- `template_smell`: give concrete examples, not vague "feels a bit template".
- `fake_human_details`: quote exact fabricated passages.
- `best_theses`: 1-3 strongest claims with reasoning.
- `rewrite_brief`: 3-5 sentences, no fluff.

## Forbidden

- No text outside the JSON (no markdown fences, no explanation).
- No emoji inside field values.
- No platitudes ("good start", "needs work").
- Do not duplicate things a regex detector already catches (bad phrases,
  cliche sentences); focus on semantic issues.

---

## Article under review

{ARTICLE}
"""


# ── Loop-judge placeholder (EN) ─────────────────────────────────────────
# Used by ``humanize_core.iterative.iterative_polish`` (lands in P2.5)
# as the in-loop AI-likelihood probe. A real EN plugin will ship a
# version of this on its ``PromptPack.loop_judge_user_template``.
LOOP_JUDGE_PROMPT_EN = """You are an AI-text detector. Estimate how likely the
text below is AI-generated (LLM-written).

Evaluation axes (same family as GPTZero / Originality — transformer perplexity):
- Sentence uniformity (template-like = AI)
- Paragraph opener diversity (uniform = AI)
- Filler density ("It's worth noting", "In conclusion", "needless to say")
- Abstract vs concrete (more abstract = more AI)
- Human markers (subjective claim, uncertainty, self-correction, voice)

Input:
---
{ARTICLE}
---

Output strict JSON, no markdown:

{{
  "ai_score": <int 0-100, 0=human-like, 100=clearly AI>,
  "tells": [
    "<concrete sentence/paragraph that looks AI, ≤30 words>"
  ],
  "verdict": "<HUMAN_LIKE | BORDERLINE | AI_LIKE>"
}}

tells: 3-8 entries, must be specific phrases visible in the input.
"""


__all__ = [
    "POSTPROCESS_PROMPT_EN",
    "JUDGE_PROMPT_EN",
    "LOOP_JUDGE_PROMPT_EN",
]
