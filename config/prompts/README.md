# Coding prompts for the LLM coders

Decision log 2026-12-13 (validation design and prompts). Settings: `validation.llm.prompt` in `config/params.yaml`.
This README is not part of any prompt and is not hashed.

| File | Role |
|:-----|:-----|
| `coder_v0_main.md` | The prompt every model codes from (validation sample, pilot, DSL windows). |
| `coder_v1_paraphrase.md` | Paraphrase 1, for the prompt-stability check (exploratory): same content, reworded, scales as lists. |
| `coder_v2_paraphrase.md` | Paraphrase 2, for the same check: three questions (relevance, securitisation, favourability), window before the speech. |
| `output_states.txt` | Reply format for China, Russia and Germany (relevance, securitisation, favourability). |
| `output_net_zero.txt` | Reply format for Net Zero (relevance, securitisation). |

## Where the text comes from

- **Rubric (main prompt).** The section from "**Relevance.**" to the end of the second edge-case table is the
  author's rubric exactly as the human coder reads it, produced by
  `hansard_sec.validation.llm.rubric_from_manuscript()` from `07_Writing/appendices.qmd` (Appendix D) and
  `07_Writing/5600608_PO366-Supplement.qmd` (edge-case tables). Two mechanical changes only: the LaTeX
  cross-reference becomes "(see the edge cases below)", and Quarto table captions become "Table: …".
  A test fails if the main prompt and the manuscript differ.
- **Frame and reply format** (the opening lines, the headings around the window, the two `output_*.txt` files):
  drafted by Claude Code, checked by the author on 13 Dec 2026 (AI log, manuscript_and_records.md).
- **Paraphrases**: drafted by Claude Code from the rubric, checked by the author for meaning on 13 Dec 2026.
  They keep every example, level and named case of the rubric; only wording and layout differ. At the
  author's request, `v2` lists the typical contexts after the securitisation question.

## Markers

Each prompt contains `{{TOPIC}}`, `{{SPEECH}}`, `{{WINDOW}}` and `{{OUTPUT_FORMAT}}` exactly once.
`build_prompt()` fills them in one pass (a speech that happens to contain `{{…}}` is left as it is).
`{{TOPIC}}` becomes China, Russia, Germany or Net Zero; `{{OUTPUT_FORMAT}}` becomes the matching `output_*.txt`.
The rubric comes before the window, so every item shares the same opening text.

## Freezing

Frozen on 13 Dec 2026 (`status: frozen`), after the author's check and before the pilot or any corpus
window was sent to a model. The SHA-256 of every file is pinned in `params.yaml` and checked by
`05_SRC/tests/test_llm.py`. A change to any file needs a decision-log entry and new hashes, and the
rubric in the manuscript must not change either (the author codes from it).
