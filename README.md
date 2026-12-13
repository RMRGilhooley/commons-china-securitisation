# The securitisation of China in the House of Commons, 2010–2025

Code, configuration and data documentation for a pre-registered undergraduate dissertation
(Politics and International Studies, University of Warwick).

**Pre-registration:** [OSF registration](https://osf.io/jv7ga), DOI
[10.17605/OSF.IO/JV7GA](https://doi.org/10.17605/OSF.IO/JV7GA). The analysis plan was registered on OSF before any
stance scores were computed. The tag
[`osf-registration`](https://github.com/RMRGilhooley/commons-china-securitisation/tree/osf-registration)
is this repository as it stood at registration.

**Status (December 2026):** the corpus has been collected, cleaned and segmented, speakers' roles have
been joined, and the power simulations have been calibrated to the real counts of China speech.
Embedding, human validation and the analysis are still to come.

**AI use:** In this dissertation, I used Claude Code (Anthropic; VS Code extension, versions 2.1.332–2.1.341), with Claude Opus 5.5.
Claude Code wrote the code, tests, Slurm job files, and decision-log entries. It also drafted parameter settings for my decisions; ran tests on a local sample and read-only queries on full-corpus outputs; and drafted the LLM prompts' input description, output format, and paraphrases. It did not design the rubric.
It did not compute or inspect stance scores, or run hypothesis tests on real data. It is not one of the coders.
Since 28 November, any changes it has made to the text have been small or mechanical and needed individual personal confirmation (such as adding links, short descriptions of design decisions, and reorganising the chapters and appendices, with material moved into a supplementary appendix file).
I set the rules, reviewed its work, submitted the full runs, and took or confirmed every methodological decision.
A dated log of each working session is kept. Its folder, 00_Admin/ai_log/, is in a private repo and is available on request.

## The question

Securitisation theory disagrees about who drives threat framing. Executive-led accounts expect the
government to frame an issue as a threat and other actors to follow. Co-constructed accounts expect
Parliament (select committees, the Opposition and backbenchers) to shape the framing or originate it.
This project asks which pattern fits how the House of Commons spoke about China between May 2010 and
the China Audit of June 2025.

- **H1 (executive-led):** the government frontbench's stance Granger-precedes that of the Opposition
  frontbench, select committee members and all other MPs.
- **H2a and H2b (co-constructed):** select committee members, the Opposition frontbench or all other
  MPs Granger-precede the government frontbench.
- **H3 (positional power):** MPs who hold these roles are more likely to be leading indicators of
  change in the rest of the House.

## Design at a glance

- **Corpus:** 875,403 speeches and committee questions from the Commons chamber, Westminster Hall and
  Foreign Affairs and Defence Committee oral evidence, split into 6.6 million three-sentence windows.
- **Measurement:** windows are embedded with Qwen3-Embedding-8B. China and three control topics
  (Russia, Germany, Net Zero) are retrieved by dense semantic similarity, with thresholds set against
  human relevance codes. Stance is scored on two axes, securitisation and favourability, by projecting
  each window onto directions defined by anchor statements.
- **Validation:** the author codes a stratified sample alone, blind to the scores, speaker and date,
  and re-codes 100 windows at least two weeks later (test–retest). Three open-weight LLM coders (Olmo
  3.1 32B, Gemma 4 31B, Ministral 3 14B) code the same windows as a check on the rubric, never as the
  standard. The hypothesis tests count as confirmatory only if the securitisation axis passes validity
  criteria fixed in advance.
- **Analysis:** Granger tests on group-level stance series (Toda–Yamamoto VAR, wild bootstrap, Holm
  correction); an MP-level LeadScore panel with MP fixed effects and a wild cluster bootstrap; and
  Bai–Perron structural breaks, compared with pre-registered events.
- **Before registration:** power simulations calibrated to keyword counts of China speech, with every
  design decision recorded in a dated decision log.

## Contents

| Path | What it is |
|---|---|
| `05_SRC/src/hansard_sec/` | The Python package: ingest, cleaning, roles, windows, embedding, retrieval, axes, validation (including the LLM coders), time series, LeadScore, robustness |
| `05_SRC/scripts/` | Numbered entry points for each stage (`10_ingest.py` … `90_robustness.py`) |
| `05_SRC/tests/` | Tests (`pytest`) |
| `05_SRC/hpc/` | Slurm job files and the cluster environment |
| `config/params.yaml` | Every locked analysis parameter and source URL |
| `config/events.csv`, `config/phrases.yaml` | Pre-registered events; retrieval phrases and axis anchors |
| `config/prompts/` | The frozen LLM-coder prompts (the rubric word for word, two paraphrases) and output formats |
| `config/paths.*.yaml` | Machine profiles (`local`, `scrtp`, `blythe`) |
| `04_Data/Codebook/` | `variable_dictionary.md` (start here) and the coding tables |
| `04_Data/MANIFEST.md` | SHA-256 hash, producing script, commit and date of every registered output |
| `04_Data/Derived/*/README.md`, `04_Data/README.md` | Notes on the derived data |
| `04_Data/Validation/wayback_inventory_2010_2013.csv` | Pre-run inventory of archived 2010–13 evidence sessions |
| `06_Outputs/Tables/` | Small summary tables produced by the pipeline |

The raw and processed data are not included: they are large, and the ingest stage rebuilds them from
the public sources below. `MANIFEST.md` records the SHA-256 hash of every registered output, and
per-year checksum lists, kept with the raw data, record the downloaded sources. The exceptions are
Wikidata and the PPS news pages, of which only the extracted data are kept; Wikipedia pages are
pinned by revision ID.

## Running

```bash
cd 05_SRC
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # add ".[embed]" for the embedding stage (GPU)
DISS_PROFILE=local pytest
```

The code was developed with Python 3.11 (on the cluster) and 3.13 (locally). `DISS_PROFILE` selects `config/paths.<profile>.yaml`. Full-corpus stages run on a Slurm cluster; each
`.sbatch` file in `05_SRC/hpc/slurm/` gives the commands. Edit `config/paths.scrtp.yaml` for another cluster.

## Sources and licences

- House of Commons debates: ParlParse XML published by mySociety (TheyWorkForYou).
- Committee oral evidence: UK Parliament Committees API; before October 2013, Internet Archive
  snapshots of publications.parliament.uk.
- Members' posts, committees and party: UK Parliament Members API.
- Election results: House of Commons Library election results database (pinned release in `params.yaml`).
- Dates of birth: Wikidata (CC0 1.0). Wikipedia excerpts (CC BY-SA 4.0) are kept with article and revision ID.

Contains Parliamentary information licensed under the Open Parliament Licence v3.0, and public sector
information licensed under the Open Government Licence v3.0.

The code is released under the MIT Licence (`LICENSE`). Data files keep the licences of their sources.
