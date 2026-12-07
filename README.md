# The securitisation of China in the House of Commons, 2010–2025

Code, configuration and data documentation for a pre-registered undergraduate dissertation
(Politics and International Studies, University of Warwick). The study measures how China is framed
in House of Commons debate, Westminster Hall and Foreign Affairs and Defence Committee oral evidence
(18 May 2010 – 24 June 2025), and asks which groups of MPs lead changes in that framing.

The dissertation text is not in this repository.

## Contents

| Path | What it is |
|---|---|
| `05_SRC/src/hansard_sec/` | The Python package: ingest, cleaning, roles, windows, embedding, retrieval, axes, time series, LeadScore, robustness |
| `05_SRC/scripts/` | Numbered entry points for each stage (`10_ingest.py` … `90_robustness.py`) |
| `05_SRC/tests/` | Tests (`pytest`) |
| `05_SRC/hpc/` | Slurm job files and the cluster environment |
| `config/params.yaml` | Every locked analysis parameter and source URL |
| `config/events.csv`, `config/phrases.yaml` | Pre-registered events; retrieval phrases and axis anchors |
| `config/paths.*.yaml` | Machine profiles (`local`, `scrtp`) |
| `04_Data/Codebook/` | `variable_dictionary.md` (start here) and the coding tables |
| `04_Data/MANIFEST.md` | SHA-256 hash, producing script, commit and date of every registered output |
| `04_Data/Derived/*/README.md`, `04_Data/README.md` | Notes on the derived data |
| `04_Data/Validation/wayback_inventory_2010_2013.csv` | Pre-run inventory of archived 2010–13 evidence sessions |
| `06_Outputs/Tables/` | Small summary tables produced by the pipeline |

The raw and processed data are not included (they are large and are rebuilt from the public sources
below by the ingest stage); `MANIFEST.md` records the hash of each file used.

## Running

```bash
cd 05_SRC
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # add ".[embed]" for the embedding stage (GPU)
DISS_PROFILE=local pytest
```

`DISS_PROFILE` selects `config/paths.<profile>.yaml`. Full-corpus stages run on a Slurm cluster; each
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
