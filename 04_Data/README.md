# 04_Data

The full corpus is large and lives on the university's computing cluster (SCRTP), not in the
repository. Every large output is registered in `MANIFEST.md` with its SHA-256 hash, producing
script, code commit and date.

| Location | Contents |
|---|---|
| SCRTP `raw/` | Downloaded sources: ParlParse XML and `people.json`, Committees API and Internet Archive evidence transcripts, Members API biographies |
| SCRTP `interim/`, `processed/` | Cleaned entries, three-sentence windows, and the roles joined to each entry |
| SCRTP `models/`, `embeddings/` | The pinned embedding model and the window embeddings |
| SCRTP `derived/` | Analysis inputs: feasibility counts, and later the group series and the MP-quarter panel |
| `Codebook/` | `variable_dictionary.md` (start here) and the hand-built coding tables |
| `Derived/` | Small inputs built locally: dates of birth, seat results, reconstructed PPS spells |
| `Validation/` | Inventory of archived 2010–13 evidence sessions; the human validation coding sheets will be added here |
| `Sample/` | A small slice of the corpus for local tests |
| `Raw/`, `Interim/`, `Processed/` | Local scratch only; not tracked |

In the public repository, `Derived/` holds only its READMEs and `Sample/` is not included.
