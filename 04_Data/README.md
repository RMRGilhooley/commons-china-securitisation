# 04_Data

Heavy data lives on SCRTP, NOT here.

| Location | Contents |
|---|---|
| SCRTP `raw/` | Hansard XML/API pulls, membership and role metadata |
| SCRTP `interim/`, `processed/` | cleaned speeches, windows, embeddings, retrieval masks, projections |
| SCRTP `derived/` | small results (faction-month series, MP-month panel, scores) — pulled back to `Derived/` |
| here `Codebook/` | variable definitions |
| here `Validation/` | human gold-standard sheets, LLM annotations, precision audit (small) |
| here `Derived/` | small outputs pulled from SCRTP (tracked in git) |
| here `Sample/` | tiny slice (e.g. one session) for local smoke tests |
| here `Raw/ Interim/ Processed/` | local scratch only; gitignored |

Every large file is registered in `MANIFEST.md`.
