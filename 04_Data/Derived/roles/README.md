# Controls for H3 (stage 22, built on the Mac)

| File | Made by | Content |
|---|---|---|
| `seat_results.csv` | `05_SRC/scripts/22c_elections.py` | One row per winning candidacy at every general election and by-election, 2010 – 24 Jun 2025: Members API id, polling date, constituency and GSS code, votes cast, `margin_pp`, `third_gap_pp`, `three_way`, `is_speaker`. Source: House of Commons Library election results database (SQLite release pinned in `config/params.yaml`, `roles.elections`; Open Parliament Licence). Notional results excluded. |
| `dob.csv` | `05_SRC/scripts/22d_dob.py` | One date of birth per Member as a point date, with precision (day, month, year, year_pair, age_at_date), source and conflict flag. Wikidata first, then `04_Data/Derived/pps/dob_supplement.csv`. |

`hansard_sec.roles.pipeline.RoleIndex` joins both to each entry by Member and sitting date.
