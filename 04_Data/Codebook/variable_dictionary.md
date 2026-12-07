# Variable dictionary

Columns of the analysis files, as written by the pipeline (`05_SRC/`). Locked values referred to here
(dates, thresholds, committee lists) live in `config/params.yaml`. Dates are ISO strings (`YYYY-MM-DD`).
Files under `interim/` and `derived/` are stored on SCRTP; their SHA-256 hashes are in `04_Data/MANIFEST.md`.

**Most relevant for the registered analyses:** the entry file (§1), the role columns that define the four
groups and the H3 covariates (§3), and the coding rules in §3 notes.

---

## 1. Entries: `interim/clean/entries_<year>.parquet` (stage 20_clean)

One row per kept contribution (speech or committee questioning turn) after cleaning. This is the unit
that is windowed, embedded and aggregated.

| Column | Type | Meaning |
|---|---|---|
| `record_id` | string | Unique entry id. Chamber/Westminster Hall: ParlParse speech id (e.g. `uk.org.publicwhip/debate/2018-01-10b.339.1`); Committees API evidence: `oe<id>.<seq>`; archived evidence: `wb.<committee>.<date>.<…>.<seq>`. |
| `arena` | string | `chamber`, `westminster_hall` or `committee_evidence`. |
| `date` | string | Sitting date. Corpus: 18 May 2010 – 24 Jun 2025. |
| `seq` | int | Order of the contribution within its sitting file or evidence session. |
| `source` | string | `parlparse` (ParlParse XML), `committees_api` (Committees API, from Oct/Dec 2013) or `wayback` (Internet Archive snapshot of publications.parliament.uk, 2010–13). |
| `source_file` | string | Raw file the entry was parsed from (ParlParse filename, API document, or archived page path). |
| `source_version` | string | ParlParse file version letter (`a`, `b`, …); the latest version of each sitting day is used. Empty for evidence. |
| `source_url` | string | URL of the contribution in the published record, where available. |
| `major_heading`, `minor_heading` | string | Debate headings (Chamber/Westminster Hall); inquiry title for evidence. |
| `speaker_name` | string | Speaker's name as printed (debates) or the matched Member's display name (evidence). |
| `speaker_label` | string | Evidence only: the turn label as printed (e.g. `Chair`, `Mr Baron`). |
| `speaker_role` | string | Evidence only: `chair`, `member`, `member_also_present` (a Member of another committee present) or `mp_not_listed` (an MP speaking who is not on the printed member list). Witness, ambiguous and unknown turns are dropped in cleaning. |
| `person_id` | string | ParlParse person id (`uk.org.publicwhip/person/<n>`), always the current id (retired ids are followed to their replacement). |
| `datadotparl_id` | string | UK Parliament Members API id. Key for every role, age and seat join. From people.json, or for nine Members from `04_Data/Codebook/datadotparl_supplement.csv`. |
| `id_source` | string | How `person_id` was obtained. Debates: `person_id` or `member_id` (which XML attribute identified the speaker). Evidence: the name-match result against Members sitting on that date (e.g. `exact`, `given_and_family`). |
| `speakeroffice` | string | Debates: the office printed with the speaker (e.g. `The Prime Minister`), as published. Not used for group coding (groups come from the Members API, §3). |
| `oral_evidence_id` | int | Committees API oral evidence id. Empty for archived sessions and debates. |
| `committee_ids`, `committee_names` | string | Evidence only: committee(s) holding the session (Committees API ids; FAC 78, Defence 24, sub-committees 343, 353, 686). |
| `other_committee_present` | bool | Evidence only: a committee outside scope also took part (joint session). |
| `hc_number` | string | Evidence only: House of Commons paper number of the transcript. |
| `q_number` | int | Evidence only: question number of the turn. |
| `source_format` | string | Evidence only: `html` or `pdf`. |
| `transcript_status` | string | Evidence only: `corrected` or `uncorrected`. Uncorrected transcripts are used only where no corrected version was found (2010–13 archive). |
| `transcript_flag` | string | Evidence only: semicolon-separated quality flags (e.g. `incomplete_questions`, `incomplete_pages`, `status_from_report`); empty if none. |
| `match_status` | string | Evidence only: how the turn label was resolved to a Member (e.g. `matched`, `chair`). |
| `text` | string | Cleaned text used in the analysis: stage directions removed; references to Members replaced by a neutral placeholder ("the Member"); constituency names, greetings to the chair, vocatives and "I beg to move," removed; petition wording cut. |
| `text_raw` | string | Text before the cleaning rules. |
| `n_words_raw`, `n_words` | int | Word counts before and after cleaning. Entries with `n_words` < 40 are dropped. |

Dropped before this file: all presiding Members (Speaker, Deputy Speakers, Westminster Hall and
Committee-of-the-whole-House chairs; dated roster in `presiding_officers.csv`), witness/ambiguous/unknown
evidence turns, the online written forum, duplicate evidence sessions, and entries under 40 words.

The ingest files (`interim/ingest/speeches_<year>.parquet`) have the same columns before cleaning, plus
`speech_type`, `nospeaker`, `colnum`, `time_raw`, `online_forum` and `n_paragraphs` (ParlParse/parser
metadata).

## 2. Windows: `interim/windows/windows_<year>.parquet` (stage 25_window)

One row per 3-sentence sliding window (stride 1) of an entry; the unit that is embedded.

| Column | Type | Meaning |
|---|---|---|
| `window_id` | string | `<record_id>#<win_idx>`. |
| `record_id`, `date`, `arena`, `source`, `person_id`, `speaker_role` | | Copied from the entry (§1). |
| `win_idx` | int | Position of the window within its entry (0 = first). |
| `n_windows` | int | K, the number of windows of the entry: max(1, sentences − 2). An entry of fewer than 3 sentences is one window. |
| `weight` | float | 1/K, so every entry weighs 1 in total. |
| `n_sentences_entry` | int | Number of sentences in the entry. |
| `text` | string | Window text (3 consecutive sentences of the cleaned entry). |
| `n_words` | int | Words in the window. |

## 3. Roles per entry: `interim/roles/roles_<year>.parquet` (stage 22_roles)

One row per entry (joins to §1 on `record_id`). Every role is taken **on the sitting date** from the
Member's dated spells (§4); never from identity alone.

| Column | Type | Meaning |
|---|---|---|
| `record_id`, `date`, `arena`, `person_id`, `datadotparl_id` | | Copied from the entry. |
| `roles_found` | bool | The Member has a Members API record (should be true for every entry). |
| `group` | string | **Main group coding**, mutually exclusive, with precedence: `government_frontbench` > `opposition_frontbench` > `select_committee` > `other`. |
| `group_ministers_only` | string | Sensitivity coding: government whips recoded out of `government_frontbench` (they fall to the next group that applies). |
| `group_with_pps` | string | Robustness coding: PPSs (from `pps_spells.csv`) added to `government_frontbench`. |
| `gov_post` | bool | Holds a government post (minister or government whip) on the date. |
| `gov_whip_only` | bool | All government posts held on the date are whip posts (names matching `roles.whip_patterns`). |
| `opp_frontbench` | bool | Holds an opposition post **and** the Member's party on that date is the Official Opposition party (Labour to 4 Jul 2024, Conservative from 5 Jul 2024). Minor-party spokespeople are therefore not opposition frontbench. |
| `select_committee` | bool | Member of the Foreign Affairs Committee, the Defence Committee, or one of their sub-committees on the date. |
| `isc` | bool | Member of the Intelligence and Security Committee on the date. Indicator only, not a group. |
| `pps` | bool | In a reconstructed PPS spell on the date (robustness only). |
| `party` | string | Party on the date (Members API party affiliation). |
| `tenure_years` | float | Total Commons service up to the date, summed across breaks, in years. |
| `age_years` | float | Age on the date in years, from `dob.csv` (§6). Empty if no date of birth. |
| `margin_pp` | float | Majority at the Member's most recent election won on or before the date, in percentage points (§7). |
| `three_way` | bool | That election was a three-way marginal (winner's share minus third-placed share ≤ 20 points). |
| `last_election` | string | Polling date of that election. |
| `is_speaker` | bool | That election was won as Speaker (main parties do not stand against the Speaker). |

## 4. Role spells: `derived/roles/spells.parquet` (stage 22_roles)

One row per dated spell from each Member's Members API Biography.

| Column | Meaning |
|---|---|
| `datadotparl_id` | Members API id. |
| `kind` | `government_post`, `opposition_post`, `committee`, `party` or `commons` (Commons membership). |
| `name` | Post, committee or party name as in the Members API. |
| `start`, `end` | Spell dates; empty `end` = ongoing when downloaded. |
| `whip` | Government post is a whip post. |
| `source_sha256` | First 16 characters of the SHA-256 of the raw Biography file. |

## 5. China keyword counts: `derived/feasibility/china_mp_month.parquet` (stage 27, pre-registration feasibility only)

| Column | Meaning |
|---|---|
| `person_id` | ParlParse person id. |
| `sitting_month` | Index of the month among months with Chamber sittings (0 = first). |
| `n_entries` | Entries by the MP that month. |
| `n_china` | Entries matching the China keyword list (`feasibility.china_keywords`; case-sensitive whole words). A count proxy only, not the retrieval rule. |

## 6. Dates of birth: `04_Data/Derived/roles/dob.csv` (stage 22d)

| Column | Meaning |
|---|---|
| `datadotparl_id` | Members API id. |
| `dob_point` | Date of birth as a point date. Month-only dates are set to the 15th, year-only to 1 July; two year-only values one year apart are set to 1 January of the later year. |
| `precision` | `day`, `month`, `year`, `year_pair`, or `age_at_date` (supplement entries derived from a stated age). |
| `n_values` | Number of birth-date statements on Wikidata. |
| `conflict` | Wikidata statements disagreed (the earliest of the most precise is used). |
| `source` | `wikidata:<Q-id>`, or `supplement:…` for the 11 dates taken from `04_Data/Derived/pps/dob_supplement.csv`. |

## 7. Seat results: `04_Data/Derived/roles/seat_results.csv` (stage 22c)

One row per winning candidacy at each general election and by-election, 2010 – 24 Jun 2025 (Commons Library
election results database, pinned release). Notional results excluded.

| Column | Meaning |
|---|---|
| `datadotparl_id` | Winner's Members API id. |
| `polling_on`, `is_general` | Polling date; general election (true) or by-election. |
| `constituency`, `gss` | Constituency name and GSS code. |
| `n_candidates`, `votes_cast`, `valid_vote_count` | As in the database. |
| `margin_pp` | (winner's votes − second's votes) / all votes cast for candidates × 100. |
| `third_gap_pp` | Winner's share − third-placed share, in points; empty if fewer than three candidates. |
| `three_way` | `third_gap_pp` ≤ 20 (`leadscore.covariates.three_way_marginal_pp`). |
| `is_speaker` | Seat won by the Speaker. |

## 8. Codebook tables in `04_Data/Codebook/`

**`pps_spells.csv`** (robustness coding only): one row per reconstructed PPS spell.

| Column | Meaning |
|---|---|
| `datadotparl_id` | Members API id. |
| `start`, `end` | Spell dates. |
| `start_precision`, `end_precision` | How the date was established: `day`, `month`, `year` (source precision); `event` (date of a dated report); `snapshot` (date of an official list); `inferred` (fixed political calendar: election, change of Prime Minister, main reshuffle); `rule` (end set by the capping rule); `unknown`. |
| `end_rule` | The end date comes from the capping rule (next official list, change of Prime Minister, general election, or 12 months), not from a source. |
| `source` | `govuk_snapshot` (official list), `wikipedia_biography`, `wikipedia_ministry`, or `news_event` (quote-verified dated report). |
| `confidence` | `high`, `medium` or `low`. |
| `minister` | Minister served, where known. |
| `evidence_ref` | Source reference (e.g. GOV.UK list date, Wikipedia article and revision id). |

**`pps_sources.csv`**: the 14 official GOV.UK PPS lists (`snapshot_date`, `format`, `source_url`, `note`).

**`presiding_officers.csv`**: dated roster of Speaker and Deputy Speaker spells used to drop presiding
Members (`person_id`, `name`, `office`, `start`, `end`, `source`, `note`); dates from the Members API.

**`datadotparl_supplement.csv`**: Members API ids for nine corpus speakers whose people.json record lacks
one (`person_id`, `datadotparl_id`, `name`, `constituency`, `commons_end`, `check`); each checked against
the Members API.
