# PPS evidence (robustness check only)

No dated official list of Parliamentary Private Secretaries exists. These files are the evidence
behind `04_Data/Codebook/pps_spells.csv`, built by `05_SRC/scripts/22b_pps_codebook.py`.

| File | Made by | Content |
|---|---|---|
| `members.csv` | `22a_pps_evidence.py` | Every Commons Member 6 May 2010 – 24 Jun 2025 (Members API), with Wikidata item, English Wikipedia article and date of birth (Wikidata P569). |
| `evidence.jsonl` | `22a_pps_evidence.py` | Per article (with revision ID): infobox offices and sentences mentioning a PPS role. |
| `ministry_sections.json` | `22a_pps_evidence.py` | The PPS sections of the Truss, Sunak and Starmer ministry articles (with revision IDs). |
| `wiki_spells.jsonl` | AI agents (Claude Code), 27 Nov 2026 | One line per PPS spell extracted from `evidence.jsonl`, each quoting its evidence and article revision. |
| `ministry_rows.jsonl` | AI agent (Claude Code), 27 Nov 2026 | One line per PPS appointment in `ministry_sections.json`. |
| `wiki_spells_extra.jsonl` | Claude Code, 27 Nov 2026 | Spells from `evidence_extra.jsonl` (the 35 articles left after the agents hit a usage limit), same rules. |
| `events_raw/agents_pps_*.jsonl` | AI research agents (Claude Code), 27 Nov 2026 | Dated reports (appointed, resigned, sacked, left_post, listed, serving) with source URL and verbatim quote, one file per period. |
| `events_raw/extracted_*.jsonl` | Claude Code, 27 Nov 2026 | Full lists extracted line by line from the downloaded pages: ConservativeHome (Sep 2012, Oct 2013, Jul 2014, Sep 2016, Jun 2017, Jan 2018, Aug 2018, Feb 2020), the Downing Street list of Nov 2015 (Who Runs Britain? blog), Powerbase (Sep 2016). The quote is the list line as printed. |
| `events.jsonl` | `22b_pps_codebook.py` | All `events_raw` rows plus `quote_check`: each source page is downloaded again (cache `raw/pps_news/`) and the row kept only if its quote is in the page text (`verified`). |
| `event_matches.csv` | `22b_pps_codebook.py` | Verified events matched to Members (ministers dropped). |
| `dob_supplement.csv` | Claude Code from an AI agent's search, 27 Nov 2026 | Dates of birth for 11 Members with none on Wikidata, with source and quote; two unsourced dates found only in hidden wikitext rejected. |
| `snapshot_matches.csv` | `22b_pps_codebook.py` | Names in the 14 GOV.UK PPS lists matched to Members, ministers dropped. |

## Instructions given to the extraction agents (summary)
Use only the evidence in the file (no browsing or outside knowledge of who was a PPS); include only
PPS roles to UK government ministers (not shadow, opposition-party, devolved or Lords roles); keep
spells overlapping 6 May 2010 – 24 June 2025; one line per spell, preferring infobox dates; date
named events with a fixed political calendar (elections, changes of Prime Minister, main reshuffles)
and mark them "inferred"; never invent an end date; keep undated spells as low confidence; copy the
evidence verbatim. Checks afterwards: every batch covered its last input record; every evidence
string is a verbatim excerpt (infobox entries reformatted as "office: …; term_start: …"); all 30
infobox-based start dates match the infobox.

## Instructions given to the research agents (dated reports; summary)
Government PPSs only (not opposition PPSs, civil-service private secretaries, trade envoys); every row
from a page actually opened, with the supporting text copied verbatim; never infer a date the source
does not give (publication date only for "today/yesterday/this week", recorded in `date_basis`); full
lists one row per name with the list date. The agents' fetch tool sometimes paraphrased pages, which
is why only quote-verified rows are coded. Guido Fawkes (order-order.com) archives are paywalled and
were not used; the Internet Archive was offline.

Wikipedia text is CC BY-SA 4.0; excerpts are kept with article title and revision ID.
