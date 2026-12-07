"""Known-answer tests for stage 10_ingest on tiny synthetic inputs (no network).

The fixtures mimic the real formats observed on 2026-11-26: ParlParse XML before ~2015 uses
membership ids (speakerid=".../member/N") with an internal DTD; later files use person_id.
Committee transcripts use "Qn Label: text" turns with a "Members present:" header.
"""
from __future__ import annotations

import pytest

from hansard_sec.config import load_params
from hansard_sec.ingest import evidence, parlparse, pipeline
from hansard_sec.ingest.names import (
    label_matches,
    looks_like_person,
    name_tokens,
    split_name_list,
)
from hansard_sec.ingest.people import PeopleIndex

# ---------------------------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------------------------
PEOPLE = {
    "persons": [
        {"id": "uk.org.publicwhip/person/1", "identifiers": [{"scheme": "datadotparl_id", "identifier": "101"}],
         "other_names": [{"given_name": "Frank", "family_name": "Roy", "note": "Main"}]},
        {"id": "uk.org.publicwhip/person/2", "identifiers": [{"scheme": "datadotparl_id", "identifier": "102"}],
         "other_names": [{"given_name": "James", "family_name": "Gray", "note": "Main"}]},
        {"id": "uk.org.publicwhip/person/3",
         "other_names": [{"given_name": "Henry", "family_name": "Smith", "note": "Main"}]},
        {"id": "uk.org.publicwhip/person/4",
         "other_names": [{"given_name": "Royston", "family_name": "Smith", "note": "Main"}]},
        {"id": "uk.org.publicwhip/person/5",   # left the Commons before 2015
         "other_names": [{"given_name": "Lindsay", "family_name": "Roy", "note": "Main"}]},
        {"id": "uk.org.publicwhip/person/6",
         "other_names": [{"given_name": "Gisela", "family_name": "Stuart", "end_date": "2020-09-06", "note": "Main"},
                         {"given_name": "Gisela", "honorific_prefix": "Baroness", "start_date": "2020-09-07", "note": "Main"}]},
        {"id": "uk.org.publicwhip/person/7",
         "other_names": [{"given_name": "John", "family_name": "Baron", "note": "Main"}]},
        {"id": "uk.org.publicwhip/person/8",
         "other_names": [{"given_name": "Iain", "family_name": "Duncan Smith", "note": "Main"}]},
    ],
    "memberships": [
        {"id": "uk.org.publicwhip/member/40001", "person_id": "uk.org.publicwhip/person/1",
         "post_id": "uk.org.publicwhip/cons/1", "start_date": "2010-05-06", "end_date": "2015-03-30"},
        {"id": "uk.org.publicwhip/member/40002", "person_id": "uk.org.publicwhip/person/2",
         "post_id": "uk.org.publicwhip/cons/2", "start_date": "2010-05-06"},
        {"id": "m3", "person_id": "uk.org.publicwhip/person/3", "post_id": "uk.org.publicwhip/cons/3",
         "start_date": "2010-05-06"},
        {"id": "m4", "person_id": "uk.org.publicwhip/person/4", "post_id": "uk.org.publicwhip/cons/4",
         "start_date": "2015-05-07"},
        {"id": "m5", "person_id": "uk.org.publicwhip/person/5", "post_id": "uk.org.publicwhip/cons/5",
         "start_date": "2010-05-06", "end_date": "2015-03-30"},
        {"id": "m6", "person_id": "uk.org.publicwhip/person/6", "post_id": "uk.org.publicwhip/cons/6",
         "start_date": "2010-05-06", "end_date": "2017-05-03"},
        {"id": "m7", "person_id": "uk.org.publicwhip/person/7", "post_id": "uk.org.publicwhip/cons/7",
         "start_date": "2010-05-06"},
        {"id": "m8", "person_id": "uk.org.publicwhip/person/8", "post_id": "uk.org.publicwhip/cons/8",
         "start_date": "2010-05-06"},
        {"id": "lords1", "person_id": "uk.org.publicwhip/person/6", "organization_id": "house-of-lords",
         "start_date": "2020-09-07"},
    ],
}

OLD_XML = b"""<?xml version="1.0" encoding="ISO-8859-1"?>
<!DOCTYPE publicwhip [
<!ENTITY ndash "&#8211;">
<!ENTITY pound "&#163;">
]>
<publicwhip scrapeversion="b" latest="yes">
<major-heading id="uk.org.publicwhip/debate/2011-01-10b.1.0" nospeaker="true" colnum="1">Foreign Affairs</major-heading>
<minor-heading id="uk.org.publicwhip/debate/2011-01-10b.1.1" nospeaker="true" colnum="1">China &ndash; Trade</minor-heading>
<speech id="uk.org.publicwhip/debate/2011-01-10b.1.2" speakerid="uk.org.publicwhip/member/40001" speakername="Frank Roy" colnum="1" time="014:49:00" url="http://example/1">
  <p pid="b.1.2/1">Trade with <i>China</i> is worth &pound;5 billion.</p>
  <p pid="b.1.2/2">Second paragraph.</p>
</speech>
<division id="d1" divnumber="1"><mplist vote="aye"><mpname person_id="uk.org.publicwhip/person/2">James Gray</mpname></mplist></division>
<speech id="uk.org.publicwhip/debate/2011-01-10b.1.3" nospeaker="true" colnum="2"><p class="italic">Question put and agreed to.</p></speech>
<speech id="uk.org.publicwhip/debate/2011-01-10b.1.4" speakerid="unknown" speakername="Hon. Members" colnum="2"><p>Hear, hear.</p></speech>
</publicwhip>
"""

NEW_XML = b"""<publicwhip scraperversion="e" latest="yes">
  <oral-heading id="x.0" nospeaker="true">Oral Answers to Questions</oral-heading>
  <major-heading id="x.1" nospeaker="true">Defence</major-heading>
  <speech id="uk.org.publicwhip/westminhall/2021-03-02a.1.2" speakername="James Gray" type="Start Question" person_id="uk.org.publicwhip/person/2" speakeroffice="The Minister" colnum="1" time="" url="">
    <p pid="a1.2/1">What assessment has been made of <phrase class="honfriend">my hon. Friend</phrase>&#8217;s point?</p>
  </speech>
</publicwhip>
"""

HTML_TRANSCRIPT = """<html><body>
<p>Foreign Affairs Committee</p>
<p>Oral evidence: China and the rules-based order, HC 123</p>
<p>Tuesday 15 October 2019</p>
<p>Ordered by the House of Commons to be published on 15 October 2019.</p>
<p>Watch the meeting</p>
<p>Members present: Mr Frank Roy (Chair); Mr James Gray; Henry Smith; Royston Smith, John Baron and Iain Duncan Smith.</p>
<p>Environmental Audit Committee member also present: Gisela Stuart.</p>
<p>Questions 1-9</p>
<p>Witnesses</p>
<p>I: Bernard Gray, Chief of Defence Materiel; Dr Jane Smithson, Chatham House.</p>
<p>Examination of witnesses</p>
<p>Witnesses: Bernard Gray and Dr Jane Smithson.</p>
<p>Q1\u00a0\u00a0\u00a0\u00a0 Chair: Welcome. What is the threat from China?</p>
<p>Bernard Gray: It is significant.</p>
<p>Recommendation 1: build resilience.</p>
<p>Q2 Mr Baron: Thank you. Are we too dependent?</p>
<p>Finally: what about trade?</p>
<p>Dr Smithson: Yes.</p>
<p>Q3 Mr Gray: A question for the panel.</p>
<p>Q4 Mr Smith: Which Smith am I?</p>
<p>Q5 Royston Smith: I am Royston.</p>
<p>Q6 Mr Duncan Smith: And me?</p>
<p>Q7 Gisela Stuart: Visiting member.</p>
<p>Oral evidence: China and the rules-based order, HC 123     4</p>
<p>Q8 Mystery Person: Who am I?</p>
<p>Q9 Chair: Thank you all.</p>
</body></html>"""

REC = {"id": 999, "meetingDate": "2019-10-15T00:00:00", "activityStartDate": "2019-10-15T10:00:00",
       "committees": [{"id": 78, "name": "Foreign Affairs Committee"}],
       "committeeBusinesses": [{"title": "China and the rules-based order"}],
       "hcNumbers": [{"number": "HC 123"}],
       "witnesses": [{"name": "Bernard Gray"}, {"name": None}]}


@pytest.fixture
def people():
    return PeopleIndex(PEOPLE)


# ---------------------------------------------------------------------------------------------
# names
# ---------------------------------------------------------------------------------------------
def test_name_tokens_strip_front_titles_and_back_postnominals_only():
    assert name_tokens("The Right Hon. Mr Philip Hammond MP") == ["philip", "hammond"]
    assert name_tokens("Air Marshal Garwood") == ["garwood"]
    assert name_tokens("Andrew Cayley CMG QC") == ["andrew", "cayley"]
    assert name_tokens("Mrs Madeleine Moon (Chair)") == ["madeleine", "moon"]
    # surnames that are also titles must survive
    assert name_tokens("Mr Baron") == ["baron"]
    assert name_tokens("Frank Field") == ["frank", "field"]
    assert name_tokens("Anicée Van Engeland") == ["anicee", "van", "engeland"]


def test_label_matching_rules():
    assert label_matches(["roy"], ("frank", "roy"))
    assert label_matches(["duncan", "smith"], ("iain", "duncan", "smith"))
    assert not label_matches(["bernard", "gray"], ("james", "gray"))
    assert not label_matches(["smith"], ("iain", "duncan", "smithson"))


def test_looks_like_person():
    assert looks_like_person("Sir John Stanley")
    assert looks_like_person("Anicée Van Engeland")
    assert not looks_like_person("Recommendation 1")
    assert not looks_like_person("Quickly, I suppose")
    assert not looks_like_person("Our three distinguished guests are")


def test_split_name_list_handles_mixed_separators():
    assert split_name_list("A B (Chair); C D; E F, G H and I J.") == ["A B (Chair)", "C D", "E F", "G H", "I J"]


# ---------------------------------------------------------------------------------------------
# people / ID mapping
# ---------------------------------------------------------------------------------------------
def test_resolve_speaker_member_and_person_ids(people):
    assert people.resolve_speaker(None, "uk.org.publicwhip/member/40001") == ("uk.org.publicwhip/person/1", "member_id")
    assert people.resolve_speaker("uk.org.publicwhip/person/2", None) == ("uk.org.publicwhip/person/2", "person_id")
    assert people.resolve_speaker(None, "uk.org.publicwhip/member/99999") == (None, "member_id_unmapped")
    assert people.resolve_speaker(None, "unknown") == (None, "unknown")
    assert people.resolve_speaker(None, None) == (None, "none")


def test_redirected_person_ids_resolve_to_the_current_id():
    # Regression: six corpus speakers carried retired people.json ids ({"redirect": ...}) and so had
    # no Members API id (59 entries without roles, e.g. a Shadow Treasury Minister coded as other).
    data = {**PEOPLE, "persons": PEOPLE["persons"] + [
        {"id": "uk.org.publicwhip/person/90", "redirect": "uk.org.publicwhip/person/1"},
        {"id": "uk.org.publicwhip/person/91", "redirect": "uk.org.publicwhip/person/90"}]}
    p = PeopleIndex(data)
    assert p.resolve_speaker("uk.org.publicwhip/person/90", None) == ("uk.org.publicwhip/person/1", "person_id")
    assert p.resolve_speaker(None, "uk.org.publicwhip/person/91") == ("uk.org.publicwhip/person/1", "person_id")
    assert p.datadotparl[p.canonical("uk.org.publicwhip/person/91")] == "101"
    loop = {"persons": [{"id": "a", "redirect": "b"}, {"id": "b", "redirect": "a"}], "memberships": []}
    with pytest.raises(ValueError):
        PeopleIndex(loop).canonical("a")


def test_datadotparl_supplement_fills_gaps_only(tmp_path):
    # Regression: nine MPs who left in 2010-15 have no datadotparl_id in people.json (1,098 entries).
    import json as _json
    pj = tmp_path / "people.json"
    pj.write_text(_json.dumps(PEOPLE))
    sup = tmp_path / "sup.csv"
    sup.write_text("person_id,datadotparl_id,name\nuk.org.publicwhip/person/3,103,Henry Smith\n")
    p = PeopleIndex.from_file(pj, sup)
    assert p.datadotparl["uk.org.publicwhip/person/3"] == "103"
    assert p.datadotparl["uk.org.publicwhip/person/1"] == "101"          # people.json untouched
    with pytest.raises(ValueError):                                     # never overrides people.json
        PeopleIndex(PEOPLE, {"uk.org.publicwhip/person/1": "999"})
    assert PeopleIndex(PEOPLE, {"uk.org.publicwhip/person/1": "101"}).datadotparl["uk.org.publicwhip/person/1"] == "101"


def test_repo_supplement_matches_people_json_format():
    import csv as _csv
    from hansard_sec.config import ROOT, load_params
    f = ROOT / load_params()["ingest"]["parlparse"]["datadotparl_supplement"]
    rows = list(_csv.DictReader(open(f, encoding="utf-8")))
    assert len(rows) == len({r["person_id"] for r in rows}) == len({r["datadotparl_id"] for r in rows})
    assert all(r["person_id"].startswith("uk.org.publicwhip/person/") and r["datadotparl_id"].isdigit() for r in rows)


def test_match_mp_uses_sitting_date_and_refuses_to_guess(people):
    # Frank and Lindsay Roy both sit in 2012; the full name picks Frank. Neither sits in 2019.
    assert people.match_mp("Mr Frank Roy", "2012-01-01") == ("uk.org.publicwhip/person/1", "exact")
    assert people.match_mp("Mr Roy", "2012-01-01") == (None, "ambiguous_family")
    assert people.match_mp("Mr Frank Roy", "2019-10-15")[0] is None
    # two sitting Smiths in 2019 -> a bare surname is ambiguous; full name resolves
    assert people.match_mp("Mr Smith", "2019-10-15") == (None, "ambiguous_family")
    assert people.match_mp("Royston Smith", "2019-10-15") == ("uk.org.publicwhip/person/4", "exact")
    # in 2012 Royston Smith is not yet an MP, and "Duncan Smith" is a different family name,
    # so "Mr Smith" is Henry Smith
    assert people.match_mp("Mr Smith", "2012-01-01") == ("uk.org.publicwhip/person/3", "family_only")
    # name variants are dated, but the Commons spell decides who is sitting (Stuart left in 2017)
    assert people.match_mp("Gisela Stuart", "2016-01-01") == ("uk.org.publicwhip/person/6", "exact")
    assert people.match_mp("Gisela Stuart", "2021-01-01") == (None, "not_found")
    assert people.match_mp("Iain Duncan Smith", "2019-10-15") == ("uk.org.publicwhip/person/8", "exact")
    assert people.match_mp("John Baron", "2019-10-15") == ("uk.org.publicwhip/person/7", "exact")


# ---------------------------------------------------------------------------------------------
# ParlParse
# ---------------------------------------------------------------------------------------------
def test_listing_and_latest_version_selection():
    html = ('<a href="debates2010-05-18a.xml"> <a href="debates2010-05-18b.xml"> '
            '<a href="debates2010-05-17a.xml"> <a href="debates2025-06-25a.xml"> '
            '<a href="westminster2010-05-18a.xml"> <a href="changedates.txt">')
    listing = parlparse.parse_listing(html, "debates")
    assert listing == {"2010-05-17": ["a"], "2010-05-18": ["a", "b"], "2025-06-25": ["a"]}
    chosen = parlparse.select_latest(listing, "chamber", "debates", "2010-05-18", "2025-06-24")
    assert [(f.date, f.version, f.filename, f.n_versions) for f in chosen] == [
        ("2010-05-18", "b", "debates2010-05-18b.xml", 2)]


def test_parse_old_format_day(tmp_path, people):
    p = tmp_path / "debates2011-01-10b.xml"
    p.write_bytes(OLD_XML)
    day = parlparse.DayFile("chamber", "2011-01-10", "b", p.name, 2)
    recs, diag = parlparse.parse_day(p, day, people)
    assert len(recs) == 3                                  # division skipped, all speeches kept
    r = recs[0]
    assert r["person_id"] == "uk.org.publicwhip/person/1" and r["id_source"] == "member_id"
    assert r["datadotparl_id"] == "101"
    assert r["text"] == "Trade with China is worth £5 billion.\nSecond paragraph."
    assert r["minor_heading"] == "China – Trade" and r["major_heading"] == "Foreign Affairs"
    assert r["n_paragraphs"] == 2 and r["time_raw"] == "014:49:00"
    assert recs[1]["nospeaker"] is True and recs[1]["person_id"] is None
    assert recs[2]["id_source"] == "unknown"
    assert diag["skipped_tags"] == {"division": 1} and diag["latest_attr"] == "yes"
    assert [x["seq"] for x in recs] == [0, 1, 2]


def test_parse_new_format_day(tmp_path, people):
    p = tmp_path / "westminster2021-03-02a.xml"
    p.write_bytes(NEW_XML)
    recs, diag = parlparse.parse_day(p, parlparse.DayFile("westminster_hall", "2021-03-02", "a", p.name, 1), people)
    assert len(recs) == 1
    r = recs[0]
    assert r["arena"] == "westminster_hall" and r["person_id"] == "uk.org.publicwhip/person/2"
    assert r["text"] == "What assessment has been made of my hon. Friend’s point?"
    assert r["speech_type"] == "Start Question" and r["speakeroffice"] == "The Minister"
    assert r["source_url"] is None and r["time_raw"] is None
    assert diag["scrape_version_attr"] == "e"


def test_rejects_non_xml_download():
    assert parlparse.looks_like_publicwhip(OLD_XML)
    assert not parlparse.looks_like_publicwhip(b"<!DOCTYPE html><html><title>Not found</title>")


# ---------------------------------------------------------------------------------------------
# committee evidence
# ---------------------------------------------------------------------------------------------
def _session(people, rec=REC):
    paras = evidence.html_paragraphs(HTML_TRANSCRIPT.encode("utf-8"))
    return evidence.parse_session(paras, rec, "html", people, {78, 24, 343, 353, 686},
                                  "https://committees-api.parliament.uk/api")


def test_evidence_header(people):
    paras = evidence.html_paragraphs(HTML_TRANSCRIPT.encode("utf-8"))
    h = evidence.parse_header(paras, REC)
    assert h.date == "2019-10-15"
    assert [m.display for m in h.members] == ["Mr Frank Roy", "Mr James Gray", "Henry Smith",
                                             "Royston Smith", "John Baron", "Iain Duncan Smith", "Gisela Stuart"]
    assert h.members[0].is_chair and h.members[-1].also_present
    assert "gray" in h.witness_words and "smithson" in h.witness_words


def test_evidence_turns_roles_and_text(people):
    recs, diag = _session(people)
    got = [(r["q_number"], r["speaker_label"], r["speaker_role"], r["match_status"]) for r in recs]
    assert got == [
        (1, "Chair", "chair", "chair"),
        (None, "Bernard Gray", "witness", "witness_list"),
        (2, "Mr Baron", "member", "matched"),
        (None, "Dr Smithson", "witness", "witness_list"),
        (3, "Mr Gray", "ambiguous", "member_witness_surname_clash"),   # James Gray MP vs Bernard Gray
        (4, "Mr Smith", "member", "ambiguous_member"),                  # three member Smiths
        (5, "Royston Smith", "member", "matched"),
        (6, "Mr Duncan Smith", "member", "matched"),
        (7, "Gisela Stuart", "member_also_present", "matched"),
        (8, "Mystery Person", "unknown", "unrecognised_label"),
        (9, "Chair", "chair", "chair"),
    ]
    by_label = {r["speaker_label"]: r for r in recs}
    # "Recommendation 1:" and "Finally:" are continuation text, not speakers; footer dropped
    assert by_label["Bernard Gray"]["text"] == "It is significant.\nRecommendation 1: build resilience."
    assert by_label["Mr Baron"]["text"] == "Thank you. Are we too dependent?\nFinally: what about trade?"
    assert "Oral evidence" not in by_label["Gisela Stuart"]["text"]
    assert by_label["Mr Baron"]["person_id"] == "uk.org.publicwhip/person/7"
    assert recs[0]["speaker_name"] == "Mr Frank Roy"
    assert by_label["Mr Gray"]["person_id"] is None
    assert all(r["arena"] == "committee_evidence" and r["date"] == "2019-10-15" for r in recs)
    assert recs[0]["record_id"] == "oe999.0" and recs[0]["other_committee_present"] is True
    assert diag["date_source"] == "header" and not diag["date_mismatch"]
    assert diag["roles"]["chair"] == 2


def test_pdf_lines_rebuild_paragraphs_and_skip_footers():
    lines = ["Foreign Affairs Committee", "Oral evidence: The UK and Iran, HC 415",
             "Friday 3 July 2020", "Members present: Tom Tugendhat (Chair); Chris Bryant; Stewart",
             "Malcolm McDonald.", "Questions 1-30",
             "Q1 Chair: What is the IRGC-", "linked network doing?",
             "Kasra Aarabi: Funding flows through", "7", "Oral evidence: The UK and Iran, HC 415",
             "charities.", "Lebanon: an example.", "Q2 Stewart Malcolm McDonald: Thanks."]
    paras = evidence.lines_to_paragraphs(lines)
    assert "Members present: Tom Tugendhat (Chair); Chris Bryant; Stewart Malcolm McDonald." in paras
    assert "Q1 Chair: What is the IRGC-linked network doing?" in paras
    assert "Kasra Aarabi: Funding flows through charities." in paras
    rec = {"id": 644, "meetingDate": "2020-07-07T00:00:00", "committees": [{"id": 78, "name": "FAC"}],
           "witnesses": [{"name": "Kasra Aarabi"}]}
    recs, diag = evidence.parse_session(paras, rec, "pdf", PeopleIndex(PEOPLE), {78}, "u")
    assert [(r["speaker_label"], r["speaker_role"]) for r in recs] == [
        ("Chair", "chair"), ("Kasra Aarabi", "witness"), ("Stewart Malcolm McDonald", "member")]
    assert recs[1]["text"] == "Funding flows through charities.\nLebanon: an example."
    assert diag["date"] == "2020-07-03" and diag["date_mismatch"] is True


def test_choose_document():
    html = {"document": {"files": [{"fileDataFormat": "Html"}, {"fileDataFormat": "Pdf"}]}}
    pdf = {"document": {"files": [{"fileDataFormat": "OriginalFormat", "fileName": "OE00000644.pdf"}]}}
    doc = {"document": {"files": [{"fileDataFormat": "OriginalFormat", "fileName": "x.docx"}]}}
    assert evidence.choose_document(html)[:2] == ("html", "Html")
    assert evidence.choose_document(pdf)[:2] == ("pdf", "OriginalFormat")
    assert evidence.choose_document(doc)[0] is None
    assert evidence.choose_document({"document": None}) == (None, None, "no_document")


# ---------------------------------------------------------------------------------------------
# pipeline
# ---------------------------------------------------------------------------------------------
def test_shards_cover_corpus_years():
    params = load_params()
    assert pipeline.n_shards(params) == 16
    assert pipeline.shard_year(params, 0) == 2010 and pipeline.shard_year(params, 15) == 2025
    with pytest.raises(ValueError):
        pipeline.shard_year(params, 16)


def test_schema_is_stable_across_arenas(tmp_path, people):
    p = tmp_path / "d.xml"
    p.write_bytes(OLD_XML)
    deb, _ = parlparse.parse_day(p, parlparse.DayFile("chamber", "2011-01-10", "b", p.name, 1), people)
    ev, _ = _session(people)
    t = pipeline.to_table(deb + ev)
    assert t.schema == pipeline.SCHEMA and t.num_rows == len(deb) + len(ev)
    assert set(deb[0]) - set(pipeline.SCHEMA.names) == set()
    assert set(ev[0]) - set(pipeline.SCHEMA.names) == set()
    assert pipeline.to_table([]).schema == pipeline.SCHEMA


# ---------------------------------------------------------------------------------------------
# regressions found by running the parser on real transcripts (2026-11-26)
# ---------------------------------------------------------------------------------------------
PEOPLE2 = {
    "persons": [
        {"id": "p/mdh", "other_names": [{"name": "Martin Docherty-Hughes", "note": "Alternate"},
                                        {"given_name": "Martin", "family_name": "Docherty", "note": "Main"}]},
        {"id": "p/ohara", "other_names": [{"given_name": "Brendan", "family_name": "O'Hara", "note": "Main"}]},
        {"id": "p/stevens", "other_names": [{"given_name": "Jo", "family_name": "Stevens", "note": "Main"}]},
        {"id": "p/blunt", "other_names": [{"given_name": "Crispin", "family_name": "Blunt", "note": "Main"}]},
        {"id": "p/seely", "other_names": [{"given_name": "Bob", "family_name": "Seely", "note": "Main"}]},
        {"id": "p/minister", "other_names": [{"given_name": "Anne", "family_name": "Minister", "note": "Main"}]},
    ],
    "memberships": [{"id": f"m{i}", "person_id": pid, "post_id": f"uk.org.publicwhip/cons/{i}",
                     "start_date": "2010-05-06"} for i, pid in enumerate(
        ["p/mdh", "p/ohara", "p/stevens", "p/blunt", "p/seely", "p/minister"])],
}

HTML2 = """<html><body>
<p>Defence Committee</p>
<p>Oral evidence: 5G security, HC 201Tuesday 2 June 2020</p>
<p>Members present:</p>
<p>Crispin Blunt (Chair); Martin Docherty-Hughes; Brendan O'Hara</p>
<p>Foreign Affairs Committee Members present: Bob Seely.</p>
<p>– Witnesses: Anne Minister MP, Minister of State, gave evidence.</p>
<p>Q1 Chair: Opening question.</p>
<p>Anne Minister: An answer.</p>
<p>Q2 Brendan O’Hara: A question with a curly apostrophe in the label.</p>
<p>Q3 Martin Docherty-Hughes: Name known to people.json only as an alternate.</p>
<p>Q4 Bob Seely: Visiting FAC member.</p>
<p>Q5 Jo Stevens: Not listed anywhere, but a sitting MP.</p>
</body></html>"""


def test_regressions_from_real_transcripts():
    ppl = PeopleIndex(PEOPLE2)
    rec = {"id": 448, "meetingDate": "2020-06-02T00:00:00", "committees": [{"id": 24, "name": "Defence Committee"}]}
    paras = evidence.html_paragraphs(HTML2.encode("utf-8"))
    h = evidence.parse_header(paras, rec)
    assert [(m.display, m.is_chair, m.also_present) for m in h.members] == [
        ("Crispin Blunt", True, False), ("Martin Docherty-Hughes", False, False),
        ("Brendan O'Hara", False, False), ("Bob Seely", False, True)]
    assert "minister" in h.witness_words          # dash-prefixed witness line still read
    recs, diag = evidence.parse_session(paras, rec, "html", ppl, {24, 78}, "u")
    got = [(r["speaker_label"], r["speaker_role"], r["person_id"]) for r in recs]
    assert got == [
        ("Chair", "chair", "p/blunt"),
        ("Anne Minister", "witness", None),
        ("Brendan O’Hara", "member", "p/ohara"),
        ("Martin Docherty-Hughes", "member", "p/mdh"),
        ("Bob Seely", "member_also_present", "p/seely"),
        ("Jo Stevens", "mp_not_listed", "p/stevens"),
    ]
    assert diag["date"] == "2020-06-02"


def test_unsplit_alternate_names_never_match_on_surname_alone():
    ppl = PeopleIndex(PEOPLE2)
    assert ppl.match_mp("Martin Docherty-Hughes", "2020-01-01") == ("p/mdh", "exact")
    assert ppl.match_mp("Mr Docherty-Hughes", "2020-01-01") == (None, "not_found")
    assert ppl.match_mp("Mr Docherty", "2020-01-01") == ("p/mdh", "family_only")
    assert name_tokens("Brendan O’Hara") == name_tokens("Brendan O'Hara") == ["brendan", "ohara"]


def test_joint_session_detected_from_title_and_pdf_title_kept_separate():
    joint = ["Science and Technology Committee and Defence Committee", "Oral evidence: Drones, HC 2021",
             "Tuesday 11 June 2019", "Members present: Norman Lamb (Chair); Dr Julian Lewis.",
             "Q1 Chair: Welcome.", "Q2 Dr Lewis: Question."]
    rec = {"id": 9401, "meetingDate": "2019-06-11T00:00:00", "committees": [{"id": 24, "name": "Defence Committee"}]}
    recs, diag = evidence.parse_session(joint, rec, "html", PeopleIndex(PEOPLE), {24, 78}, "u")
    assert diag["joint_title"] is True and all(r["other_committee_present"] for r in recs)
    assert evidence.parse_header(["Defence Sub-Committee", "x"], rec).joint_title is False
    # PDF: the title line must not absorb the following text ("... the Committee put questions")
    paras = evidence.lines_to_paragraphs(["Foreign Affairs Committee", "From Monday 22 June the Committee",
                                          "put questions to witnesses."])
    assert paras == ["Foreign Affairs Committee", "From Monday 22 June the Committee put questions to witnesses."]
    assert evidence.parse_header(paras, rec).joint_title is False


def test_manifest_register_and_sample_runs_do_not_register(tmp_path, monkeypatch):
    from hansard_sec import manifest
    (tmp_path / "04_Data").mkdir()
    (tmp_path / "04_Data" / "MANIFEST.md").write_text("| header |\n")
    monkeypatch.setattr(manifest, "ROOT", tmp_path)
    out = tmp_path / "speeches_2014.parquet"
    out.write_bytes(b"abc")
    pipeline._register(out, "note", sample=True)
    assert (tmp_path / "04_Data" / "MANIFEST.md").read_text() == "| header |\n"
    pipeline._register(out, "speeches 2014", sample=False)
    rows = (tmp_path / "04_Data" / "MANIFEST.md").read_text().splitlines()
    assert len(rows) == 2 and str(out) in rows[1] and manifest.sha256(out)[:16] in rows[1]
    assert pipeline.PRODUCER in rows[1] and "speeches 2014" in rows[1]


def test_transcript_status_survives_an_unlisted_mp_mid_session():
    # Regression (2026-11-26 full run): the name-lookup result overwrote the transcript status
    # of every turn after an `mp_not_listed` turn. The earlier fixture only had it last.
    html = HTML2.replace("<p>Q5 Jo Stevens: Not listed anywhere, but a sitting MP.</p>",
                         "<p>Q5 Jo Stevens: Not listed anywhere, but a sitting MP.</p>"
                         "<p>Anne Minister: A reply.</p><p>Q6 Bob Seely: Follow-up.</p>")
    rec = {"id": 448, "meetingDate": "2020-06-02T00:00:00", "committees": [{"id": 24, "name": "Defence Committee"}]}
    paras = evidence.html_paragraphs(html.encode("utf-8"))
    recs, diag = evidence.parse_session(paras, rec, "html", PeopleIndex(PEOPLE2), {24, 78}, "u")
    assert [r["speaker_role"] for r in recs][-3:] == ["mp_not_listed", "witness", "member_also_present"]
    assert {r["transcript_status"] for r in recs} == {"corrected"}
    assert diag["transcript_status"] == "corrected"
    recs_u, _ = evidence.parse_session(paras, rec, "html", PeopleIndex(PEOPLE2), {24, 78}, "u",
                                       meta={"transcript_status": "uncorrected"})
    assert {r["transcript_status"] for r in recs_u} == {"uncorrected"}
