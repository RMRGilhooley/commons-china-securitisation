"""Known-answer tests for the pre-2013 evidence path (Internet Archive; legacy layouts).

Fixtures are synthetic but copy the real structures found on 2026-11-26 in archived pages of
publications.parliament.uk (FAC HC 438/514/114, Defence HC 110/586).
"""
from __future__ import annotations

from hansard_sec.ingest import compare, evidence, legacy, wayback
from hansard_sec.ingest.people import PeopleIndex

NAV = "".join(f"<p>{x}</p>" for x in ("Accessibility", "Home", "Committees", "News", "Topics"))
FOOT = "".join(f"<p>{x}</p>" for x in ("A-Z index", "Glossary", "Contact us", "Copyright"))

DATED_INDEX = b"""<html><head><title>House of Commons - Foreign Affairs Committee - Minutes of Evidence</title>
<meta name="Date" content="8 September 2010"></head><body>
<CENTER>Oral Evidence</CENTER><P><CENTER>Taken before the Foreign Affairs Committee</CENTER>
<P><CENTER>on Wednesday 8 September 2010</CENTER><P><CENTER>Members present</CENTER>
<TABLE><TR><TD>Richard Ottaway (Chair) </TD><TD>Andrew Rosindell</TD></TR>
<TR><TD>Mr John Baron</TD><TD>Mr Frank Roy </TD></TR></TABLE>
<P><I>Witness:</I> Michael Semple, Fellow, Harvard University, gave evidence.
<P><B>Question Numbers:</B> <A HREF="10090802.htm">1-2</A>
<P><I>Witnesses:</I> Rt Hon William Hague MP, Secretary of State, gave evidence.
<P><B>Question Numbers:</B> <A HREF="10090803.htm">3-4</A>
<A href="10090801.htm">contents</A></body></html>"""

DATED_P2 = ("<html><body>" + NAV + "<p>Michael Semple</p><p>Wednesday 8 September 2010</p>"
            "<p>Q1 Chair: Welcome to the first session.</p><p>Michael Semple: Thank you.</p>"
            "<p>Q2 Mr Baron: A question on reconciliation.</p><p>Michael Semple: An answer.</p>" + FOOT +
            "</body></html>").encode()
DATED_P3 = ("<html><body>" + NAV + "<p>Rt Hon William Hague MP</p><p>Wednesday 8 September 2010</p>"
            "<p>Q3 Mr Roy: Foreign Secretary, a question.</p><p>Mr Hague: A reply.</p>"
            "<p>Q4 Chair: Thank you.</p>" + FOOT + "</body></html>").encode()

UC_FOLDER = ("<html><head><title>House of Commons - Uncorrected Evidence - uc114-i</title></head><body>"
             "<h2>UNCORRECTED TRANSCRIPT OF ORAL EVIDENCE To be published as HC 114-i</h2>"
             "<h2>Oral Evidence taken before the Foreign Affairs Committee on Tuesday 12 June 2012</h2>"
             + NAV + "<p>Session 2012-13</p><p>Evidence heard in Public</p><p>Questions 3 - 4</p>"
             "<p>1.</p><p>This is an uncorrected transcript of evidence taken in public.</p>"
             "<p>Richard Ottaway (Chair)</p><p>Mr John Baron</p><p>Mr Frank Roy</p>"
             "<p>Witnesses: Rt Hon William Hague MP, Secretary of State, gave evidence.</p>"
             "<p>Q3 Mr Roy: Foreign Secretary, a question.</p><p>Mr Hague: A reply.</p>"
             "<p>Q4 Chair: Thank you.</p>" + FOOT + "</body></html>").encode()

C_FOLDER = ("<html><head><title>Corrected Evidence - 514-i</title></head><body>" + NAV +
            "<p>CORRECTED TRANSCRIPT OF ORAL EVIDENCE To be published as HC 514-i</p>"
            "<p>WEDNESDAY 13 OCTOBER 2010</p><p>Questions 1 - 2</p>"
            "<p>This is an uncorrected transcript of evidence taken in public.</p>"     # leftover boilerplate
            "<p>Members present:</p><p>Richard Ottaway (Chair)</p><p>Mr John Baron</p>"
            "<p>Examination of Witnesses</p><p>Witness: Michael Semple gave evidence.</p>"
            "<p>Q1 Chair: Hello.</p><p>Q2 Mr Baron: Hi.</p>" + FOOT + "</body></html>").encode()

PEOPLE = {
    "persons": [{"id": "p/ottaway", "other_names": [{"given_name": "Richard", "family_name": "Ottaway"}]},
                {"id": "p/baron", "other_names": [{"given_name": "John", "family_name": "Baron"}]},
                {"id": "p/roy", "other_names": [{"given_name": "Frank", "family_name": "Roy"}]},
                {"id": "p/rosindell", "other_names": [{"given_name": "Andrew", "family_name": "Rosindell"}]}],
    "memberships": [{"id": f"m{i}", "person_id": p, "post_id": f"uk.org.publicwhip/cons/{i}", "start_date": "2010-05-06"}
                    for i, p in enumerate(["p/ottaway", "p/baron", "p/roy", "p/rosindell"])],
}
REC = {"id": 0, "committees": [{"id": 78, "name": "Foreign Affairs Committee"}], "witnesses": []}


def _parse(paras, info, meta=None):
    return evidence.parse_session(paras, REC, "html", PeopleIndex(PEOPLE), {78}, "",
                                  meta={"oral_evidence_id": None, "date": info["date"],
                                        "transcript_status": info["transcript_status"], **(meta or {})})


def test_dated_layout_members_from_table_all_panels_and_pages():
    info = legacy.dated_index(DATED_INDEX)
    assert info["date"] == "2010-09-08" and info["committee"] == "Foreign Affairs Committee"
    assert info["members"] == ["Richard Ottaway (Chair)", "Andrew Rosindell", "Mr John Baron", "Mr Frank Roy"]
    assert len(info["witnesses"]) == 2 and info["witnesses"][0].startswith("Michael Semple")   # singular "Witness:"
    assert info["content_pages"] == ["10090802.htm", "10090803.htm"] and info["q_range"] == (1, 4)
    paras, sinfo = legacy.dated_session(DATED_INDEX, [DATED_P2, DATED_P3])
    recs, diag = _parse(paras, sinfo)
    assert diag["date"] == "2010-09-08"
    got = [(r["q_number"], r["speaker_label"], r["speaker_role"], r["person_id"]) for r in recs]
    assert got == [(1, "Chair", "chair", "p/ottaway"), (None, "Michael Semple", "witness", None),
                   (2, "Mr Baron", "member", "p/baron"), (None, "Michael Semple", "witness", None),
                   (3, "Mr Roy", "member", "p/roy"), (None, "Mr Hague", "witness", None),
                   (4, "Chair", "chair", "p/ottaway")]
    # the continuation page's strap and date lines are not appended to the previous turn; no footer
    assert recs[3]["text"] == "An answer." and "A-Z index" not in recs[-1]["text"]


def test_uc_folder_unlabelled_members_and_date_in_heading():
    paras, info = legacy.folder_session([UC_FOLDER])
    assert info["transcript_status"] == "uncorrected" and info["date"] == "2012-06-12"
    assert info["q_range"] == (3, 4)
    h = evidence.parse_header(paras, {})
    assert [m.display for m in h.members] == ["Richard Ottaway", "Mr John Baron", "Mr Frank Roy"]
    recs, _ = _parse(paras, info)
    assert [(r["speaker_role"], r["person_id"]) for r in recs] == [
        ("member", "p/roy"), ("witness", None), ("chair", "p/ottaway")]
    assert all(r["transcript_status"] == "uncorrected" for r in recs)


def test_c_folder_is_corrected_despite_leftover_notice_and_structure_is_not_a_member():
    paras, info = legacy.folder_session([C_FOLDER])
    assert info["transcript_status"] == "corrected"
    assert info["transcript_flag"] == "title_corrected_but_uncorrected_notice"
    assert info["date"] == "2010-10-13"
    h = evidence.parse_header(paras, {})
    assert [m.display for m in h.members] == ["Richard Ottaway", "Mr John Baron"]   # not "Examination of Witnesses"


class _FakePage:
    """Minimal pdfplumber page: words with positions on a 600 pt wide page."""
    width = 600

    def __init__(self, rows):
        self._w = []
        for top, items in rows:
            for x0, text in items:
                self._w.append({"text": text, "x0": x0, "x1": x0 + 5.0 * len(text), "top": top, "bottom": top + 9})

    def extract_words(self, **_):
        return list(self._w)


def _row(top, left=None, right=None, centred=None):
    items = []
    if centred:                       # words spaced 3 pt apart, straddling the middle
        x = 300 - 4 * len(centred)
        for wd in centred.split():
            items.append((x, wd))
            x += 5.0 * len(wd) + 3
    if left:
        x = 40
        for wd in left.split():
            items.append((x, wd))
            x += 5.0 * len(wd) + 3
    if right:
        x = 320
        for wd in right.split():
            items.append((x, wd))
            x += 5.0 * len(wd) + 3
    return (top, items)


def test_pdf_two_columns_centred_headings_and_running_heads():
    page = _FakePage([
        (10, [(40, "cobber"), (80, "Pack:"), (120, "U")]),
        (20, [(40, "Source:"), (90, "/x/120612transcriptCORRECTED.xml")]),
        (30, [(40, "Ev"), (60, "37"), (90, "Foreign"), (140, "Affairs"), (190, "Committee:"), (250, "Evidence")]),
        _row(50, centred="Tuesday 12 June 2012"),
        _row(60, centred="Members present:"),
        _row(70, left="Mr Baron", right="Mr Roy"),
    ] + [_row(80 + 10 * i, left=f"left{i} text", right=f"right{i} text") for i in range(30)])
    lines, info = legacy.pdf_page_lines(page)
    assert info["ev_page"] and "CORRECTED" in info["source_line"]
    assert lines[:2] == ["Tuesday 12 June 2012", "Members present:"]
    body = lines[2:]
    assert body.index("left29 text") < body.index("right0 text")      # whole left column first
    assert "Mr Baron" in body and "Mr Roy" in body and not any("cobber" in x for x in lines)


def test_report_question_range_ignores_misprints():
    qs = [None, 38, None] + list(range(439, 463)) + [3] + list(range(464, 496))
    recs = [{"q_number": q} for q in qs]
    assert wayback.observed_qrange(recs) == (439, 495)
    assert round(wayback.question_coverage(recs, (439, 495)), 3) == 0.982     # Q463 absent in the source


def test_folder_filename_regex_does_not_read_bare_file_as_a_page():
    caps = {p: (f"http://www.publications.parliament.uk{p}", "2013") for p in (
        "/pa/cm201314/cmselect/cmfaff/uc267-i/uc267.htm",           # bare: HC 267, not HC 2 page 67
        "/pa/cm201314/cmselect/cmfaff/uc267-i/uc26701.htm",
        "/pa/cm201314/cmselect/cmfaff/uc529-i/uc529.htm",            # bare only
        "/pa/cm201011/cmselect/cmfaff/438/10090801.htm",
        "/pa/cm201011/cmselect/cmfaff/438/10090802.htm",
        "/pa/cm201213/cmselect/cmfaff/114/114.pdf",
        "/pa/cm201213/cmselect/cmfaff/114/11402.htm")}
    c = wayback.candidates_from_cdx(caps)
    folders = {f["dir"]: (f["hc"], f["pages"]) for f in c["folder"]}
    assert folders["uc267-i"] == ("267", ["/pa/cm201314/cmselect/cmfaff/uc267-i/uc26701.htm"])
    assert folders["uc529-i"] == ("529", ["/pa/cm201314/cmselect/cmfaff/uc529-i/uc529.htm"])
    assert c["dated"][0]["yymmdd"] == "100908" and list(c["dated"][0]["pages"]) == [2]
    assert c["report"][0]["pdf"].endswith("114.pdf")


def test_select_sessions_gap_rule_and_grouping():
    described = [
        {"kind": "dated", "committee": "cmfaff", "date": "2010-09-08", "q_start": 1, "status": "corrected",
         "complete": True, "hc": "438", "yymmdd": "100908", "pages": ["a"]},
        {"kind": "folder_uc", "committee": "cmfaff", "date": "2010-09-08", "q_start": 1, "status": "uncorrected",
         "complete": True, "hc": "438", "dir": "uc438-i", "pages": ["b"]},
        {"kind": "folder_c", "committee": "cmfaff", "date": "2010-09-08", "q_start": 48, "status": "corrected",
         "complete": True, "hc": "438", "dir": "c438-ii", "pages": ["c"]},            # same day, later session
        {"kind": "report", "committee": "cmfaff", "dates": ["2010-09-08", "2013-10-15"], "ev_in_report": True,
         "status": "corrected", "complete": True, "hc": "514", "pages": ["d"]},
        {"kind": "folder_uc", "committee": "cmfaff", "date": "2010-05-10", "q_start": 1, "status": "uncorrected",
         "complete": True, "hc": "1", "dir": "uc1-i", "pages": ["e"]},                # before the corpus
    ]
    gap = {"cmfaff": ("2010-05-18", "2013-10-15", {"2013-10-15"})}
    s = wayback.select_sessions(described, {"cmfaff": 78}, gap)
    assert [(x["date"], x["q_start"]) for x in s] == [("2010-09-08", 1), ("2010-09-08", 48)]
    assert [c["kind"] for c in s[0]["candidates"]] == ["dated", "report", "folder_uc"]   # preference order
    assert s[1]["candidates"][0]["kind"] == "folder_c"


def test_choose_versions_prefers_complete_and_compares_like_with_like():
    def recs(qs):
        return [{"q_number": q} for q in qs]
    dated = {"kind": "dated", "status": "corrected"}
    cfold = {"kind": "folder_c", "status": "corrected"}
    ucful = {"kind": "folder_uc", "status": "uncorrected"}
    parsed = [(dated, recs(range(1, 58)), (1, 62)),        # 92% of declared questions: incomplete
              (cfold, recs(range(1, 63)), (1, 62)),
              (ucful, recs(range(1, 62)), (1, 61))]        # renumbered by one: still comparable
    assert wayback.choose_versions(parsed, 0.95, 2) == (1, 2)
    gap = [(cfold, recs(range(89, 128)), (89, 127)),
           (ucful, recs([q for q in range(89, 128) if not 102 <= q <= 114]), (89, 127))]   # block missing
    assert wayback.choose_versions(gap, 0.95, 2) == (0, None)
    other = [(cfold, recs(range(128, 209)), (128, 208)), (ucful, recs(range(128, 189)), (128, 188))]
    assert wayback.choose_versions(other, 0.95, 2) == (0, None)                   # different text


def test_compare_versions():
    a = [{"speaker_role": "chair", "text": "Welcome to the session, Foreign Secretary."},
         {"speaker_role": "witness", "text": "Thank you."},
         {"speaker_role": "member", "text": "What about China?"}]
    b = [{"speaker_role": "chair", "text": "Welcome to the session Foreign Secretary"},
         {"speaker_role": "witness", "text": "Thanks."},
         {"speaker_role": "member", "text": "What about Chinese investment?"}]
    r = compare.compare_versions(a, b)
    assert r["n_mp_turns_corrected"] == r["n_mp_turns_uncorrected"] == 2
    assert r["same_speaker_sequence"] and 0.8 < r["mp_word_similarity"] < 1.0
    assert r["mp_turns_identical_share"] == 0.5
    assert compare.compare_versions(a, a)["mp_words_changed_share"] == 0.0
