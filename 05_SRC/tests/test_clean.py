"""Stage 20_clean: text rules, presiding officers, evidence roles, attrition accounting.

Fixtures are short synthetic records modelled on real ParlParse / transcript text.
"""
from collections import Counter

import pytest

from hansard_sec.clean import clean_records, filters
from hansard_sec.clean.text import clean_text, gazetteer_from_people

PEOPLE = {"posts": [{"organization_id": "house-of-commons", "area": {"name": n}} for n in
                    ["Penrith and The Border", "St Helens South and Whiston", "Henley", "Kingswood",
                     "Ilford North", "Ilford South", "Stockport", "Ynys Môn", "Bath", "Richmond (Yorks)"]]}
GAZ = gazetteer_from_people(PEOPLE)
PH = {"singular": "Member", "plural": "Members"}


def ct(text, **kw):
    return clean_text(text, GAZ, PH, **kw)


# ---- references --------------------------------------------------------------------------
@pytest.mark.parametrize("raw, want", [
    ("I agree with the hon. Member for Penrith and The Border (Rory Stewart) that it matters.",
     "I agree with the Member that it matters."),
    ("I thank the hon. Member for St Helens South and Whiston (Ms Rimmer) for calling this debate.",
     "I thank the Member for calling this debate."),
    ("My predecessor, my hon. Friend the Member for Kingswood (Chris Skidmore), did excellent work.",
     "My predecessor, the Member, did excellent work."),
    ("My right hon. Friend the Foreign Secretary is right.", "The Foreign Secretary is right."),
    ("Would my right hon. Friend the Prime Minister agree?", "Would the Prime Minister agree?"),
    ("As many hon. Members have said, the right hon. and learned Gentleman’s point stands.",
     "As many Members have said, the Member’s point stands."),
    ("Hon. Members will know this.", "Members will know this."),
    ("not many right hon. or hon. Members would wish it", "not many Members would wish it"),
    ("I thank hon. and right hon. Members for their passion.", "I thank Members for their passion."),
    ("The previous Member for Bath, Mr Smith, lost his seat.", "The previous Member, Mr Smith, lost his seat."),
    ("Will the right hon. and hon. Members for Ilford North and Ilford South agree?", "Will the Members agree?"),
    ("I thank the hon. Member for Bath’s question.", "I thank the Member’s question."),
    ("when my right hon. Friend the Member for Richmond (Yorks) (Mr Hague) was standing",
     "when the Member was standing"),
    ("the sign my hon. Friend the Member for Henley mentioned—the red slash", "the sign the Member mentioned—the red slash"),
    ("the hon. Members for Ilford North (Ann Smith), for Bath (Bob Jones) and Henley spoke.", "The Members spoke."),
    ("the hon. Member for Penrith and The Border and I have been walking.", "The Member and I have been walking."),
])
def test_references_become_placeholder(raw, want):
    assert ct(raw) == want


def test_friend_for_is_not_a_constituency():
    # "for" after Friend/Gentleman/Lady never introduces a constituency
    assert ct("I thank my hon. Friend for Monday’s debate.") == "I thank the Member for Monday’s debate."


def test_unknown_constituency_uses_fallback_and_is_audited():
    fb, c = Counter(), Counter()
    assert ct("I thank the hon. Member for Newtown East (Jane Doe).", counts=c, fallbacks=fb) == "I thank the Member."
    assert fb == {"Newtown East": 1} and c["constituency_fallback"] == 1


def test_member_for_without_place_is_kept():
    assert ct("He was a Member for many years.") == "He was a Member for many years."


def test_parenthesis_that_is_not_a_name_is_kept():
    assert ct("The hon. Member for Bath (as he said, 2010) was right.") == "The Member (as he said, 2010) was right."


def test_constituency_of():
    assert ct("Jobs in my constituency of Ynys Môn are at risk.") == "Jobs in my constituency are at risk."
    assert ct("The constituency of Atlantis is fictional.") == "The constituency of Atlantis is fictional."


# ---- greetings, vocatives, stage directions -----------------------------------------------
@pytest.mark.parametrize("raw, want", [
    ("Mr Speaker, it is an honour.", "It is an honour."),
    ("Thank you, Mr Speaker. I welcome the statement.", "I welcome the statement."),
    ("—not me, Mr Speaker; don’t worry—the agenda", "—not me; don’t worry—the agenda"),
    ("We must act, Madam Deputy Speaker.", "We must act."),
    ("It is a pleasure to serve under your chairmanship, Mr Howarth. I am pleased to speak.", "I am pleased to speak."),
    (("It is a pleasure to serve under your chairmanship, Mr Howarth, and to follow the hon. Member for Henley. "
      "China matters."), "China matters."),
    ("Thank you, Chair. Chair, may I ask about China?", "May I ask about China?"),
    ("A final point, Chair.", "A final point."),
    ("I agree with the Chair that this matters.", "I agree with the Chair that this matters."),
    ("I beg to move,\nThat this House has considered China.", "That this House has considered China."),
    ("We will not give way. [Interruption.] We will not.", "We will not give way. We will not."),
    ("Yes. [Hon. Members: “Hear, hear.”] Indeed.", "Yes. Indeed."),
    ("***", ""),
])
def test_greetings_vocatives_and_stage_directions(raw, want):
    assert ct(raw) == want


def test_chair_surname_vocative_only_for_presiding_chair():
    assert ct("I hope, Mr Howarth, that we agree.", chair_surname="Howarth") == "I hope, that we agree."
    assert ct("I hope, Mr Howarth, that we agree.") == "I hope, Mr Howarth, that we agree."
    assert ct("Mr Howarth said so.", chair_surname="Howarth") == "Mr Howarth said so."


BONE_2014 = (  # uk.org.publicwhip/debate/2014-10-14b.272.2, abridged
    "I have the great pleasure of presenting this petition, which has been organised by my constituent.\n"
    "The petition states:\n"
    "The Humble Petition of Residents of Rushden, Northamptonshire and the surrounding areas,\n"
    "Sheweth,\n"
    "That the Petitioners believe that the proposed planning application is unacceptable.\n"
    "Wherefore your Petitioners pray that your Honourable House urges the Department to act.\n"
    "And your Petitioners, as in duty bound, will ever pray.\n[P001389]")


def test_petition_text_is_cut_and_mps_own_words_kept():
    from hansard_sec.clean.text import strip_petition_text
    kept, cut = strip_petition_text(BONE_2014)
    assert kept == "I have the great pleasure of presenting this petition, which has been organised by my constituent."
    assert cut > 40


@pytest.mark.parametrize("start", ["Declares that the petitioners believe that X.", "Shows that in August 2009 X.",
                                   "The petition of residents of Bath,", "Following is the full text of the petition:"])
def test_modern_petition_openings_are_recognised(start):
    from hansard_sec.clean.text import strip_petition_text
    assert strip_petition_text(f"I present this petition.\n{start}\nMore.")[0] == "I present this petition."


def test_only_petition_headings_count_not_e_petition_debates():
    from hansard_sec.clean.text import is_petition_record
    assert is_petition_record("PETITION — Planning application for Rushden Recycling Centre", None)
    assert is_petition_record("Petitions", "Hong Kong")
    assert not is_petition_record(None, "e-petition 554150 relating to Hong Kong")
    assert not is_petition_record("Hong Kong", None)


@pytest.mark.parametrize("text, kept", [  # residual cases from the first petition run (27 Nov 2026)
    (("I rise to support the Member and to hand in a petition in the same terms with 71 signatories from my "
      "constituency. The petitioners therefore request that the House urges the Government to act."),
     "I rise to support the Member and to hand in a petition in the same terms with 71 signatories from my constituency."),
    ("The petition is from the friends and users of the Archway centre, Walsall. The petitioners object to the cuts.",
     "The petition is from the friends and users of the Archway centre, Walsall."),
    ("The petitions are from the residents of North Werrington.\nThe first petition states:\nThe Petition of residents.",
     "The petitions are from the residents of North Werrington."),
    ("I present this petition. This is a petition of the residents of the United Kingdom, who declare that X.",
     "I present this petition."),
])
def test_petition_text_cut_from_the_sentence_where_it_begins(text, kept):
    from hansard_sec.clean.text import strip_petition_text
    assert strip_petition_text(text)[0] == kept


@pytest.mark.parametrize("major, text, want", [
    ("DELEGATED LEGISLATION", "I rise to present a petition of 2,000 residents of Wakefield. The petitioners ask.", True),
    ("EUROPEAN UNION (WITHDRAWAL) BILL", "I rise to table a petition on behalf of Glasgow East. More.", True),
    ("PEITTIONS", "I present a petition on behalf of Suffolk Coastal residents.", True),
    ("Hong Kong", "I beg to move, That this House has considered e-petition 300148 relating to Hong Kong.", False),
    ("China", "China matters. Last year I presented a petition on this. The petitioners were right.", False),
])
def test_petition_presentation_found_by_heading_or_first_sentence(major, text, want):
    from hansard_sec.clean.text import is_petition_record
    assert is_petition_record(major, None, text) is want


def test_clean_records_cuts_petitions_only_under_petition_heading():
    params = {**PARAMS, "clean": {**PARAMS["clean"], "drop_petition_text": True}}
    r = _ch(0, "Peter Bone", "p/9", BONE_2014)
    r["major_heading"] = "PETITION — Planning application for Rushden Recycling Centre (Wellingborough)"
    out, diag = clean_records([r], params, GAZ)
    assert out[0]["text"].startswith("I have the great pleasure") and "Petitioners" not in out[0]["text"]
    assert out[0]["text_raw"] == BONE_2014 and diag["petitions"]["cut"] == 1
    mention = ("China matters to my constituents. Last year I presented a petition on this subject. "
               "The petitioners were right, and the House should listen to them now.")
    r2 = _ch(1, "Ann Smith", "p/1", mention)                        # a speech that only mentions a petition
    out2, _ = clean_records([r2], params, GAZ)
    assert out2[0]["text"] == mention


def test_evidence_bracketed_insertions_are_kept():
    assert ct("They said [the regime] would fall.") == "They said [the regime] would fall."


# ---- presiding officers -------------------------------------------------------------------
@pytest.mark.parametrize("v, want", [
    ("Mr Speaker", True), ("Madam Deputy Speaker", True), ("Mr Speaker-Elect", True),
    ("The Chairman of Ways and Means", True), ("The First Deputy Chairman", True), ("The Temporary Chair", True),
    ("The Chair", True), ("Mr. Deputy Speaker", True), ("TheTemporary Chair", True),
    ("The Prime Minister", False), ("Chair of the Liaison Committee", False),
    ("The Secretary of State for Business", False), (None, False),
])
def test_presiding_labels(v, want):
    assert filters.is_presiding_label(v) is want


def _wh(seq, name, pid, text, minor="Mental Health in Prisons", nospeaker=False):
    return {"record_id": f"wh.{seq}", "arena": "westminster_hall", "date": "2018-01-10", "seq": seq,
            "source": "parlparse", "source_file": "westminster2018-01-10a.xml", "major_heading": None,
            "minor_heading": minor, "speaker_name": name, "person_id": pid, "speakeroffice": None,
            "nospeaker": nospeaker, "text": text}


def test_westminster_hall_chair_dropped_only_while_presiding():
    recs = [
        _wh(0, "Marie Rimmer", "p/1", "I beg to move.", minor="Mental Health — [Mr George Howarth in the Chair]"),
        _wh(1, "George Howarth", "p/2", "Order.", minor="Mental Health — [Mr George Howarth in the Chair]"),
        _wh(2, "Marie Rimmer", "p/1", "Thank you.", minor="Disability — [Andrew Rosindell in the Chair]"),
        _wh(3, "George Howarth", "p/2", "Now I speak from the floor.", minor="Disability — [Andrew Rosindell in the Chair]"),
        _wh(4, "Andrew Rosindell", "p/3", "Order.", minor="Disability — [Andrew Rosindell in the Chair]"),
    ]
    labels, surnames, markers = filters.presiding_flags(recs)
    assert labels == [None, "chair_marker", None, None, "chair_marker"]
    assert surnames[0] == "Howarth" and surnames[3] == "Rosindell"
    assert [m["person_id"] for m in markers] == ["p/2", "p/3"]


def test_marker_inside_text_applies_from_next_record_and_unresolved_marker_resets():
    recs = [
        _wh(0, "Andrew Rosindell", "p/3", "x", minor="A"),
        _wh(1, None, None, "[Andrew Rosindell in the Chair]", minor="A", nospeaker=True),
        _wh(2, "Andrew Rosindell", "p/3", "I call the Minister.", minor="A"),
        _wh(3, None, None, "[Madam Deputy Speaker in the Chair]", minor="A", nospeaker=True),
        _wh(4, "Andrew Rosindell", "p/3", "From the floor.", minor="A"),
    ]
    labels, _, _ = filters.presiding_flags(recs)
    assert labels == [None, None, "chair_marker", None, None]


ROSTER = {"p/40": [("2009-06-22", "2019-11-04", "Speaker")],
          "p/41": [("2010-06-08", "2013-09-10", "First Deputy Chairman of Ways and Means")]}


def test_roster_catches_unlabelled_presiding_officers_only_within_their_spell():
    recs = [_wh(0, "John Bercow", "p/40", "I call the Minister."), _wh(1, "Nigel Evans", "p/41", "From the floor.")]
    recs[1]["date"] = "2014-05-01"          # after his spell: a backbencher again
    labels, _, _ = filters.presiding_flags(recs, ROSTER)
    assert labels == ["roster:Speaker", None]


def test_office_label_takes_precedence_over_roster():
    r = _wh(0, "Lindsay Hoyle", "p/41", "Order.")
    r["speakeroffice"], r["date"] = "Mr Deputy Speaker", "2011-01-01"
    assert filters.presiding_flags([r], ROSTER)[0] == ["office:Mr Deputy Speaker"]


def test_codebook_roster_loads_and_spells_are_ordered():
    from hansard_sec.config import ROOT, load_params
    path = ROOT / load_params()["clean"]["presiding_roster"]
    roster = filters.load_roster(path)
    assert "uk.org.publicwhip/person/10040" in roster            # John Bercow
    for spells in roster.values():
        for start, end, _ in spells:
            assert len(start) == 10 and start <= end
    assert filters.roster_office(roster, "uk.org.publicwhip/person/10295", "2020-02-01") == "Speaker"
    assert filters.roster_office(roster, "uk.org.publicwhip/person/10295", "2010-05-20") is None


@pytest.mark.parametrize("marker, speaker", [
    ("Mr Mike Weir", "Michael Weir"), ("Mr Jim Hood", "Jimmy Hood"), ("Ian Paisley", "Ian Paisley Jnr"),
    ("Sir Roger Gale", "Roger Gale"),
])
def test_marker_names_that_differ_from_speaker_names_resolve(marker, speaker):
    recs = [_wh(0, "Jim Shannon", "p/1", "x", minor=f"[{marker} in the Chair]"),
            _wh(1, speaker, "p/2", "Not now.", minor=f"[{marker} in the Chair]")]
    assert filters.presiding_flags(recs)[0] == [None, "chair_marker"]


def test_order_opener_marks_chair_for_its_debate_section_only():
    recs = [  # Roger Gale presiding in the chamber with no label or marker (2023)
        _wh(0, "Roger Gale", "p/7", "I call the Minister.", minor="Debate A"),
        _wh(1, "Ann Smith", "p/1", "Order is needed in our prisons.", minor="Debate A"),
        _wh(2, "Roger Gale", "p/7", "Order. The hon. Lady must sit down.", minor="Debate A"),
        _wh(3, "Roger Gale", "p/7", "My constituents in Thanet want answers.", minor="Debate B"),
    ]
    labels, _, _ = filters.presiding_flags(recs)
    assert labels == ["order_chair", None, "order_chair", None]


def test_gazetteer_also_holds_names_without_bracketed_qualifier():
    assert ct("I agree with the hon. Member for Richmond.") == "I agree with the Member."


def test_ambiguous_marker_name_is_not_guessed():
    recs = [_wh(0, "James Gray", "p/8", "x", minor="[Mr Gray in the Chair]"),
            _wh(1, "Chris Gray", "p/9", "y", minor="[Mr Gray in the Chair]")]
    labels, _, markers = filters.presiding_flags(recs)
    assert labels == [None, None] and markers[0]["person_id"] is None


# ---- clean_records: evidence roles and accounting -----------------------------------------
PARAMS = {"corpus": {"min_words": 5},
          "clean": {"evidence_keep_roles": ["chair", "member", "member_also_present", "mp_not_listed"],
                    "drop_online_forum": True, "reference_placeholder": PH, "audit_examples": 5}}
LONG = "China is a systemic challenge to our security and prosperity."


def _ev(i, role, pid="p/1", forum=False, text=LONG):
    return {"record_id": f"oe.{i}", "arena": "committee_evidence", "date": "2020-06-01", "seq": i,
            "source": "committees_api", "source_file": None, "speaker_role": role, "person_id": pid,
            "online_forum": forum, "nospeaker": None, "text": text}


def _ch(i, name, pid, text=LONG, office=None, nospeaker=False):
    return {"record_id": f"ch.{i}", "arena": "chamber", "date": "2020-06-01", "seq": i, "source": "parlparse",
            "source_file": "debates2020-06-01a.xml", "major_heading": "China", "minor_heading": None,
            "speaker_name": name, "person_id": pid, "speakeroffice": office, "nospeaker": nospeaker, "text": text}


def test_clean_records_reasons_and_totals():
    recs = [
        _ch(0, None, None, "China", nospeaker=True),                  # no_speaker
        _ch(1, "Lindsay Hoyle", "p/5", "Order. " + LONG, office="Mr Deputy Speaker"),  # presiding_officer
        _ch(2, "Mr Speaker", None, LONG),                             # presiding_officer
        _ch(3, "Hon. Members", None, LONG),                           # no_person_id
        _ch(4, "Tom Tugendhat", "p/6", "Thank you, Mr Speaker. Yes."),  # under_min_words after cleaning
        _ch(5, "Tom Tugendhat", "p/6", LONG),                         # kept
        _ev(6, "chair"), _ev(7, "member"), _ev(8, "mp_not_listed"),   # kept
        _ev(9, "witness"), _ev(10, "ambiguous"), _ev(11, "unknown"),
        _ev(12, "member", forum=True),
    ]
    out, diag = clean_records(recs, PARAMS, GAZ)
    assert [r["record_id"] for r in out] == ["ch.5", "oe.6", "oe.7", "oe.8"]
    a = diag["attrition"]
    assert a["no_speaker"] == {"chamber": 1} and a["presiding_officer"] == {"chamber": 2}
    assert a["no_person_id"] == {"chamber": 1} and a["under_min_words"] == {"chamber": 1}
    assert a["witness"] == {"committee_evidence": 1}
    assert a["evidence_unattributed"] == {"committee_evidence": 2}
    assert a["online_forum"] == {"committee_evidence": 1}
    assert diag["presiding_labels"] == {"office:Mr Deputy Speaker": 1, "name:Mr Speaker": 1}
    assert out[0]["text_raw"] == LONG and out[0]["n_words"] == len(LONG.split())


def test_evidence_chair_is_not_a_presiding_officer():
    out, _ = clean_records([_ev(0, "chair")], PARAMS, GAZ)
    assert len(out) == 1


def test_min_words_applies_after_text_rules():
    text = "It is a pleasure to serve under your chairmanship, Mr Howarth. China matters."
    out, diag = clean_records([_ch(0, "A B", "p/1", text)], PARAMS, GAZ)
    assert out == [] and diag["attrition"]["under_min_words"] == {"chamber": 1}
