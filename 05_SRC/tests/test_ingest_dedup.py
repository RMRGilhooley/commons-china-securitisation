"""Evidence sessions must enter the corpus once (regressions from the 2026-11-26 full run)."""
from hansard_sec.ingest import dedup


def _sess(id_, source, rank, complete, date, texts, cid="78", cname="Foreign Affairs Committee"):
    recs = [{"date": date, "speaker_role": "chair" if i == 0 else "member", "text": t,
             "committee_ids": cid, "committee_names": cname, "other_committee_present": False}
            for i, t in enumerate(texts)]
    recs.insert(1, {"date": date, "speaker_role": "witness", "text": "A witness answer.",
                    "committee_ids": cid, "committee_names": cname, "other_committee_present": False})
    return {"id": id_, "source": source, "rank": rank, "complete": complete, "records": recs}


OPEN = ["Good afternoon, Mr Sprague, Mr Parker and Mr Butcher. Welcome.",
        "In general, the impression that we have had from Ministers is mixed.",
        "From our perspective, it's perhaps not a policy change, but a shift.",
        "Next question on licensing.", "And finally on exports."]


def test_joint_session_filed_under_both_committees_is_kept_once_with_both_committees():
    fac = _sess("wb.cmfaff.2010-12-13.1", "wayback", 0, True, "2010-12-13", OPEN)
    dfc = _sess("wb.cmdfence.2010-12-13.1", "wayback", 0, True, "2010-12-13", OPEN, "24", "Defence Committee")
    kept, dropped = dedup.dedupe([dfc, fac])
    assert len(kept) == 1 and len(dropped) == 1
    r = kept[0]["records"][0]
    assert r["committee_ids"] == "24;78" and r["other_committee_present"] is True
    assert set(r["committee_names"].split("; ")) == {"Foreign Affairs Committee", "Defence Committee"}


def test_copies_split_by_renumbering_keep_the_preferred_version():
    dated = _sess("wb.cmdfence.2011-05-04.597", "wayback", 0, True, "2011-05-04", OPEN, "24")
    cfold = _sess("wb.cmdfence.2011-05-04.598", "wayback", 1, True, "2011-05-04",
                  [t.replace("it's", "it’s") for t in OPEN], "24")     # typographic difference only
    kept, dropped = dedup.dedupe([cfold, dated])
    assert [s["id"] for s in kept] == ["wb.cmdfence.2011-05-04.597"]
    assert dropped[0][0]["id"] == "wb.cmdfence.2011-05-04.598"


def test_api_copy_beats_archive_and_complete_beats_incomplete():
    arch = _sess("wb.x", "wayback", 0, True, "2013-11-05", OPEN)
    api = _sess(3501, "api", -1, True, "2013-11-05", OPEN)
    assert dedup.dedupe([arch, api])[0][0]["id"] == 3501
    inc = _sess("wb.a", "wayback", 0, False, "2011-01-01", OPEN)
    com = _sess("wb.b", "wayback", 3, True, "2011-01-01", OPEN)
    assert dedup.dedupe([inc, com])[0][0]["id"] == "wb.b"


def test_different_sessions_and_short_sessions_are_not_merged():
    a = _sess("a", "wayback", 0, True, "2010-09-08", OPEN)
    b = _sess("b", "wayback", 0, True, "2010-09-08", ["Foreign Secretary, welcome."] + OPEN[1:])
    c = _sess("c", "wayback", 0, True, "2010-09-09", OPEN)                  # same text, other day
    short1 = _sess("s1", "wayback", 0, True, "2012-01-01", ["Thank you.", "Thanks."])
    short2 = _sess("s2", "wayback", 0, True, "2012-01-01", ["Thank you.", "Thanks."])
    kept, dropped = dedup.dedupe([a, b, c, short1, short2])
    assert len(kept) == 5 and dropped == []
