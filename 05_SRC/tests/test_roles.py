"""Stage 22_roles: biography parsing and the dated group coding."""
import pandas as pd
import pytest

from hansard_sec.config import load_params
from hansard_sec.roles.members import parse_biography
from hansard_sec.roles.pipeline import RoleIndex

PARAMS = load_params()
W = PARAMS["roles"]["whip_patterns"]


def post(name, start, end=None, house=1):
    return {"name": name, "startDate": f"{start}T00:00:00", "endDate": f"{end}T00:00:00" if end else None, "house": house}


BIOS = {
    "1": {"value": {  # minister, then whip, Conservative throughout; FAC member before office
        "governmentPosts": [post("Minister of State (Foreign Office)", "2014-07-15", "2016-07-13"),
                            post("Lord Commissioner of HM Treasury", "2016-07-14", "2017-06-08")],
        "oppositionPosts": [], "committeeMemberships": [post("Foreign Affairs Committee", "2010-07-01", "2014-07-14")],
        "partyAffiliations": [post("Conservative", "2005-05-05")],
        "houseMemberships": [post("Commons", "2005-05-05", "2015-03-30"), post("Commons", "2015-05-07")]}},
    "2": {"value": {  # Labour shadow minister; Labour stops being the Official Opposition in July 2024
        "governmentPosts": [post("Minister of State (Defence)", "2024-07-06")],
        "oppositionPosts": [post("Shadow Minister (Defence)", "2015-09-01", "2024-07-04")],
        "committeeMemberships": [post("Intelligence and Security Committee of Parliament", "2012-01-01", "2015-03-30"),
                                 post("Defence Committee", "2011-01-01", "2015-03-30")],
        "partyAffiliations": [post("Labour (Co-op)", "2010-05-06")],
        "houseMemberships": [post("Commons", "2010-05-06")]}},
    "3": {"value": {  # Lib Dem spokesperson: not the Official Opposition
        "governmentPosts": [], "oppositionPosts": [post("Liberal Democrat Spokesperson (Foreign Affairs)", "2017-06-20")],
        "committeeMemberships": [post("Defence Sub-Committee", "2018-01-01", "2019-11-06"),
                                 post("Science and Technology Committee (Lords)", "2018-01-01", house=2)],
        "partyAffiliations": [post("Liberal Democrat", "2010-05-06")],
        "houseMemberships": [post("Commons", "2010-05-06")]}},
    "4": {"value": {  # Conservative shadow minister after July 2024
        "governmentPosts": [], "oppositionPosts": [post("Shadow Minister (Home Office)", "2024-07-19")],
        "committeeMemberships": [], "partyAffiliations": [post("Conservative", "2019-12-12")],
        "houseMemberships": [post("Commons", "2019-12-12")]}},
}


@pytest.fixture(scope="module")
def idx():
    rows = [r for mid, b in BIOS.items() for r in parse_biography(mid, b, W)]
    pps = pd.DataFrame([{"datadotparl_id": "4", "start": "2020-02-14", "end": "2021-09-15"}])
    return RoleIndex(pd.DataFrame(rows), PARAMS, pps)


def test_parse_flags_whips_and_drops_lords_committees():
    rows = parse_biography("1", BIOS["1"], W)
    whips = {r["name"]: r["whip"] for r in rows if r["kind"] == "government_post"}
    assert whips == {"Minister of State (Foreign Office)": False, "Lord Commissioner of HM Treasury": True}
    lords = parse_biography("3", BIOS["3"], W)
    assert not any("Lords" in r["name"] for r in lords)


def test_precedence_and_select_committee(idx):
    assert idx.assign("1", "2012-01-10")["group"] == "select_committee"
    a = idx.assign("1", "2015-01-10")
    assert a["group"] == "government_frontbench" and not a["gov_whip_only"]


def test_whip_only_drops_out_of_ministers_only(idx):
    a = idx.assign("1", "2017-01-10")
    assert a["group"] == "government_frontbench" and a["gov_whip_only"]
    assert a["group_ministers_only"] == "other"


def test_official_opposition_rule(idx):
    assert idx.assign("2", "2018-03-01")["group"] == "opposition_frontbench"   # Labour (Co-op) counts
    assert idx.assign("2", "2024-07-10")["group"] == "government_frontbench"
    assert idx.assign("3", "2018-03-01")["opp_frontbench"] is False              # Lib Dem spokesperson
    assert idx.assign("3", "2018-03-01")["group"] == "select_committee"          # Defence Sub-Committee
    assert idx.assign("4", "2024-09-01")["group"] == "opposition_frontbench"     # Conservatives after July 2024


def test_isc_is_an_indicator_not_a_group(idx):
    a = idx.assign("2", "2013-06-01")
    assert a["isc"] and a["group"] == "select_committee"


def test_pps_only_changes_the_robustness_coding(idx):
    a = idx.assign("4", "2021-01-01")
    assert a["pps"] and a["group"] == "other" and a["group_with_pps"] == "government_frontbench"
    assert not idx.assign("4", "2022-01-01")["pps"]


def test_tenure_skips_breaks_in_service(idx):
    t = idx.assign("1", "2016-05-07")["tenure_years"]
    assert 10.8 < t < 11.0          # 2005-05-05..2015-03-30 (~9.9 y) + 2015-05-07..2016-05-07 (1 y)


def test_unknown_member():
    i = RoleIndex(pd.DataFrame(columns=["datadotparl_id", "kind", "name", "start", "end", "whip"]), PARAMS)
    a = i.assign("999", "2015-01-01")
    assert a["roles_found"] is False and a["group"] == "other"


def test_pps_name_matching_strategies():
    from hansard_sec.roles.pps import Matcher, norm_name

    mem = pd.DataFrame({"datadotparl_id": ["10", "11", "12", "13"],
                        "name_display": ["Mr Edward Argar", "Jacob Rees-Mogg", "Lord Gove", "Mrs Suella Braverman"],
                        "name_wikidata": ["Edward Argar", "Jacob Rees-Mogg", "Michael Gove", "Suella Braverman"],
                        "aliases": ["", "", "", "Suella Fernandes"]})
    house = {"value": {"houseMemberships": [{"house": 1, "startDate": "2010-05-06T00:00:00", "endDate": None}]}}
    m = Matcher(mem, {k: house for k in ["10", "11", "12", "13"]})
    assert norm_name("The Rt Hon Thérèse Coffey MP") == "therese coffey"
    assert m.match("Ed Argar", "2018-01-01") == ("10", "matched")
    assert m.match("Rees- Mogg", "2018-01-01") == ("11", "matched")
    assert m.match("Rt Hon Michael Gove", "2018-01-01") == ("12", "matched")
    assert m.match("Suella Fernandes", "2018-01-01") == ("13", "matched")
    assert m.match("Edwrd Argar", "2018-01-01") == ("10", "matched")
    assert m.match("Nobody Atall", "2018-01-01")[1] == "unmatched"


# --------------------------------------------------------------------------------------------- PPS events
def test_quote_check_normalises_and_splits_at_ellipses():
    from hansard_sec.roles.pps_events import _text, quote_found

    page = _text("<p>David Cameron &ndash; GAVIN WILLIAMSON</p><p>He said “I am delighted to be PPS” today.</p>")
    assert quote_found("David Cameron – GAVIN WILLIAMSON", page)
    assert quote_found('…he said "I am delighted to be PPS" …', page)
    assert not quote_found("David Cameron – SAM GYIMAH", page)


def _ev(rows):
    return pd.DataFrame([{"datadotparl_id": m, "status": "matched", "event": e, "date": d, "precision": "day",
                          "source_url": f"u{i}", "name_as_printed": ""} for i, (m, e, d) in enumerate(rows)])


def test_events_to_spells():
    from hansard_sec.roles.pps import cap_end
    from hansard_sec.roles.pps_events import events_to_spells

    sp = events_to_spells(_ev([("1", "appointed", "2018-01-10"), ("1", "resigned", "2018-07-09"),   # closed spell
                               ("2", "resigned", "2018-11-15"),                                     # back-filled
                               ("3", "listed", "2014-07-22"), ("3", "listed", "2015-02-01"),        # extended, capped at GE
                               ("4", "listed", "2012-09-12"), ("4", "listed", "2014-07-22")]),      # gap > cap: two spells
                          PARAMS, cap_end).set_index(["datadotparl_id", "start"])["end"].to_dict()
    assert sp[("1", "2018-01-10")] == "2018-07-09"
    assert sp[("2", "2017-11-15")] == "2018-11-15"          # 12 months back (no PM change or GE in between)
    assert sp[("3", "2014-07-22")] == "2015-05-06"          # day before the 2015 general election
    assert sp[("4", "2012-09-12")] == "2013-09-12" and ("4", "2014-07-22") in sp


def test_rule_ends_cut_by_resignation_or_omitting_list():
    from hansard_sec.roles.pps_events import truncate_rule_ends

    sp = pd.DataFrame([{"datadotparl_id": "1", "start": "2018-01-22", "end": "2019-01-22", "end_rule": True},
                       {"datadotparl_id": "2", "start": "2018-01-22", "end": "2019-01-22", "end_rule": True},
                       {"datadotparl_id": "3", "start": "2018-01-22", "end": "2018-12-31", "end_rule": False}])
    out = truncate_rule_ends(sp, _ev([("1", "resigned", "2018-07-15")]),
                             {"2018-06-28": {"1"}, "2018-09-18": {"1", "3"}}).set_index("datadotparl_id")["end"]
    assert out["1"] == "2018-07-15"      # resignation
    assert out["2"] == "2018-06-27"      # omitted from the June 2018 list
    assert out["3"] == "2018-12-31"      # stated end: untouched


def test_matcher_prefers_main_name_over_alias():
    from hansard_sec.roles.pps import Matcher

    mem = pd.DataFrame({"datadotparl_id": ["20", "21"], "name_display": ["James Berry", "Jake Berry"],
                        "name_wikidata": ["James Berry", "Jake Berry"], "aliases": ["", "James Berry|James Jacob Berry"]})
    house = {"value": {"houseMemberships": [{"house": 1, "startDate": "2010-05-06T00:00:00", "endDate": None}]}}
    m = Matcher(mem, {k: house for k in ["20", "21"]})
    assert m.match("James Berry MP", "2016-09-22") == ("20", "matched")
    assert m.match("Jake Berry", "2016-09-22") == ("21", "matched")


# --------------------------------------------------------------------------------------------- controls
def test_choose_dob():
    from hansard_sec.roles.wiki import choose_dob

    def st(*rows):
        return pd.DataFrame(rows, columns=["dob", "prec", "rank"])
    assert choose_dob(st(("1960-09-15", 11, "NormalRank")))["dob_point"] == "1960-09-15"
    assert choose_dob(st(("1966-01-01", 9, "NormalRank")))["dob_point"] == "1966-07-01"
    assert choose_dob(st(("1988-06-01", 10, "NormalRank"), ("1988-06-17", 11, "NormalRank")))["dob_point"] == "1988-06-17"
    pair = choose_dob(st(("1982-01-01", 9, "NormalRank"), ("1983-01-01", 9, "NormalRank")))
    assert pair["dob_point"] == "1983-01-01" and pair["precision"] == "year_pair"
    assert choose_dob(st(("1950-01-01", 11, "DeprecatedRank"), ("1951-03-02", 11, "NormalRank")))["dob_point"] == "1951-03-02"
    assert choose_dob(st(("1950-01-01", 11, "NormalRank"), ("1951-03-02", 11, "PreferredRank")))["dob_point"] == "1951-03-02"
    assert choose_dob(st()) is None


def test_seat_results_margin_and_three_way(tmp_path):
    import sqlite3

    from hansard_sec.roles.elections import seat_results

    db = tmp_path / "p.db"
    with sqlite3.connect(db) as c:
        c.executescript("""
        create table members (id integer primary key, given_name text, family_name text, mnis_id integer);
        create table constituency_areas (id integer primary key, name text, geographic_code text);
        create table constituency_groups (id integer primary key, name text, constituency_area_id integer);
        create table elections (id integer primary key, polling_on text, is_notional integer, valid_vote_count integer,
                                constituency_group_id integer, general_election_id integer);
        create table candidacies (id integer primary key, is_standing_as_commons_speaker integer, is_notional integer,
                                  result_position integer, is_winning_candidacy integer, vote_count integer,
                                  election_id integer, member_id integer);
        insert into members values (1,'A','B',4001),(2,'C','D',4002);
        insert into constituency_areas values (1,'Seat One','E1'),(2,'Seat Two','E2');
        insert into constituency_groups values (1,'Seat One',1),(2,'Seat Two',2);
        insert into elections values (1,'2015-05-07',0,1000,1,7),(2,'2016-06-30',0,1000,2,null),(3,'2015-05-07',1,1000,1,7);
        insert into candidacies values (1,0,0,1,1,450,1,1),(2,0,0,2,0,350,1,null),(3,0,0,3,0,200,1,null),
                                       (4,0,0,1,1,700,2,2),(5,0,0,2,0,300,2,null),
                                       (6,0,1,1,1,999,3,1);
        """)
    r = seat_results(db, PARAMS, "2010-01-01", "2025-06-24").set_index("datadotparl_id")
    assert len(r) == 2                                                   # notional result dropped
    assert r.loc["4001", "margin_pp"] == 10.0 and r.loc["4001", "third_gap_pp"] == 25.0
    assert not r.loc["4001", "three_way"]                               # 25 > 20 points
    assert r.loc["4002", "margin_pp"] == 40.0 and not r.loc["4002", "is_general"]
    assert pd.isna(r.loc["4002", "third_gap_pp"]) and not r.loc["4002", "three_way"]


def test_age_and_marginality_join_by_date():
    seats = pd.DataFrame([{"datadotparl_id": "1", "polling_on": "2010-05-06", "margin_pp": 3.0, "three_way": True, "is_speaker": False},
                          {"datadotparl_id": "1", "polling_on": "2015-05-07", "margin_pp": 12.5, "three_way": False, "is_speaker": False}])
    rows = [r for mid, b in BIOS.items() for r in parse_biography(mid, b, W)]
    i = RoleIndex(pd.DataFrame(rows), PARAMS, None, {"1": "1970-07-01"}, seats)
    a = i.assign("1", "2014-01-01")
    assert (a["margin_pp"], a["three_way"], a["last_election"]) == (3.0, True, "2010-05-06")
    assert i.assign("1", "2015-06-01")["margin_pp"] == 12.5
    assert 44.49 < i.assign("1", "2015-01-01")["age_years"] < 44.51
    assert i.assign("2", "2015-01-01")["age_years"] is None and i.assign("2", "2015-01-01")["margin_pp"] is None
