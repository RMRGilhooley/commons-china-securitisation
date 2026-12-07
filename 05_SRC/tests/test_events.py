"""Pre-registered event list: format checks."""
import pytest

from hansard_sec.config import load_params
from hansard_sec.timeseries.events import COLUMNS, load_events

PARAMS = load_params()
HEADER = ",".join(COLUMNS) + "\n"


def _write(tmp_path, rows):
    f = tmp_path / "events.csv"
    f.write_text(HEADER + "".join(r + "\n" for r in rows))
    return f


def test_valid_list_is_sorted_by_date(tmp_path):
    f = _write(tmp_path, ["2016-01-02,Second,parliament,+,0,Source B",
                          "2015-01-02,First,uk_executive,-,+,Source A"])
    ev = load_events(PARAMS, f)
    assert ev["event"].tolist() == ["First", "Second"]


def test_empty_template_is_valid(tmp_path):
    assert len(load_events(PARAMS, _write(tmp_path, []))) == 0


def test_every_problem_is_reported(tmp_path):
    f = _write(tmp_path, ["2009-01-01,Too early,chinese_state,+,0,S",
                          "2015-1-2,Bad date,other,up,0,"])
    with pytest.raises(ValueError) as e:
        load_events(PARAMS, f)
    msg = str(e.value)
    for part in ("outside", "YYYY-MM-DD", "origin must be", "expected_zB", "source is empty"):
        assert part in msg


def test_day_first_dates_and_optional_columns(tmp_path):
    f = tmp_path / "events.csv"
    f.write_text(HEADER.strip() + ",url,rationale\n"
                 "09/11/2010,UK date,uk_executive,-,+,S,https://x,why\n"
                 "2015-01-02,ISO date,parliament,0,0,S,,\n")
    ev = load_events(PARAMS, f)
    assert ev["date"].tolist() == ["2010-11-09", "2015-01-02"]      # 09/11 is 9 November, not 11 September
    bad = tmp_path / "bad.csv"
    bad.write_text(HEADER.strip() + ",url,rationale\n31/02/2015,No such day,parliament,0,0,S,,\n")
    with pytest.raises(ValueError, match="DD/MM/YYYY"):
        load_events(PARAMS, bad)
    wrong = tmp_path / "wrong.csv"
    wrong.write_text(HEADER.strip() + ",rationale\n")               # optional columns must keep their order
    with pytest.raises(ValueError, match="columns must be"):
        load_events(PARAMS, wrong)


def test_repo_template_has_the_right_columns():
    load_events(PARAMS)   # config/events.csv, however many rows the author has added
