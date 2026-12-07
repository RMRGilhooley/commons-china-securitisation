"""Stage 25_window: sentence segmentation, sliding windows, 1/K weights."""
import pytest

from hansard_sec.config import load_params
from hansard_sec.windows import SentenceSplitter, window_records, windows_for
from hansard_sec.windows.sentences import merge_unterminated

PARAMS = load_params()
SPLIT = SentenceSplitter(PARAMS["windowing"]["segmenter"])


def sents(text):
    return SPLIT.split(text)[0]


# ---- segmentation ---------------------------------------------------------------------------
@pytest.mark.parametrize("text, n", [
    ("Mr Smith said so. Dr Jones disagreed. St Helens is in Merseyside.", 3),
    ("The figure is 1.5 billion, i.e. a rise of 3.2%. The U.K. and the U.S. agree.", 2),
    ("Will the Minister confirm that No. 10, as reported on p. 12, was consulted? Will he publish it?", 2),
    ("As set out in Cm. 9876 and S.I. 2020/123, the rules apply. They took effect.", 2),
    ("The hon. Gentleman knows that. The right hon. and learned Member agreed.", 2),
    ("See Official Report, 12 May 2015; Vol. 596, c. 123. That was clear.", 2),
    ("He said, “This is unacceptable.” I agree. What about Hong Kong?", 3),
    ("It is vital—absolutely vital—that we act... We will.", 2),
])
def test_segmentation_on_hansard_text(text, n):
    assert len(sents(text)) == n


def test_list_items_stay_in_one_sentence():
    s = sents("There are three points: (a) trade; (b) security; and (c) human rights. Let me take each.")
    assert s == ["There are three points: (a) trade; (b) security; and (c) human rights.", "Let me take each."]


def test_sentences_never_cross_paragraphs():
    assert sents("That this House has considered China\nIt is vital that we act.") == [
        "That this House has considered China", "It is vital that we act."]


def test_merge_unterminated_counts_and_keeps_unterminated_tail():
    assert merge_unterminated(["a;", "b.", "c"]) == (["a; b.", "c"], 1)
    assert merge_unterminated(["Done.”", "Yes)."]) == (["Done.”", "Yes)."], 0)


# ---- windows and weights ----------------------------------------------------------------------
@pytest.mark.parametrize("n, k", [(0, 0), (1, 1), (2, 1), (3, 1), (4, 2), (10, 8)])
def test_window_count_is_max_1_n_minus_2(n, k):
    w = windows_for([f"S{i}." for i in range(n)], 3, 1)
    assert len(w) == k
    if n >= 3:
        assert all(len(x) == 3 for x in w) and w[1:2] == ([["S1.", "S2.", "S3."]] if n >= 4 else [])


def _entry(rid, text, arena="chamber"):
    return {"record_id": rid, "date": "2020-01-01", "arena": arena, "source": "parlparse",
            "person_id": "p/1", "speaker_role": None, "text": text}


def test_weights_are_one_over_k_and_sum_to_one_per_entry():
    long = " ".join(f"Sentence number {i} is about China." for i in range(6))
    rows, diag = window_records([_entry("e1", long), _entry("e2", "One. Two.")], PARAMS, SPLIT)
    e1 = [r for r in rows if r["record_id"] == "e1"]
    assert len(e1) == 4 and all(r["weight"] == 0.25 and r["n_windows"] == 4 for r in e1)
    assert [r["win_idx"] for r in e1] == [0, 1, 2, 3] and e1[0]["window_id"] == "e1#0"
    assert e1[1]["text"].startswith("Sentence number 1") and e1[1]["text"].endswith("number 3 is about China.")
    e2 = [r for r in rows if r["record_id"] == "e2"]
    assert len(e2) == 1 and e2[0]["weight"] == 1.0 and e2[0]["text"] == "One. Two."
    assert diag["total_weight"] == pytest.approx(2.0)
    assert diag["entries_under_window_size"] == {"chamber": 1}


def test_empty_entry_gets_no_window_and_is_reported():
    rows, diag = window_records([_entry("e1", "")], PARAMS, SPLIT)
    assert rows == [] and diag["entries_without_sentences"] == ["e1"]
