"""Stage 27_feasibility: keyword matching and the LeadScore pool count."""
import pandas as pd

from hansard_sec.config import load_params
from hansard_sec.feasibility import keyword_pattern, pool_sizes

PAT = keyword_pattern(load_params()["feasibility"]["china_keywords"])


def test_matches_china_terms_with_either_apostrophe():
    for s in ["Trade with China grew.", "the Chinese embassy", "the People’s Republic of China",
              "the People's Republic of China", "Huawei's role in 5G", "in Hong Kong today",
              "President Xi said", "the Tibetans", "Hong Kongers who came here"]:
        assert PAT.search(s), s


def test_ignores_lowercase_china_and_other_peoples_republics():
    for s in ["a set of fine china", "the Democratic People's Republic of Korea", "Chinatown",
              "the Lao People's Democratic Republic", "Indochinese history"]:
        assert not PAT.search(s), s


def test_pool_counts_mps_active_in_all_three_periods():
    active = pd.DataFrame({"a": [1, 1, 1, 0], "b": [1, 1, 1, 1], "c": [0, 1, 1, 1]}).astype(bool)
    pools = pool_sizes(active, 1)
    assert pools.isna().tolist() == [True, False, False, True]
    assert pools.iloc[1] == 2 and pools.iloc[2] == 2


def test_control_topic_lists_match_listed_hyphenated_forms_only():
    tk = load_params()["validation"]["topic_keywords"]
    assert set(tk) == {"russia", "germany", "net_zero"} and all(tk.values())
    pats = {k: keyword_pattern(v) for k, v in tk.items()}
    assert pats["russia"].search("the Russia-Ukraine war") and pats["russia"].search("Crimean Tatars")
    assert pats["germany"].search("German-built tanks") and not pats["germany"].search("Germanic")
    assert pats["net_zero"].search("the net-zero target") and pats["net_zero"].search("decarbonising")
    assert not pats["net_zero"].search("net-zero-aligned")
