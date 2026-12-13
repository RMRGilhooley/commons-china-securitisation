"""LLM coders: the parts that run without vLLM or a GPU (decision log 2026-12-13)."""
import hashlib
import json
import re

import pytest

from hansard_sec.config import ROOT, load_params
from hansard_sec.validation.llm import (
    ENGINE_KWARGS,
    FIT_LENGTHS,
    FIT_LONG_WORDS,
    FIT_WINDOWS,
    MARKERS,
    TOPIC_NAMES,
    build_prompt,
    check_output,
    engine_kwargs,
    fit_items,
    fit_prompt,
    load_template,
    model_config,
    output_format_text,
    output_schema,
    prompt_files,
    rubric_from_manuscript,
    sha256_file,
    tp_comm,
    verify_weights,
)

VARIANTS = ("main", "paraphrase_1", "paraphrase_2")


def test_panel_follows_the_registered_rules():
    llm = load_params()["validation"]["llm"]
    models = llm["models"]
    assert len(models) == llm["n_models"] == 3
    assert len({m["developer"] for m in models}) == 3          # three different developers
    assert len({m["key"] for m in models}) == 3
    for m in models:
        assert not any(f in m["hf_repo"].lower() for f in llm["families_excluded"])   # no Qwen
        assert len(m["revision"]) == 40                         # pinned commit, not a branch
        assert m["tensor_parallel"] in (1, 2)
    assert llm["decoding"]["temperature"] == 0.0                # greedy
    assert model_config(load_params(), "gemma")["chat_template_kwargs"] == {"enable_thinking": False}
    for m in models:
        assert set(engine_kwargs(m)) <= ENGINE_KWARGS
    mistral = engine_kwargs(model_config(load_params(), "ministral"))
    assert mistral == {"tokenizer_mode": "mistral", "config_format": "mistral", "load_format": "mistral"}
    assert "consolidated.safetensors" in model_config(load_params(), "ministral")["allow_patterns"]


def test_engine_kwargs_rejects_other_settings():
    with pytest.raises(ValueError):
        engine_kwargs({"engine_kwargs": {"temperature": 0.7}})
    assert engine_kwargs({}) == {}


def test_schema_and_output_check():
    assert set(output_schema(True)["properties"]) == {"relevant", "securitisation", "favourability"}
    assert set(output_schema(False)["properties"]) == {"relevant", "securitisation"}   # Net Zero
    assert check_output('{"relevant": true, "securitisation": 4, "favourability": 2}') == \
        (True, {"relevant": True, "securitisation": 4, "favourability": 2})
    assert check_output('{"relevant": false, "securitisation": 1}', favourability=False)[0]
    bad = ['not json', '{"relevant": true, "securitisation": 6, "favourability": 2}',
           '{"relevant": "yes", "securitisation": 3, "favourability": 2}',
           '{"relevant": true, "securitisation": true, "favourability": 2}',
           '{"relevant": true, "securitisation": 3}',
           '{"relevant": true, "securitisation": 3, "favourability": 2, "reason": "x"}', '[1, 2]']
    for b in bad:
        assert check_output(b) == (False, None), b


def test_fit_items_are_seeded_and_cover_lengths():
    a, b = fit_items(1), fit_items(1)
    assert a == b                                               # same seed, same items
    assert fit_items(2) != a
    assert len(a) == len(FIT_WINDOWS) * len(FIT_LENGTHS) + 2
    for it in a:
        assert it["window"] in it["speech"]
        target = FIT_LONG_WORDS if it["id"].endswith("long") else int(it["id"].split("-")[1])
        assert target <= len(it["speech"].split()) < target + 40
    p = fit_prompt(a[0])
    assert "FIT TEST ONLY" in p and a[0]["window"] in p and "Ruritania" in p


def test_sha256_file(tmp_path):
    f = tmp_path / "x.safetensors"
    f.write_bytes(b"abc" * 1000)
    assert sha256_file(f, chunk=7) == hashlib.sha256(b"abc" * 1000).hexdigest()


def test_verify_weights_catches_missing_and_changed_files(tmp_path, monkeypatch):
    from hansard_sec.validation import llm
    for name, data in (("a.safetensors", b"aaa"), ("b.safetensors", b"bbb")):
        (tmp_path / name).write_bytes(data)
    good = {"a.safetensors": hashlib.sha256(b"aaa").hexdigest(), "b.safetensors": hashlib.sha256(b"bbb").hexdigest()}
    monkeypatch.setattr(llm, "published_hashes", lambda cfg: dict(good))
    assert verify_weights({"weights_sha256": None}, tmp_path)["ok"]                 # not pinned yet: Hub only
    assert verify_weights({"weights_sha256": good}, tmp_path)["ok"]
    extra = {**good, "c.safetensors": "0" * 64}                                     # pinned but not downloaded
    res = verify_weights({"weights_sha256": extra}, tmp_path)
    assert not res["ok"] and res["missing"] == ["c.safetensors"]
    assert not verify_weights({"weights_sha256": {**good, "a.safetensors": "0" * 64}}, tmp_path)["ok"]
    monkeypatch.setattr(llm, "published_hashes", lambda cfg: {**good, "b.safetensors": "0" * 64})
    assert not verify_weights({"weights_sha256": None}, tmp_path)["ok"]             # Hub disagrees
    assert not verify_weights({"weights_sha256": None}, tmp_path / "empty")["ok"]   # nothing downloaded


def test_pinned_weight_hashes_are_well_formed():
    llm = load_params()["validation"]["llm"]
    for m in llm["models"]:
        pinned = m.get("weights_sha256")
        assert pinned, f"{m['key']}: weights not pinned"                  # all three pinned since the fit test
        for name, h in pinned.items():
            assert name.endswith(".safetensors") and re.fullmatch(r"[0-9a-f]{64}", h)
    assert set(model_config(load_params(), "ministral")["weights_sha256"]) == {"consolidated.safetensors"}
    assert len(model_config(load_params(), "olmo")["weights_sha256"]) == 14
    assert len(model_config(load_params(), "gemma")["weights_sha256"]) == 2
    mnt = llm["decoding"]["max_new_tokens"]
    assert isinstance(mnt, int) and mnt >= llm["fit_test"]["max_new_tokens"]   # not below what the fit test allowed


def test_schema_is_json_serialisable():
    json.dumps(output_schema(True))


# ---------------------------------------------------------------------------------------------------
# Coding prompts (config/prompts)

def test_main_prompt_quotes_the_rubric_verbatim():
    rubric = rubric_from_manuscript(ROOT)
    assert rubric.startswith("**Relevance.**") and rubric.endswith("for the control topics.")
    assert "\\suptbl" not in rubric and "{#tbl-" not in rubric
    assert rubric in load_template(ROOT, load_params(), "main")


def test_prompt_files_match_pinned_hashes():
    p = load_params()["validation"]["llm"]["prompt"]
    files = prompt_files(load_params())
    assert p["status"] == "frozen"                           # frozen 13 Dec 2026 (decision log)
    assert set(files) == {*VARIANTS, "output_states", "output_net_zero"}
    assert set(p["sha256"]) == set(files.values())          # every file pinned, nothing else
    for name in files.values():
        assert sha256_file(ROOT / p["dir"] / name) == p["sha256"][name], name


def test_templates_have_each_marker_once():
    params = load_params()
    for v in VARIANTS:
        t = load_template(ROOT, params, v)
        for m in MARKERS:
            assert t.count(m) == 1, (v, m)
    for v in ("output_states", "output_net_zero"):
        assert "{{" not in load_template(ROOT, params, v)


def test_paraphrases_keep_the_rubric_terms():
    # every capitalised term inside a sentence of the rubric (places, firms, scale names) is in each paraphrase
    rubric = rubric_from_manuscript(ROOT)
    terms = {re.sub(r"'s?$", "", w) for w in re.findall(r"(?<=[a-z,;] )[A-Z][\w'-]+", rubric)}
    assert {"Huawei", "Xinjiang", "Taiwan", "Salisbury", "Germany", "Net", "Intensity"} <= terms
    params = load_params()
    for v in ("paraphrase_1", "paraphrase_2"):
        t = load_template(ROOT, params, v)
        assert not [w for w in terms if w not in t], v
        for word in ("porcelain", "apprentices", "heat pumps", "transnational repression", "existential"):
            assert word in t, (v, word)


def test_build_prompt_fills_every_marker():
    params = load_params()
    window = "The Government must act on {{WINDOW}} now. Second sentence. Third sentence."
    speech = "Opening words. " + window + " Closing words."
    for topic in TOPIC_NAMES:
        fmt = output_format_text(ROOT, params, topic)
        assert ('"favourability"' in fmt) == (topic != "net_zero")
        for v in VARIANTS:
            p = build_prompt(load_template(ROOT, params, v), fmt, topic, window, speech)
            assert f"Topic: {TOPIC_NAMES[topic]}" in p
            assert speech in p and fmt.strip() in p
            assert p.count("{{") == 2                          # only the literal text inside the speech/window
    with pytest.raises(ValueError):
        build_prompt("{{TOPIC}} {{SPEECH}} {{OUTPUT_FORMAT}}", "x", "china", "w", "s")      # no window
    with pytest.raises(ValueError):
        build_prompt("{{TOPIC}} {{SPEECH}} {{WINDOW}} {{WINDOW}} {{OUTPUT_FORMAT}}", "x", "china", "w", "s")


def test_tp_comm_goes_through_host_memory(monkeypatch):
    monkeypatch.delenv("NCCL_P2P_DISABLE", raising=False)
    assert tp_comm(load_params()) == {"disable_custom_all_reduce": True}
    import os
    assert os.environ["NCCL_P2P_DISABLE"] == "1"
