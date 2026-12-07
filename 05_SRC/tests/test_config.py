from hansard_sec.config import load_params, load_paths


def test_params_load_and_key_values():
    p = load_params()
    assert p["windowing"]["sentences"] == 3
    assert p["leadscore"]["splits_R"] == 50
    assert p["timeseries"]["bai_perron"]["m_max"] == 4


def test_paths_local_profile():
    paths = load_paths("local")
    assert paths["profile"] == "local"
    assert "derived" in paths
