from pathlib import Path

from hansard_sec.manifest import sha256, tidy

HEAD = "# Data manifest\n\n| Path | SHA | Script | Commit | Date | Note |\n|---|---|---|---|---|---|\n"


def _row(p: Path, sha: str, note: str) -> str:
    return f"| `{p}` | `{sha}` | s.py | abc1234 | 2026-11-27 | {note} |\n"


def test_tidy_keeps_latest_row_and_checks_hash(tmp_path):
    a, b, gone = tmp_path / "a.bin", tmp_path / "b.bin", tmp_path / "gone.bin"
    a.write_bytes(b"new a")
    b.write_bytes(b"b")
    m = tmp_path / "MANIFEST.md"
    m.write_text(HEAD
                 + _row(b, sha256(b)[:16], "b")
                 + _row(a, "0" * 16, "old a")
                 + _row(gone, "1" * 16, "gone")
                 + _row(a, sha256(a)[:16], "new a"))
    text, rep = tidy(m)
    assert text.startswith(HEAD)
    rows = [ln for ln in text.splitlines() if ln.startswith("| `")]
    assert len(rows) == 3 and "new a" in rows[0] and "old a" not in text   # sorted: a, b, gone
    assert rep["dropped_dupes"] == [str(a)]
    assert sorted(rep["ok"]) == sorted([str(a), str(b)])
    assert rep["missing"] == [str(gone)] and rep["mismatch"] == []
    text2, _ = tidy(m, drop_missing=True)
    assert "gone" not in text2


def test_tidy_reports_mismatch(tmp_path):
    a = tmp_path / "a.bin"
    a.write_bytes(b"x")
    m = tmp_path / "MANIFEST.md"
    m.write_text(HEAD + _row(a, "f" * 16, "stale"))
    _, rep = tidy(m)
    assert rep["mismatch"] == [str(a)]
    _, rep2 = tidy(m, prefix="/elsewhere")
    assert rep2["unchecked"] == [str(a)]
