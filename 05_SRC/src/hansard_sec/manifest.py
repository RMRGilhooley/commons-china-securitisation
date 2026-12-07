"""Register large outputs in 04_Data/MANIFEST.md (path, SHA-256, producer, commit, date)."""
from __future__ import annotations

import datetime as dt
import fcntl
import hashlib
import subprocess
from pathlib import Path

from .config import ROOT


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return "no-git"


def register(path: str | Path, producer: str, note: str = "") -> None:
    path = Path(path)
    row = (
        f"| `{path}` | `{sha256(path)[:16]}` | {producer} | {_commit()} | "
        f"{dt.date.today().isoformat()} | {note} |\n"
    )
    # Exclusive lock: Slurm array tasks may register at the same moment.
    with open(ROOT / "04_Data" / "MANIFEST.md", "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.write(row)
            f.flush()
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


# --- Tidying ---------------------------------------------------------------------------------
# Jobs only append, so a re-run leaves older rows for the same path. tidy() keeps the latest row
# per path (rows are in time order), sorts by path, and checks each SHA-256 prefix against disk.

def _parse_row(line: str) -> tuple[str, str] | None:
    """Return (path, sha16) for a data row, or None for a header/blank line."""
    if not line.startswith("| `"):
        return None
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    return cells[0].strip("`"), cells[1].strip("`")


def tidy(manifest: Path, *, check: bool = True, prefix: str | None = None,
         drop_missing: bool = False) -> tuple[str, dict[str, list[str]]]:
    """Return (tidied text, report). report has keys ok / mismatch / missing / unchecked / dropped_dupes."""
    lines = manifest.read_text().splitlines(keepends=True)
    first = next((i for i, ln in enumerate(lines) if _parse_row(ln) is not None), len(lines))
    header = lines[:first]                      # kept verbatim
    latest: dict[str, str] = {}
    dupes: list[str] = []
    for ln in lines:
        parsed = _parse_row(ln)
        if parsed is None:
            continue
        if parsed[0] in latest:
            dupes.append(parsed[0])
        latest[parsed[0]] = ln if ln.endswith("\n") else ln + "\n"
    report: dict[str, list[str]] = {"ok": [], "mismatch": [], "missing": [], "unchecked": [],
                                    "dropped_dupes": dupes}
    keep: list[str] = []
    for p in sorted(latest):
        row = latest[p]
        if not check or (prefix and not p.startswith(prefix)):
            report["unchecked"].append(p)
        elif not Path(p).exists():
            report["missing"].append(p)
            if drop_missing:
                continue
        elif sha256(Path(p))[:16] != _parse_row(row)[1]:
            report["mismatch"].append(p)
        else:
            report["ok"].append(p)
        keep.append(row)
    return "".join(header) + "".join(keep), report
