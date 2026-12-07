"""Tidy 04_Data/MANIFEST.md: keep the latest row per path, sort by path, check SHA-256 against disk.

Run on SCRTP from the repo root, after a pipeline run (the paths in the manifest are SCRTP paths):
    python 05_SRC/scripts/manifest_tidy.py            # report only, changes nothing
    python 05_SRC/scripts/manifest_tidy.py --write    # rewrite the file (refused if any hash mismatches)
--prefix limits the hash check to paths under one folder (other rows are kept, unchecked).
"""
import argparse
import os
import sys

from hansard_sec.config import ROOT
from hansard_sec.manifest import tidy


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="rewrite MANIFEST.md")
    ap.add_argument("--prefix", default=None, help="check hashes only for paths starting with this")
    ap.add_argument("--no-check", action="store_true", help="skip hashing (de-duplicate only)")
    ap.add_argument("--drop-missing", action="store_true", help="drop rows whose file no longer exists")
    args = ap.parse_args()

    manifest = ROOT / "04_Data" / "MANIFEST.md"
    text, rep = tidy(manifest, check=not args.no_check, prefix=args.prefix,
                     drop_missing=args.drop_missing)
    n_rows = sum(1 for ln in text.splitlines() if ln.startswith("| `"))
    print(f"rows kept: {n_rows}   older duplicate rows removed: {len(rep['dropped_dupes'])}")
    print(f"hash ok: {len(rep['ok'])}   mismatch: {len(rep['mismatch'])}   "
          f"missing file: {len(rep['missing'])}   not checked: {len(rep['unchecked'])}")
    for key in ("mismatch", "missing"):
        for p in rep[key]:
            print(f"  {key.upper()}: {p}")
    if not args.write:
        print("report only; nothing written (add --write to rewrite MANIFEST.md)")
        return
    if rep["mismatch"]:
        sys.exit("refusing to write: some hashes do not match the files on disk")
    tmp = manifest.with_suffix(".md.tmp")
    tmp.write_text(text)
    os.replace(tmp, manifest)
    print(f"written: {manifest}")


if __name__ == "__main__":
    main()
