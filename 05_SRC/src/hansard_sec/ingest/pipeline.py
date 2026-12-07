"""Stage 10_ingest orchestration.

Step 1  prepare  (run once): snapshot the source indexes so every shard works from the same list.
        raw/ingest_index/people.json                    ParlParse people (ID mapping)
        raw/ingest_index/listing_<arena>.html           ParlParse directory listings
        raw/ingest_index/parlparse_files.csv            chosen file (latest version) per arena-date
        raw/ingest_index/oral_evidence_index.json       Committees API records (in-scope committees)
        raw/ingest_index/wayback_cdx_<sess>_<com>.txt   Internet Archive CDX listings
        raw/ingest_index/wayback_sessions.json          pre-API evidence sessions, pinned snapshots
Step 2  shard k  (array job): year = corpus start year + k.
        raw/parlparse/<dir>/<file>.xml                  downloaded once, never overwritten
        raw/committees/oral_evidence/<id>/document.<html|pdf>
        raw/wayback/<timestamp>/<path>                  archived pages, as captured
        interim/ingest/speeches_<year>.parquet          all arenas, fixed schema (SCHEMA)
        interim/ingest/coverage_<year>.json             per-file / per-session diagnostics
        interim/ingest/raw_files_<year>.csv             path, SHA-256, URL of every raw file used
        interim/ingest/correction_compare_<year>.csv    corrected vs uncorrected, per session
A shard whose parquet exists is skipped (resumable) unless force=True.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import json
import logging
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .. import manifest
from ..config import ROOT
from . import compare, dedup, evidence, parlparse, wayback
from .http import PoliteSession, atomic_write_bytes, check_connectivity
from .people import PeopleIndex

log = logging.getLogger(__name__)
PRODUCER = "05_SRC/scripts/10_ingest.py"

SCHEMA = pa.schema([
    ("record_id", pa.string()), ("arena", pa.string()), ("date", pa.string()), ("seq", pa.int32()),
    ("source", pa.string()), ("source_file", pa.string()), ("source_version", pa.string()),
    ("source_url", pa.string()), ("major_heading", pa.string()), ("minor_heading", pa.string()),
    ("speaker_name", pa.string()), ("speaker_label", pa.string()), ("speaker_role", pa.string()),
    ("person_id", pa.string()), ("datadotparl_id", pa.string()), ("id_source", pa.string()),
    ("speakeroffice", pa.string()), ("speech_type", pa.string()), ("nospeaker", pa.bool_()),
    ("colnum", pa.string()), ("time_raw", pa.string()),
    ("oral_evidence_id", pa.int64()), ("committee_ids", pa.string()), ("committee_names", pa.string()),
    ("other_committee_present", pa.bool_()), ("hc_number", pa.string()), ("q_number", pa.int32()),
    ("online_forum", pa.bool_()), ("source_format", pa.string()),
    ("transcript_status", pa.string()), ("transcript_flag", pa.string()), ("match_status", pa.string()),
    ("text", pa.string()), ("n_paragraphs", pa.int32()), ("n_words", pa.int32()),
])


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
def _dirs(paths: dict) -> dict[str, Path]:
    raw = Path(paths["raw"])
    return {"index": raw / "ingest_index", "parlparse": raw / "parlparse",
            "evidence": raw / "committees" / "oral_evidence", "wayback": raw / "wayback",
            "out": Path(paths["interim"]) / "ingest"}


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_file(p: Path) -> str:
    return manifest.sha256(p)


def n_shards(params: dict) -> int:
    c = params["corpus"]
    return int(c["end"][:4]) - int(c["start"][:4]) + 1


def shard_year(params: dict, k: int) -> int:
    if not 0 <= k < n_shards(params):
        raise ValueError(f"shard {k} out of range 0..{n_shards(params) - 1}")
    return int(params["corpus"]["start"][:4]) + k


def to_table(records: list[dict]) -> pa.Table:
    cols = {f.name: [r.get(f.name) for r in records] for f in SCHEMA}
    return pa.table(cols, schema=SCHEMA)


def _write_parquet(table: pa.Table, path: Path) -> None:
    buf = io.BytesIO()
    pq.write_table(table, buf, compression="zstd")
    atomic_write_bytes(path, buf.getvalue())


def _write_json(obj, path: Path) -> None:
    atomic_write_bytes(path, json.dumps(obj, indent=1, ensure_ascii=False, sort_keys=True).encode("utf-8"))


def _register(path: Path, note: str, sample: bool) -> None:
    if sample:
        log.info("sample run: not registering %s in MANIFEST.md", path)
        return
    manifest.register(path, PRODUCER, note)


# ---------------------------------------------------------------------------------------------
# step 1: prepare
# ---------------------------------------------------------------------------------------------
def prepare(params: dict, paths: dict, *, sample: bool = False, force: bool = False) -> None:
    ing, corpus = params["ingest"], params["corpus"]
    d = _dirs(paths)
    d["index"].mkdir(parents=True, exist_ok=True)
    files_csv = d["index"] / "parlparse_files.csv"
    oe_json = d["index"] / "oral_evidence_index.json"
    people_path = d["index"] / "people.json"
    wb_json = d["index"] / "wayback_sessions.json"
    if not force and all(p.exists() for p in (files_csv, oe_json, people_path, wb_json)):
        log.info("prepare: index already exists in %s (use --force to refresh)", d["index"])
        return

    session = PoliteSession(ing["http"])
    pp, cm = ing["parlparse"], ing["committees"]
    check_connectivity(session, [f"{pp['base_url']}/debates/", f"{cm['api_url']}/Committees/78"])
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")

    # people.json (ID mapping snapshot)
    resp = session.get(pp["people_url"])
    PeopleIndex(json.loads(resp.content))          # validates the structure before saving
    atomic_write_bytes(people_path, resp.content)

    # ParlParse listings -> one file per arena-date (latest version)
    rows = []
    for arena, spec in pp["arenas"].items():
        html = session.get(f"{pp['base_url']}/{spec['dir']}/").text
        atomic_write_bytes(d["index"] / f"listing_{arena}.html", html.encode("utf-8"))
        listing = parlparse.parse_listing(html, spec["prefix"])
        if not listing:
            raise RuntimeError(f"no {spec['prefix']}*.xml files found in the {arena} listing")
        chosen = parlparse.select_latest(listing, arena, spec["prefix"], corpus["start"], corpus["end"])
        if sample:
            chosen = [f for f in chosen if f.date in set(ing["sample"]["dates"])]
        log.info("%s: %d sitting days in range", arena, len(chosen))
        rows += [{"arena": f.arena, "date": f.date, "version": f.version, "filename": f.filename,
                  "n_versions": f.n_versions, "dir": spec["dir"],
                  "url": f"{pp['base_url']}/{spec['dir']}/{f.filename}"} for f in chosen]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()) if rows else ["arena"])
    w.writeheader()
    w.writerows(rows)
    atomic_write_bytes(files_csv, buf.getvalue().encode("utf-8"))

    # Committees API index
    ids = [int(k) for k in cm["committee_ids"]]
    recs = evidence.fetch_index(session, cm["api_url"], ids, int(cm["page_size"]))
    gap = _api_gap(recs, ing["wayback"]["committees"], corpus["start"])   # from the FULL index
    if sample:
        keep = {int(i) for i in ing["sample"]["oral_evidence_ids"]}
        recs = {k: v for k, v in recs.items() if k in keep}
    _write_json({"retrieved_at": now, "committee_ids": ids,
                 "records": [recs[k] for k in sorted(recs)]}, oe_json)

    # Internet Archive: evidence before the API's coverage
    n_wb = _prepare_wayback(params, d, gap, now, sample=sample)

    for p, note in ((people_path, f"ParlParse people.json snapshot {now}"),
                    (files_csv, f"ParlParse file index ({len(rows)} files) {now}"),
                    (oe_json, f"Committees API oral evidence index ({len(recs)} records) {now}"),
                    (wb_json, f"Internet Archive evidence sessions ({n_wb}) {now}")):
        _register(p, note, sample)
    log.info("prepare done (%d HTTP requests to Parliament sources)", session.n_requests)


def _api_gap(recs: dict[int, dict], wb_committees: dict, start: str) -> dict[str, tuple[str, str, set]]:
    """Per archive committee folder: (corpus start, first date with an API transcript, API dates)."""
    gap = {}
    for com, cids in wb_committees.items():
        dates = {evidence.api_date(r) for r in recs.values()
                 if r.get("document") and set(r.get("_queried_committee_ids", [])) & set(cids)}
        dates.discard(None)
        if not dates:
            raise RuntimeError(f"no API transcripts for {com}; cannot place the archive gap")
        gap[com] = (start, min(dates), dates)
    return gap


def _prepare_wayback(params: dict, d: dict[str, Path], gap: dict, now: str, *, sample: bool) -> int:
    ing = params["ingest"]
    spec = ing["wayback"]
    session = PoliteSession({**ing["http"], "delay_s": spec["delay_s"]})
    check_connectivity(session, [spec["cdx_url"] + "?url=example.com&limit=1"])
    caps: dict[str, tuple[str, str]] = {}
    for sess in spec["sessions"]:
        for com in spec["committees"]:
            text = wayback.cdx_lines(session, spec, sess, com)
            atomic_write_bytes(d["index"] / f"wayback_cdx_{sess}_{com}.txt", text.encode("utf-8"))
            caps.update(wayback.parse_cdx(text))
    cands = wayback.candidates_from_cdx(caps)
    if sample:
        hc = {c: set(v) for c, v in ing["sample"]["wayback_hc"].items()}
        cands = {k: [c for c in v if c["hc"] in hc.get(c["committee"], set())] for k, v in cands.items()}
    log.info("archive candidates: %s", {k: len(v) for k, v in cands.items()})
    described = wayback.describe_candidates(session, spec, caps, cands)
    committee_ids = {com: cids[0] for com, cids in spec["committees"].items()}
    sessions = wayback.select_sessions(described, committee_ids, gap)
    for s in sessions:                                   # pin every page to its captured snapshot
        for v in s["candidates"]:
            v["snapshots"] = [{"path": p, "url": caps[p][0], "ts": caps[p][1]} for p in v["pages"]]
    _write_json({"retrieved_at": now, "gap": {c: [g[0], g[1]] for c, g in gap.items()},
                 "n_candidates": {k: len(v) for k, v in cands.items()}, "sessions": sessions},
                d["index"] / "wayback_sessions.json")
    log.info("archive: %d sessions in the gap (%d requests to web.archive.org)", len(sessions), session.n_requests)
    return len(sessions)


# ---------------------------------------------------------------------------------------------
# step 2: one shard (= one calendar year)
# ---------------------------------------------------------------------------------------------
def _load_index(d: dict[str, Path]) -> tuple[list[dict], list[dict], list[dict], Path]:
    files_csv = d["index"] / "parlparse_files.csv"
    oe_json = d["index"] / "oral_evidence_index.json"
    wb_json = d["index"] / "wayback_sessions.json"
    people_path = d["index"] / "people.json"
    for p in (files_csv, oe_json, wb_json, people_path):
        if not p.exists():
            raise FileNotFoundError(f"{p} missing: run `10_ingest.py --step prepare` first")
    with open(files_csv, newline="", encoding="utf-8") as f:
        files = list(csv.DictReader(f))
    with open(oe_json, encoding="utf-8") as f:
        oe = json.load(f)["records"]
    with open(wb_json, encoding="utf-8") as f:
        wb = json.load(f)["sessions"]
    return files, oe, wb, people_path


def _wb_raw_path(d: dict[str, Path], snap: dict) -> Path:
    return d["wayback"] / snap["ts"] / snap["path"].lstrip("/")


def _wb_blobs(d: dict[str, Path], session: PoliteSession, spec: dict, version: dict,
              raw_rows: list[dict]) -> list[bytes] | None:
    """Download (once) and return the bytes of every pinned page of one archived version."""
    blobs = []
    for snap in version["snapshots"]:
        path = _wb_raw_path(d, snap)
        url = wayback.snapshot_url(spec, snap["ts"], snap["url"])
        if not path.exists():
            if not getattr(session, "connectivity_ok", False):   # only when a download is needed
                check_connectivity(session, [spec["cdx_url"] + "?url=example.com&limit=1"])
                session.connectivity_ok = True
            resp = session.get(url, allow_404=True)
            if resp is None:
                log.warning("archive snapshot missing: %s", url)
                return None
            data = resp.content
            if snap["path"].endswith(".pdf") and not data.startswith(b"%PDF"):
                raise ValueError(f"{url}: expected a PDF, got {data[:20]!r}")
            atomic_write_bytes(path, data)
        data = path.read_bytes()
        raw_rows.append({"path": str(path), "sha256": _sha256_bytes(data), "url": url})
        blobs.append(data)
    return blobs


def _wb_parse(d, session, spec, s, version, people, in_scope, cnames, raw_rows, prefix_suffix=""):
    """Download and parse one archived version of session `s`. Returns (records, diag, info);
    records is None if the version cannot be obtained or the session is not found in it."""
    blobs = _wb_blobs(d, session, spec, version, raw_rows)
    if blobs is None:
        return None, None, {}
    parsed = wayback.parse_candidate(version, blobs, s["date"])
    if parsed is None:
        log.info("archive session %s: not in this %s (e.g. a report printing written evidence only)", s["key"], version["kind"])
        return None, None, {}
    paras, info = parsed
    cid = s["committee_id"]
    rec = {"id": 0, "committees": [{"id": cid, "name": cnames.get(cid, s["committee"])}], "witnesses": []}
    first = version["snapshots"][0]
    status = info["transcript_status"] if info["transcript_status"] != "unknown" else version["status"]
    flag = info.get("transcript_flag") or (None if version.get("complete", True) else "incomplete_pages")
    meta = {"record_prefix": s["key"] + prefix_suffix, "source": "wayback",
            "source_file": " ".join(sn["path"] for sn in version["snapshots"]),
            "source_url": wayback.snapshot_url(spec, first["ts"], first["url"]),
            "oral_evidence_id": None, "date": s["date"], "transcript_status": status, "transcript_flag": flag,
            "major_heading": info.get("title") or version.get("title"), "hc_number": f"HC {version.get('hc')}",
            "other_committee_present": bool(s.get("caec"))}
    fmt = "pdf" if version["kind"] == "report" else "html"
    recs, diag = evidence.parse_session(paras, rec, fmt, people, in_scope, "", meta=meta)
    diag["inventory_date_mismatch"] = diag["date"] != s["date"]
    if diag["inventory_date_mismatch"]:
        log.warning("archive session %s: transcript date %s differs from inventory date", s["key"], diag["date"])
    return recs, diag, info


def run_shard(params: dict, paths: dict, k: int, *, sample: bool = False, force: bool = False) -> Path | None:
    year = shard_year(params, k)
    ing, corpus = params["ingest"], params["corpus"]
    d = _dirs(paths)
    out_parquet = d["out"] / f"speeches_{year}.parquet"
    if out_parquet.exists() and not force:
        log.info("shard %d (%d): %s exists, skipping", k, year, out_parquet)
        return out_parquet

    files, oe_records, wb_sessions, people_path = _load_index(d)
    files = [f for f in files if f["date"][:4] == str(year)]
    oe_records = [r for r in oe_records if (evidence.api_date(r) or "")[:4] == str(year)]
    wb_sessions = [s for s in wb_sessions if s["date"][:4] == str(year)]
    if not files and not oe_records and not wb_sessions and not sample:
        log.warning("shard %d (%d): nothing in the index for this year", k, year)

    people = PeopleIndex.from_file(people_path, ROOT / ing["parlparse"]["datadotparl_supplement"])
    session = PoliteSession(ing["http"])
    cm = ing["committees"]
    in_scope = {int(c) for c in cm["committee_ids"]}
    # Only touch the network if something still has to be downloaded, so that a re-parse of
    # already-downloaded raw files (--force) also works on a node without internet access.
    missing = [f for f in files if not (d["parlparse"] / f["dir"] / f["filename"]).exists()]
    for rec in oe_records:
        fmt = evidence.choose_document(rec)[0]
        if fmt and not (d["evidence"] / str(rec["id"]) / f"document.{fmt}").exists():
            missing.append(rec)
    if missing:
        log.info("shard %d (%d): %d raw files to download", k, year, len(missing))
        check_connectivity(session, [f"{ing['parlparse']['base_url']}/debates/", f"{cm['api_url']}/Committees/78"])
    spec = ing["wayback"]
    wb_session = PoliteSession({**ing["http"], "delay_s": spec["delay_s"]})   # connectivity checked lazily

    records: list[dict] = []
    raw_rows: list[dict] = []
    compare_rows: list[dict] = []
    ev_sessions: list[dict] = []     # every evidence session (API and archive), deduplicated before writing
    cov = {"shard": k, "year": year, "parlparse_files": [], "oral_evidence": [], "wayback": [],
           "corpus_start": corpus["start"], "corpus_end": corpus["end"]}

    # ---- chamber + Westminster Hall -----------------------------------------------------
    for f in files:
        path = d["parlparse"] / f["dir"] / f["filename"]
        if not path.exists():
            data = session.get(f["url"]).content
            if not parlparse.looks_like_publicwhip(data):
                raise ValueError(f"{f['url']} is not ParlParse XML (first bytes {data[:80]!r})")
            atomic_write_bytes(path, data)
        day = parlparse.DayFile(f["arena"], f["date"], f["version"], f["filename"], int(f["n_versions"]))
        recs, diag = parlparse.parse_day(path, day, people)
        if diag["latest_attr"] != "yes":
            log.warning("%s: highest version but latest=%r", f["filename"], diag["latest_attr"])
        records += recs
        cov["parlparse_files"].append(diag)
        raw_rows.append({"path": str(path), "sha256": _sha256_file(path), "url": f["url"]})

    # ---- committee oral evidence --------------------------------------------------------
    for rec in sorted(oe_records, key=lambda r: int(r["id"])):
        oe_id = int(rec["id"])
        fmt, kind, reason = evidence.choose_document(rec)
        entry = {"oral_evidence_id": oe_id, "api_date": evidence.api_date(rec), "status": reason}
        if fmt is None:
            cov["oral_evidence"].append(entry)
            continue
        path = d["evidence"] / str(oe_id) / f"document.{fmt}"
        url = f"{cm['api_url']}/OralEvidence/{oe_id}/Document/{kind}"
        if not path.exists():
            data = evidence.download_document(session, cm["api_url"], oe_id, kind)
            if fmt == "pdf" and not data.startswith(b"%PDF"):
                raise ValueError(f"oral evidence {oe_id}: expected a PDF, got {data[:20]!r}")
            atomic_write_bytes(path, data)
        data = path.read_bytes()
        paras = (evidence.html_paragraphs(data) if fmt == "html"
                 else evidence.lines_to_paragraphs(evidence.pdf_lines(data)))
        recs, diag = evidence.parse_session(paras, rec, fmt, people, in_scope, cm["api_url"])
        entry.update(diag)
        if diag["date"] is None or not (corpus["start"] <= diag["date"] <= corpus["end"]):
            entry["status"] = "outside_corpus_dates"
            recs = []
        elif diag["no_turns_found"]:
            entry["status"] = "no_turns_found"
            log.warning("oral evidence %d: no speaker turns found", oe_id)
        cov["oral_evidence"].append(entry)
        ev_sessions.append({"id": oe_id, "source": "api", "rank": -1, "complete": True,
                            "records": recs, "entry": entry})
        raw_rows.append({"path": str(path), "sha256": _sha256_bytes(data), "url": url})

    # ---- committee oral evidence before the API era (Internet Archive) -------------------
    cnames = {int(c): n for c, n in cm["committee_ids"].items()}
    min_cov, end_tol = float(spec["completeness_min"]), int(spec["compare_q_end_tolerance"])
    for s in wb_sessions:
        entry = {"key": s["key"], "committee": s["committee"], "date": s["date"], "status": "ok",
                 "versions": s["versions"]}
        # Parse versions best-first; stop once a complete version is in hand and either a
        # comparable version of the other correction status has been found or none remains.
        parsed: list[tuple[dict, list | None, tuple | None]] = []
        extra: list[tuple[dict, dict]] = []
        for j, v in enumerate(s["candidates"]):
            recs, diag, info = _wb_parse(d, wb_session, spec, s, v, people, in_scope, cnames, raw_rows,
                                         prefix_suffix=f".v{j}")
            rng = info.get("q_range")
            if recs and v["kind"] == "report":           # a report declares no range: use what it holds
                rng = wayback.observed_qrange(recs)
            parsed.append((v, recs, rng))
            extra.append((diag or {}, info))
            use, alt = wayback.choose_versions(parsed, min_cov, end_tol)
            if use is not None and wayback.is_complete(parsed[use][1], parsed[use][2], min_cov):
                other = "uncorrected" if parsed[use][0]["status"] == "corrected" else "corrected"
                if alt is not None or not any(c["status"] == other for c in s["candidates"][j + 1:]):
                    break
        use, alt = wayback.choose_versions(parsed, min_cov, end_tol)
        if use is None:
            entry["status"] = "no_usable_version"
            cov["wayback"].append(entry)
            continue
        v, recs, rng = parsed[use]
        diag, info = extra[use]
        complete = wayback.is_complete(recs, rng, min_cov)
        entry["question_coverage"] = wayback.question_coverage(recs, rng)
        entry["versions_parsed"] = [{"version": f"{p[0]['kind']}:{p[0].get('dir', p[0].get('yymmdd', ''))}",
                                     "status": p[0]["status"], "q_range": p[2],
                                     "question_coverage": wayback.question_coverage(p[1], p[2]) if p[1] else None}
                                    for p in parsed]
        for r in recs:                                   # stable ids for the version actually used
            r["record_id"] = f"{s['key']}.{r['seq']}"
            if not complete:
                r["transcript_flag"] = ";".join(x for x in (r["transcript_flag"], "incomplete_questions") if x)
        entry.update(diag)
        entry.update(used=f"{v['kind']}:{v.get('hc')}:{v.get('dir', v.get('yymmdd', ''))}",
                     q_range=rng, complete=complete, n_versions_parsed=len(parsed))
        if diag.get("no_turns_found"):
            entry["status"] = "no_turns_found"
            log.warning("archive session %s: no speaker turns found", s["key"])
        ev_sessions.append({"id": s["key"], "source": "wayback", "rank": wayback.RANK[v["kind"]],
                            "complete": complete, "records": recs, "entry": entry})
        if alt is not None:
            ci, ui = (use, alt) if v["status"] == "corrected" else (alt, use)
            compare_rows.append({"key": s["key"], "committee": s["committee"], "date": s["date"],
                                 "q_first": rng[0] if rng else None, "q_last": rng[1] if rng else None,
                                 "corrected_source": parsed[ci][0]["kind"],
                                 "uncorrected_source": parsed[ui][0]["kind"],
                                 "corrected_flag": extra[ci][1].get("transcript_flag"),
                                 **compare.compare_versions(parsed[ci][1], parsed[ui][1])})
            entry["compared"] = True
        cov["wayback"].append(entry)

    # ---- one copy per evidence session (joint sessions, split copies, API/archive overlap) --
    kept, dropped = dedup.dedupe(ev_sessions)
    dropped_ids = set()
    for dup, best in dropped:
        dup["entry"]["status"] = "duplicate"
        dup["entry"]["duplicate_of"] = best["id"]
        dropped_ids.add(dup["id"])
        log.info("evidence session %s is a copy of %s: dropped", dup["id"], best["id"])
    for s in kept:
        records += s["records"]
    compare_rows = [r for r in compare_rows if r["key"] not in dropped_ids]
    cov["n_duplicate_sessions_dropped"] = len(dropped)

    # ---- write ---------------------------------------------------------------------------
    records = [r for r in records if r["date"] and corpus["start"] <= r["date"] <= corpus["end"]]
    cov["n_records"] = len(records)
    # Every identified speaker must carry the Members API id (roles, age and seat join on it).
    no_ddp = sorted({r["person_id"] for r in records if r["person_id"] and not r["datadotparl_id"]})
    cov["persons_without_datadotparl"] = no_ddp
    if no_ddp:
        log.warning("shard %d (%d): %d people without a Members API id (add them to %s): %s", k, year,
                    len(no_ddp), ing["parlparse"]["datadotparl_supplement"], no_ddp)
    cov["n_records_by_arena"] = {}
    for r in records:
        cov["n_records_by_arena"][r["arena"]] = cov["n_records_by_arena"].get(r["arena"], 0) + 1
    cov["n_http_requests"] = session.n_requests + wb_session.n_requests

    cov_path = d["out"] / f"coverage_{year}.json"
    raw_csv = d["out"] / f"raw_files_{year}.csv"
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=["path", "sha256", "url"])
    w.writeheader()
    w.writerows(raw_rows)
    atomic_write_bytes(raw_csv, buf.getvalue().encode("utf-8"))
    cmp_csv = d["out"] / f"correction_compare_{year}.csv"
    if not compare_rows and cmp_csv.exists():
        cmp_csv.unlink()                                 # never leave a stale comparison behind
    if compare_rows:
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(compare_rows[0].keys()))
        w.writeheader()
        w.writerows(compare_rows)
        atomic_write_bytes(cmp_csv, buf.getvalue().encode("utf-8"))
        _register(cmp_csv, f"corrected vs uncorrected evidence, {year} ({len(compare_rows)} sessions)", sample)
    _write_json(cov, cov_path)
    _write_parquet(to_table(records), out_parquet)      # written last: its existence marks the shard done

    _register(raw_csv, f"raw file checksums, {year} ({len(raw_rows)} files)", sample)
    _register(out_parquet, f"speeches {year}: {cov['n_records_by_arena']}", sample)
    log.info("shard %d (%d): %d records %s, %d HTTP requests (%d of them to web.archive.org)", k, year,
             len(records), cov["n_records_by_arena"], cov["n_http_requests"], wb_session.n_requests)
    return out_parquet
