"""ParlParse (TheyWorkForYou) daily XML for Commons chamber debates and Westminster Hall.

Files are published as <prefix>YYYY-MM-DD<v>.xml where <v> is a version letter (a, b, c, ...);
the highest letter is the current version, and its root carries latest="yes".
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from lxml import etree

from .people import PeopleIndex


@dataclass(frozen=True)
class DayFile:
    arena: str          # "chamber" | "westminster_hall"
    date: str           # YYYY-MM-DD
    version: str        # highest version letter(s) on the server
    filename: str
    n_versions: int


def _version_key(v: str) -> tuple[int, str]:
    return (len(v), v)    # a < b < ... < z < aa (defensive; only single letters seen so far)


def parse_listing(html: str, prefix: str) -> dict[str, list[str]]:
    """Map date -> list of version letters found in an Apache directory listing."""
    pat = re.compile(rf'href="{re.escape(prefix)}(\d{{4}}-\d{{2}}-\d{{2}})([a-z]+)\.xml"')
    out: dict[str, set[str]] = {}
    for date, v in pat.findall(html):
        out.setdefault(date, set()).add(v)
    return {d: sorted(vs, key=_version_key) for d, vs in out.items()}


def select_latest(listing: dict[str, list[str]], arena: str, prefix: str,
                  start: str, end: str) -> list[DayFile]:
    """One file per sitting date in [start, end] (inclusive): the highest version letter."""
    files = []
    for date in sorted(listing):
        if start <= date <= end:
            vs = listing[date]
            v = vs[-1]
            files.append(DayFile(arena, date, v, f"{prefix}{date}{v}.xml", len(vs)))
    return files


def looks_like_publicwhip(data: bytes) -> bool:
    # Require the root tag itself (an XHTML error page also starts with "<?xml"). Old files carry a
    # ~2.6 KB internal DTD before the root, hence the 16 KB window.
    return b"<publicwhip" in data[:16384]


def _parser() -> etree.XMLParser:
    # Internal DTD entities only (&ndash; etc. are declared in the file); no network, no external entities.
    return etree.XMLParser(resolve_entities="internal", no_network=True, load_dtd=False,
                           huge_tree=True, remove_comments=True)


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("\u00a0", " ")).strip()


def _speech_paragraphs(speech: etree._Element) -> list[str]:
    paras = []
    if speech.text and speech.text.strip():
        paras.append(_clean(speech.text))
    for child in speech:
        if not isinstance(child.tag, str):
            continue
        t = _clean("".join(child.itertext()))   # "" not " ": inline markup must not add spaces
        if t:
            paras.append(t)
        if child.tail and child.tail.strip():
            paras.append(_clean(child.tail))
    return paras


def parse_day(path: Path, day: DayFile, people: PeopleIndex) -> tuple[list[dict], dict]:
    """Parse one day file into speech records (one per <speech>), plus per-file diagnostics.

    No filtering happens here (procedural/no-speaker items, the Speaker in the Chair and
    short contributions are all kept and flagged); filtering belongs to 20_clean.
    """
    root = etree.parse(str(path), _parser()).getroot()
    if root.tag != "publicwhip":
        raise ValueError(f"{path}: root element is <{root.tag}>, expected <publicwhip>")
    diag = {
        "file": day.filename, "arena": day.arena, "date": day.date, "version": day.version,
        "n_versions": day.n_versions,
        "latest_attr": root.get("latest"),
        "scrape_version_attr": root.get("scrapeversion") or root.get("scraperversion"),
        "n_speeches": 0, "id_source": {}, "skipped_tags": {},
    }
    major = minor = None
    records = []
    seq = 0
    for el in root:
        if not isinstance(el.tag, str):
            continue
        if el.tag == "major-heading":
            major, minor = _clean("".join(el.itertext())), None
            continue
        if el.tag == "minor-heading":
            minor = _clean("".join(el.itertext()))
            continue
        if el.tag != "speech":
            diag["skipped_tags"][el.tag] = diag["skipped_tags"].get(el.tag, 0) + 1   # divisions, oral-heading, ...
            continue
        paras = _speech_paragraphs(el)
        person_id, id_source = people.resolve_speaker(el.get("person_id"), el.get("speakerid"))
        diag["id_source"][id_source] = diag["id_source"].get(id_source, 0) + 1
        text = "\n".join(paras)
        records.append({
            "record_id": el.get("id"),
            "arena": day.arena,
            "date": day.date,
            "seq": seq,
            "source": "parlparse",
            "source_file": day.filename,
            "source_version": day.version,
            "source_url": el.get("url") or None,
            "major_heading": major,
            "minor_heading": minor,
            "speaker_name": el.get("speakername"),
            "speaker_label": None,
            "speaker_role": None,
            "person_id": person_id,
            "datadotparl_id": people.datadotparl.get(person_id) if person_id else None,
            "id_source": id_source,
            "speakeroffice": el.get("speakeroffice"),
            "speech_type": el.get("type"),
            "nospeaker": el.get("nospeaker") == "true",
            "colnum": el.get("colnum"),
            "time_raw": el.get("time") or None,
            "text": text,
            "n_paragraphs": len(paras),
            "n_words": len(text.split()),
        })
        seq += 1
    diag["n_speeches"] = len(records)
    return records, diag
