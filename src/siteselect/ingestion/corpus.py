"""Load only the registered fictional release, verifying both source representations."""
import csv
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

KIT = Path(__file__).resolve().parents[3] / "starter_kit"
REGISTER = "document_id title version release_date document_type owner status file section_count".split()
FIELDS = "chunk_id document_id title version section section_title status release_date source_file citation text".split()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def clean(text):
    """Normalize line ends and edge whitespace without rewriting policy language."""
    return "\n".join(line.rstrip(" \t") for line in text.replace("\r\n", "\n")
                     .replace("\r", "\n").split("\n")).strip("\n")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    require(path.is_file() and not path.is_symlink(), "Missing or unsafe input file")
    return path.read_bytes().decode("utf-8-sig")


def validate_fields(record, fields):
    require(isinstance(record, dict) and set(record) == set(fields)
            and all(isinstance(v, str) and v.strip() for v in record.values()),
            "Missing, blank or unexpected metadata")


@dataclass(frozen=True)
class Section:
    label: dict
    start: int
    body: int
    end: int


@dataclass(frozen=True)
class Source:
    metadata: dict
    text: str
    sections: tuple[Section, ...]


def verify_source(folder, row, records):
    key, version, name = row["document_id"], row["version"], row["file"]
    require(re.fullmatch(r"DEMO-(?:SOP|GUI|FAQ)-\d{2}", key)
            and re.fullmatch(re.escape(key) + r"_[A-Za-z0-9_]+\.txt", name),
            "Invalid document ID or filename")
    require(row["status"] == "released" and re.fullmatch(r"\d+\.\d+", version),
            "Expected one released version per document")
    require(date.fromisoformat(row["release_date"]).isoformat() == row["release_date"],
            "Invalid release date")
    require(len(records) == int(row["section_count"]) > 0, "Incorrect section count")
    text = clean(read(folder / name))
    header = ("FICTIONAL TRAINING DATA — NOT OFFICIAL COMPANY POLICY\n"
              f"{key} | {row['title']} | v{version} | Released {row['release_date']}\n"
              f"Type: {row['document_type']} | Owner: {row['owner']} (fictional role)")
    require(text.startswith(header + "\n\n"), "Source header disagrees with register")
    sections = []
    cursor = len(header)
    for n, record in enumerate(sorted(records, key=lambda s: int(s["section"])), 1):
        citation = f"[{key} v{version} §{n}]"
        require(all(record[k] == row[k] for k in ("title", "version", "status", "release_date"))
                and record["source_file"] == name and record["section"] == str(n)
                and record["citation"] == citation and record["chunk_id"] == f"{key}-S{n}",
                "Section identity, citation or release mismatch")
        section = clean(record["text"])
        prefix = f"{citation} {row['title']} — {record['section_title']}\nFICTIONAL TRAINING DATA.\n"
        require(section.startswith(prefix) and section[len(prefix):].strip(), "Missing heading or body")
        require(text.startswith("\n\n" + section, cursor), "Section differs from original TXT")
        start = cursor + 2
        cursor = start + len(section)
        label = {k: record[k] for k in ("chunk_id", "section", "section_title", "citation")}
        sections.append(Section(label, start, start + len(prefix), cursor))
    require(cursor == len(text), "Unregistered source content")
    metadata = {k: v for k, v in row.items() if k != "file"}
    metadata.update(source_file=name, source_hash=digest(text))
    return Source(metadata, text, tuple(sections))


def load_release(kit=KIT):
    folder = kit / "knowledge_corpus"
    require(folder.is_dir() and not folder.is_symlink(), "Invalid knowledge folder")
    reader = csv.DictReader(read(kit / "document_register.csv").splitlines())
    require(reader.fieldnames == REGISTER, "Unexpected register schema")
    rows = list(reader)
    for row in rows:
        validate_fields(row, REGISTER)
    ids = {row["document_id"] for row in rows}
    require(len(ids) == len(rows) == 15, "Expected 15 unique registered documents")
    require({p.name for p in folder.glob("*.txt")} == {r["file"] for r in rows},
            "Knowledge files differ from register")
    data = json.loads(read(kit / "corpus_sections.json"))
    require(isinstance(data, dict) and isinstance(data.get("sections"), list)
            and len(data["sections"]) == 45, "Expected 45 labeled sections")
    grouped = {key: [] for key in ids}
    seen = set()
    for record in data["sections"]:
        validate_fields(record, FIELDS)
        require(record["document_id"] in ids and record["chunk_id"] not in seen,
                "Duplicate or unregistered section")
        seen.add(record["chunk_id"])
        grouped[record["document_id"]].append(record)
    return [verify_source(folder, row, grouped[row["document_id"]])
            for row in sorted(rows, key=lambda r: r["document_id"])]
