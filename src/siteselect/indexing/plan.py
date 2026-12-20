"""Offline plans and immutable release records."""
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

from siteselect.ingestion.build import build
from siteselect.ingestion.corpus import KIT, digest, load_release

INDEX = "siteselect-knowledge"
MODEL = "gemini-embedding-2"
DIM = 1536
BATCH = 15
STORE = KIT.parent / "artifacts" / "indexing"
SPEC = {"cloud": "aws", "region": "us-east-1"}


class Blocked(Exception):
    """Only use with sanitized messages."""


def check(condition, message):
    if not condition:
        raise Blocked(message)


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def immutable(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as f:
        temp = Path(f.name)
        json.dump(value, f, ensure_ascii=False, indent=2, sort_keys=True)
    try:
        os.link(temp, path)
    finally:
        temp.unlink()


@dataclass
class Plan:
    manifest: dict
    rows: dict

    @property
    def namespace(self):
        return self.manifest["namespace"]


def plans(kit=KIT):
    sources = load_release(kit)
    version = {s.metadata["document_id"]: s.metadata["version"] for s in sources}
    release = max(version.values(), key=lambda v: tuple(map(int, v.split("."))))
    result = []
    for strategy in ("section", "fixed"):
        corpus = build(sources, strategy)
        m = corpus.manifest
        ns = f"v{release.replace('.', '-')}-{strategy}-{m['fingerprint'][:12]}"
        manifest = dict(index=INDEX, namespace=ns, model=MODEL, dimension=DIM, metric="cosine",
                        serverless=SPEC, versions=version, corpus_hash=m["corpus_hash"],
                        fingerprint=m["fingerprint"], config=m["config"], count=m["count"],
                        format_version=1, document_format="title: {title} | text: {content}")
        signature = digest(manifest)
        rows = {}
        for doc in corpus.documents:
            meta = dict(doc.metadata)
            del meta["spans"]
            # An exact JSON copy preserves empty lists and nested evidence across the flat API.
            meta["metadata_json"] = json.dumps(doc.metadata, ensure_ascii=False, sort_keys=True)
            if not meta["eligible_citations"]:
                del meta["eligible_citations"]
            meta.update(text=doc.page_content, model=MODEL, plan_signature=signature)
            check(len(json.dumps(meta).encode()) < 40000, "Metadata exceeds local size guard")
            rows[doc.id] = meta
        check(len(rows) == m["count"], "Duplicate IDs")
        manifest["records_hash"] = digest(rows)
        result.append(Plan(manifest, rows))
    return result
