"""Build independent, reproducible LangChain and BM25 corpora offline."""
import json
import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter
from rank_bm25 import BM25Okapi

from .corpus import KIT, digest, load_release, require

OUTPUT = KIT.parent / "artifacts" / "ingestion"


@dataclass
class Corpus:
    manifest: dict
    documents: list[Document]
    tokens: list[list[str]]
    bm25: BM25Okapi


def spans(source, start, end):
    result = []
    for s in source.sections:
        left, right = max(s.start, start), min(s.end, end)
        if left >= right:
            continue
        complete = left <= s.body and right == s.end
        result.append({**s.label, "section_start": s.start, "body_start": s.body,
                       "section_end": s.end, "start": left, "end": right,
                       "text": source.text[left:right],
                       "coverage": "full_body" if complete else
                       "heading_only" if right <= s.body else "partial_body"})
    return result


def ranges(source, splitter, size, overlap):
    if splitter is None:
        for section in source.sections:
            yield section.start, section.end
        return
    start = 0
    for part in splitter.split_text(source.text):
        end = start + len(part)
        require(part == source.text[start:end] and (len(part) == size or end == len(source.text)),
                "Incorrect fixed chunk boundary")
        yield start, end
        start = end - overlap
    require(start + overlap == len(source.text), "Incomplete fixed chunk coverage")


def build(sources, strategy, size=700, overlap=100):
    require(strategy in ("section", "fixed"), "Unknown strategy")
    config = {"schema": 1, "strategy": strategy, "tokenizer": "casefold-words-v1"}
    splitter = None
    if strategy == "fixed":
        require(0 <= overlap < size, "Invalid fixed chunk parameters")
        config.update(size=size, overlap=overlap)
        splitter = CharacterTextSplitter(separator="", chunk_size=size, chunk_overlap=overlap,
                                         strip_whitespace=False)
    files = [s.metadata for s in sources]
    corpus_hash = digest(files)
    fingerprint = digest([corpus_hash, config])
    documents = []
    for source in sources:
        meta = source.metadata
        for start, end in ranges(source, splitter, size, overlap):
            text = source.text[start:end]
            mapping = spans(source, start, end)
            uid = f"{strategy}:{meta['document_id']}:v{meta['version']}:{start}-{end}:{fingerprint}"
            metadata = {**meta, "strategy": strategy, "fingerprint": fingerprint,
                        "start": start, "end": end, "length": len(text), "spans": mapping,
                        "eligible_citations": [m["citation"] for m in mapping
                                               if m["coverage"] == "full_body"]}
            if strategy == "section":
                metadata.update(source_label(mapping[0]))
            documents.append(Document(id=uid, page_content=text, metadata=metadata))
    require(len({d.id for d in documents}) == len(documents), "Duplicate chunk IDs")
    tokens = [re.findall(r"\w+", d.page_content.casefold()) for d in documents]
    manifest = {"config": config, "corpus_hash": corpus_hash, "fingerprint": fingerprint,
                "sources": files, "count": len(documents),
                "lengths": [d.metadata["length"] for d in documents]}
    return Corpus(manifest, documents, tokens, BM25Okapi(tokens))


def source_label(span):
    return {k: span[k] for k in ("chunk_id", "section", "section_title", "citation")}


def save(corpus, root=OUTPUT):
    """Publish a complete snapshot once. Never replace a different existing build."""
    manifest = corpus.manifest
    target = Path(root) / manifest["config"]["strategy"] / manifest["fingerprint"]
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"id": d.id, "text": d.page_content, "metadata": d.metadata}
            for d in corpus.documents]
    tokens = [{"id": d.id, "tokens": t} for d, t in zip(corpus.documents, corpus.tokens, strict=True)]
    with TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "snapshot"
        stage.mkdir()
        for name, data in (("manifest", manifest), ("chunks", rows), ("bm25", tokens)):
            (stage / f"{name}.json").write_text(
                json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if target.exists():
            require(all((target / p.name).is_file() and (target / p.name).read_bytes() == p.read_bytes()
                        for p in stage.iterdir()), "Snapshot differs from existing build")
        else:
            stage.rename(target)
    return target
