"""Release-bound BM25, semantic search and reciprocal rank fusion."""
import json
import math
import re
from dataclasses import dataclass, field
from time import perf_counter

from rank_bm25 import BM25Okapi

from siteselect.indexing.plan import Blocked, check
from siteselect.ingestion.build import OUTPUT


@dataclass(frozen=True)
class Options:
    strategy: str = "section"
    mode: str = "hybrid"
    top_k: int = 5
    depth: int = 10
    rerank: bool = False

    def __post_init__(self):
        check(self.strategy in ("section", "fixed"), "Unknown strategy")
        check(self.mode in ("keyword", "semantic", "hybrid"), "Unknown retrieval mode")
        check(1 <= self.top_k <= self.depth <= 45, "Require 1 <= top_k <= depth <= 45")


@dataclass
class Hit:
    uid: str
    metadata: dict
    ranks: dict = field(default_factory=dict)
    scores: dict = field(default_factory=dict)


@dataclass
class Trace:
    namespace: str
    options: Options
    candidates: list[Hit]
    results: list[Hit]
    timings_ms: dict
    rerank_status: str


def tokens(text):
    return re.findall(r"\w+", text.casefold())


def labels(text):
    text = re.sub("[‐‑‒–—−]", "-", text.casefold())
    terms = re.findall(r"\bdemo-(?:sop|gui|faq)-\d{2}(?:-s\d+)?\b", text) + [
        "§" + n for n in re.findall(r"(?:§|\bsection\s+)\s*(\d+)\b", text)]

    for doc, section in re.findall(
            r"\b(demo-(?:sop|gui|faq)-\d{2})(?:\s+v\d+\.\d+)?\s*(?:§|section\s+|[ -]s)\s*(\d+)\b", text):
        terms.append(f"{doc}§{section}")
    return terms


def ordered(pairs, depth):
    best = {}
    for uid, score in pairs:
        check(math.isfinite(score), "Non-finite score")
        best[uid] = max(best.get(uid, score), score)
    return sorted(best.items(), key=lambda pair: (-pair[1], pair[0]))[:depth]


def fuse(rows, lists, hybrid):
    hits = {}
    for method, pairs in lists.items():
        for rank, (uid, score) in enumerate(pairs, 1):
            hit = hits.setdefault(uid, Hit(uid, rows[uid]))
            hit.ranks[method] = rank
            hit.scores[method] = score
    if not hybrid:
        return list(hits.values())
    for hit in hits.values():
        hit.scores["rrf"] = sum(1 / (60 + r) for r in hit.ranks.values())
    return sorted(hits.values(), key=lambda h: (-h.scores["rrf"], h.uid))


class Retriever:
    def __init__(self, plan, options, provider=None, snapshots=OUTPUT):
        self.plan, self.options, self.provider = plan, options, provider
        m = plan.manifest
        check(options.strategy == m["config"]["strategy"], "Strategy mismatch")
        self.ids = list(plan.rows)
        check(all(row["status"] == "released" and row["fingerprint"] == m["fingerprint"]
                  and row["version"] == m["versions"][row["document_id"]]
                  for row in plan.rows.values()), "Stale release")
        if options.mode == "semantic":
            return
        folder = snapshots / options.strategy / m["fingerprint"]
        check((folder / "bm25.json").is_file(), "Missing snapshot. Run ingestion --write")
        saved = json.loads((folder / "manifest.json").read_text())
        check(all(saved[k] == m[k] for k in ("fingerprint", "corpus_hash", "config", "count")),
              "Stale BM25 manifest")
        data = json.loads((folder / "bm25.json").read_text())
        check([r["id"] for r in data] == self.ids, "BM25 ID mismatch")
        corpus = []
        for record in data:
            row = plan.rows[record["id"]]
            check(record["tokens"] == tokens(row["text"]), "Stale BM25 text")
            # Add atomic labels without altering the persisted word corpus.
            extra = {row["document_id"].casefold()}
            for span in json.loads(row["metadata_json"])["spans"]:
                if span["coverage"] != "heading_only":
                    extra.update((span["chunk_id"].casefold(), "§" + span["section"]))
                if span["coverage"] == "full_body":
                    extra.add(row["document_id"].casefold() + "§" + span["section"])
            corpus.append(record["tokens"] + sorted(extra))
        self.bm25 = BM25Okapi(corpus)

    def keyword(self, question):
        terms = tokens(question) + labels(question)
        scores = self.bm25.get_scores(terms)
        return [(uid, float(score)) for uid, score in zip(self.ids, scores) if score > 0]

    def search(self, question, vector=None):
        start = perf_counter()
        question = question.strip()
        opts = self.options
        times, lists = {}, {}

        def timed(name, call):
            then = perf_counter()
            try:
                return call()
            finally:
                times[name] = (perf_counter() - then) * 1000

        if question and opts.mode != "semantic":
            lists["bm25"] = timed("bm25", lambda: ordered(self.keyword(question), opts.depth))
        if question and opts.mode != "keyword":
            check(self.provider is not None, "Semantic retrieval requires an approved provider")
            if vector is None:
                vector = timed("embedding", lambda: self.provider.embed([question])[0])
            pairs = timed("semantic", lambda: self.provider.search(self.plan, vector, opts.depth))
            check(all(uid in self.plan.rows for uid, _ in pairs), "Foreign semantic result")
            lists["semantic"] = ordered(pairs, opts.depth)
        candidates = timed("merge", lambda: fuse(self.plan.rows, lists, opts.mode == "hybrid"))
        results = candidates[:opts.top_k]
        status = "off" if not opts.rerank else "no candidates"
        if opts.rerank and candidates:
            try:
                check(self.provider is not None, "No reranking provider")
                scores = timed("rerank", lambda: self.provider.rerank(
                    question, [h.metadata["text"] for h in candidates]))
                check(len(scores) == len(candidates) and all(map(math.isfinite, scores)),
                      "Invalid reranking scores")
                for hit, score in zip(candidates, scores):
                    hit.scores["rerank"] = score
                results = sorted(candidates, key=lambda h: (-h.scores["rerank"], h.uid))[:opts.top_k]
                status = "applied"
            except Blocked as exc:
                status = f"baseline retained ({exc})"
        times["total"] = (perf_counter() - start) * 1000
        return Trace(self.plan.namespace, opts, candidates, results, times, status)
