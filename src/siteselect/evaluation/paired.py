"""Matched development comparisons. Reuse the same vectors, then the same dense hits."""
import argparse
from dataclasses import asdict
import json
import logging
from time import perf_counter

import httpx

from siteselect.config import MODELS, ROOT, load_settings, protected
from siteselect.indexing.plan import Blocked, check, digest, immutable, plans
from siteselect.retrieval.core import Options, Retriever
from siteselect.retrieval.live import Live
from .__main__ import cases
from .runner import Recorder, Runner, TimedTransport, run_cases
from .storage import RESULTS, Journal

RUNS = {
    "a": (Options("fixed", "semantic"), 12),
    "b": (Options("section", "semantic"), 10),
    "c": (Options("section", "hybrid"), 0),
    "d": (Options("section", "hybrid", rerank=True), 10),
}


class SharedSearch:
    def __init__(self, live, vectors):
        self.live = live
        self.vectors = vectors
        self.dense = {}
        self.replay = False
        self.failure = None

    def embed(self, questions):
        return [self.vectors[q] for q in questions]

    def search(self, plan, vector, depth):
        key = (plan.namespace, digest(vector), depth)
        if self.replay:
            check(key in self.dense, "Missing paired dense results")
        else:
            self.dense[key] = self.live.search(plan, vector, depth)
        return self.dense[key]

    def rerank(self, question, texts):
        if self.failure:
            raise Blocked(self.failure)
        try:
            return self.live.rerank(question, texts)
        except Blocked as exc:
            self.failure = str(exc)
            raise


class Capture(Runner):
    def execute(self, question):
        row, evidence, answer = super().execute(question)
        trace = self.recorder.trace
        if trace:
            row["candidates"] = [dict(id=h.uid, scores=h.scores, ranks=h.ranks)
                                 for h in trace.candidates]
            row["components_ms"] = trace.timings_ms
        return row, evidence, answer


def report(journal, folder):
    info = json.loads((folder / "summary.json").read_text())
    print(journal.folder.name, journal.requests, "requests", info, flush=True)
    return info


def compare(last, data, settings):
    releases = {p.manifest["config"]["strategy"]: p for p in plans()}
    active = list(RUNS)[:list(RUNS).index(last)+1]
    check(all(not (RESULTS / ("s8-" + key)).exists() for key in active), "Existing run ID")
    questions = [case["question"].strip() for case in data]
    check(len(questions) == len(set(questions)) == 10, "Expected ten distinct development questions")
    for key in active:
        options, budget = RUNS[key]
        plan = releases[options.strategy]
        cfg = dict(run_id="s8-" + key, mode="retrieval", split="development", limit=10,
                   retrieval=asdict(options), release=plan.manifest, dataset_hash=digest(data),
                   max_requests=budget, shared_embeddings="s8-a",
                   dense_source="s8-a" if key == "a" else "s8-b",
                   reranker=settings.models["PINECONE_RERANK_MODEL"] if options.rerank else None)
        journal = Journal(cfg["run_id"], cfg)
        with httpx.Client(timeout=35, transport=TimedTransport(journal), trust_env=False,
                          event_hooks={"request": [journal.reserve]}) as client:
            if key == "a":
                live = Live(client, settings, list(releases.values()))
                start = perf_counter()
                batch = live.embed(questions)
                immutable(journal.folder / "batch.json", {"seconds": perf_counter()-start,
                          "vectors_hash": digest(batch), "count": len(batch)})
                provider = SharedSearch(live, dict(zip(questions, batch, strict=True)))
            live.client = client
            provider.replay = key in ("c", "d")
            recorder = Recorder(Retriever(plan, options, provider))
            folder = run_cases(journal, cfg, data, Capture(recorder))
            info = report(journal, folder)
            check(not info["technical_errors"], "Technical error. Review saved records before continuing.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", required=True, choices=["c", "d"])
    parser.add_argument("--approve-live", action="store_true")
    args = parser.parse_args()
    check(args.approve_live and protected(ROOT), "Approval and Git protection required")
    settings = load_settings()
    check(settings.models == MODELS, "Unexpected model configuration")
    compare(args.through, cases("development", 10), settings)


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    try:
        main()
    except Blocked as exc:
        raise SystemExit(str(exc)) from None
    except Exception as exc:
        raise SystemExit("Comparison stopped: " + type(exc).__name__) from None
