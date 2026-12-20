"""Stage 8 D only. Recreate C from its saved semantic ranks and local BM25."""
import argparse
import json
import logging
from dataclasses import asdict

import httpx

from siteselect.config import MODELS, ROOT, load_settings, protected
from siteselect.indexing.plan import Blocked, check, digest, plans
from siteselect.retrieval.core import Retriever
from siteselect.retrieval.live import HostedReranker
from .__main__ import cases
from .paired import Capture, RUNS, report
from .runner import Recorder, TimedTransport, run_cases
from .storage import Journal, RESULTS


class SavedRanks:
    def __init__(self, plan, rows):
        self.namespace = plan.namespace
        self.saved = {}
        self.reranker = None
        self.disabled = False
        for row in rows:
            self.saved[row["question"].strip()] = [
                (h["id"], h["scores"]["semantic"]) for h in row["candidates"]
                if "semantic" in h["scores"]]

    def embed(self, questions):
        # Lookup by question only. No embedding service or reference labels.
        return questions

    def search(self, plan, question, depth):
        pairs = self.saved[question]
        check(plan.namespace == self.namespace and len(pairs) == depth, "Saved depth or namespace mismatch")
        return pairs

    def rerank(self, question, texts):
        check(not self.disabled, "Earlier rerank unavailable")
        try:
            return self.reranker.rerank(question, texts)
        except Blocked:
            self.disabled = True
            raise


def prepare():
    data = cases("development", 10)
    folder = RESULTS / "s8-c"
    cfg = json.loads((folder / "config.json").read_text())["config"]
    check(cfg["split"] == "development" and cfg["dataset_hash"] == digest(data)
          and cfg["retrieval"] == asdict(RUNS["c"][0]), "Source configuration changed")
    plan = next(p for p in plans() if p.manifest == cfg["release"])
    rows = [json.loads((folder / f"item-{r['id']}.json").read_text()) for r in data]
    provider = SavedRanks(plan, rows)
    engine = Retriever(plan, RUNS["c"][0], provider)
    for case, row in zip(data, rows, strict=True):
        check(row["question"] == case["question"] and not row["technical_error"], "Unpaired row")
        candidates = engine.search(case["question"]).candidates
        check([dict(id=h.uid, scores=h.scores, ranks=h.ranks) for h in candidates]
              == row["candidates"], "Candidate replay mismatch")
    opts, budget = RUNS["d"]
    cfg.update(run_id="s8-d", source_run="s8-c", max_requests=budget,
               retrieval=asdict(opts), reranker=MODELS["PINECONE_RERANK_MODEL"],
               candidates_hash=digest([r["candidates"] for r in rows]))
    return cfg, data, provider, Recorder(Retriever(plan, opts, provider))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approve-live", action="store_true")
    args = parser.parse_args()
    cfg, data, provider, recorder = prepare()
    if not args.approve_live:
        print("Offline replay matched all 10 original C candidate lists.")
        return
    check(protected(ROOT), "Unsafe settings")
    settings = load_settings()
    check(settings.models == MODELS, "Unexpected model settings")
    journal = Journal(cfg["run_id"], cfg)
    with httpx.Client(timeout=35, transport=TimedTransport(journal), trust_env=False,
                      event_hooks={"request": [journal.reserve]}) as client:
        provider.reranker = HostedReranker(client, settings)
        info = report(journal, run_cases(journal, cfg, data, Capture(recorder)))
        check(not info["technical_errors"], "Reranking incomplete")


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    try:
        main()
    except Blocked as exc:
        raise SystemExit(str(exc)) from None
    except Exception as exc:
        raise SystemExit("Reranking stopped: " + type(exc).__name__) from None
