"""Search one question or compare two development questions. Offline by default."""
import argparse
import csv
import json
import logging
from contextlib import ExitStack
from time import perf_counter

import httpx

from siteselect.config import ROOT, load_settings, protected
from siteselect.indexing.plan import Blocked, check, plans
from siteselect.ingestion.corpus import KIT
from .core import Options, Retriever
from .live import Live


def development():
    with (KIT / "evaluation/evaluation_questions.csv").open(encoding="utf-8-sig", newline="") as f:
        questions = {r["id"]: r["question"] for r in csv.DictReader(f)
                     if r["split"] == "development" and r["id"] in ("Q03", "Q08")}
    check(set(questions) == {"Q03", "Q08"}, "Development questions missing")
    return questions


def show(trace, debug):
    print(trace.namespace, trace.options.mode, "rerank:", trace.rerank_status,
          " ".join(f"{k}={v:.2f}ms" for k, v in trace.timings_ms.items()))
    print("Final | Base | ID/version/range | Sections | Method:rank=score | Excerpt")
    final = {h.uid: n for n, h in enumerate(trace.results, 1)}
    base = {h.uid: n for n, h in enumerate(trace.candidates, 1)}
    for hit in trace.candidates if debug else trace.results:
        m = hit.metadata
        spans = json.loads(m["metadata_json"])["spans"]
        labels = ",".join("§" + s["section"] + ("" if s["coverage"] == "full_body" else "*")
                          for s in spans)
        scores = " ".join(f"{k}:{hit.ranks.get(k,'-')}={v:.5f}" for k, v in hit.scores.items())
        uid = hit.uid if debug else hit.uid.rsplit(":", 1)[0]
        print(final.get(hit.uid, "-"), base[hit.uid], uid, labels, scores,
              " ".join(m["text"].split())[:130], sep=" | ")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("question", nargs="?")
    source.add_argument("--development", action="store_true", help="Use development Q03 and Q08 only")
    parser.add_argument("--strategy", choices=["section", "fixed", "both"], default="section")
    parser.add_argument("--mode", choices=["keyword", "semantic", "hybrid"], default="keyword")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--depth", type=int, default=10)
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--live", action="store_true", help="Enable approved remote requests")
    parser.add_argument("--debug", action="store_true", help="Print all candidates with full IDs")
    args = parser.parse_args(argv)
    remote = args.mode != "keyword" or args.rerank
    check(not remote or args.live, "Remote mode requires approval and --live")
    questions = development() if args.development else {"query": args.question.strip()}
    check(all(questions.values()), "Empty question")
    selected = [p for p in plans() if args.strategy in ("both", p.manifest["config"]["strategy"])]
    engines = [Retriever(p, Options(p.manifest["config"]["strategy"], args.mode, args.top_k,
                                    args.depth, args.rerank)) for p in selected]
    vectors = {}
    with ExitStack() as stack:
        if remote:
            check(protected(ROOT), "Unsafe Git settings")
            settings = load_settings()
            client = stack.enter_context(httpx.Client(timeout=30, trust_env=False))
            provider = Live(client, settings, selected)
            for engine in engines:
                engine.provider = provider
            if args.mode != "keyword":
                start = perf_counter()
                batch = provider.embed(list(questions.values()))
                vectors = dict(zip(questions, batch, strict=True))
                print(f"Shared query embedding batch: {(perf_counter()-start)*1000:.2f}ms")
        print("* = incomplete section body, ineligible for standalone citation")
        for name, q in questions.items():
            print(name, q)
            for engine in engines:
                show(engine.search(q, vectors.get(name)), args.debug)


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    try:
        main()
    except Blocked as exc:
        raise SystemExit(str(exc)) from None
    except Exception as exc:
        raise SystemExit(f"Retrieval stopped: {type(exc).__name__}. No automatic retry.") from None
