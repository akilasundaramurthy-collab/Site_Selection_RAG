"""Evaluation planner and explicitly gated runner."""
import argparse
import csv
import itertools
import json
import logging
from dataclasses import asdict

import httpx

from siteselect.config import ROOT, MODELS, load_settings, protected
from siteselect.generation.models import Chat, RULES, VERSION
from siteselect.indexing.plan import Blocked, check, digest, immutable, plans, timestamp
from siteselect.ingestion.corpus import KIT
from siteselect.retrieval.core import Options, Retriever
from siteselect.retrieval.live import Live
from siteselect.workflow.graph import Assistant
from .judge import RUBRIC
from .freeze import environment, seal, paced
from .runner import Recorder, Runner, TimedTransport, run_cases
from .scoring import groups
from .storage import Journal, RESULTS, run_path

DATA = KIT / "evaluation" / "evaluation_questions.csv"


def cases(split, limit, authorized=False, path=DATA):
    check(split in ("development", "holdout"), "Invalid split")
    check(split != "holdout" or authorized, "Holdout access requires approval")
    start = 0 if split == "development" else 10
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(itertools.islice(csv.DictReader(f), start, start + limit))
    check(len(rows) == limit, "Missing evaluation rows")
    for n, r in enumerate(rows, start + 1):
        check(r["split"] == split and r["id"] == f"Q{n:02}" and r["question"].strip()
              and r["expected_behavior"] in ("answer", "refuse", "clarify"), "Invalid split or schema")
        groups(r)
    return rows


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", required=True, choices=["development", "holdout"])
    p.add_argument("--run-id", required=True)
    p.add_argument("--mode", choices=["retrieval", "full"], required=True)
    p.add_argument("--strategy", choices=["section", "fixed"], default="section")
    p.add_argument("--retrieval", choices=["semantic", "keyword", "hybrid"], default="hybrid")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--depth", type=int, default=10)
    p.add_argument("--rerank", action="store_true")
    p.add_argument("--model", choices=["mistral", "gemini"], default="mistral")
    p.add_argument("--judge", choices=["gemini", "off"], default="off")
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--max-requests", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--approve-live", action="store_true")
    p.add_argument("--approve-holdout", metavar="FROZEN_PLAN_HASH")
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--freeze", action="store_true")
    action.add_argument("--verify-freeze", action="store_true")
    action.add_argument("--execute", action="store_true")
    a = p.parse_args(argv)
    check(1 <= a.limit <= 10 and a.max_requests >= 0, "Invalid limit or budget")
    check(a.mode == "full" or a.judge == "off", "Judging requires completed answers")
    run_path(RESULTS, a.run_id)
    return a


def main(argv=None):
    args = parse(argv)
    options = Options(args.strategy, args.retrieval, args.top_k, args.depth, args.rerank)
    plan = next(p for p in plans() if p.manifest["config"]["strategy"] == args.strategy)
    remote_search = options.mode != "keyword" or options.rerank
    full = args.mode == "full"
    each = 2 * (options.mode != "keyword") + options.rerank + 2 * full + (args.judge == "gemini")
    ceiling = int(remote_search) + each * args.limit
    settings = None
    if ceiling and args.execute:
        check(args.approve_live, "Live calls require explicit approval")
        check(protected(ROOT), "Unsafe Git settings")
        settings = load_settings()
    models = settings.models if settings else MODELS
    code = {str(p.relative_to(ROOT)): p.read_text() for p in sorted((ROOT/"src/siteselect").rglob("*.py"))}
    config = dict(code_hash=digest(code), run_id=args.run_id, mode=args.mode, split=args.split, limit=args.limit,
                  max_requests=args.max_requests, upper_bound=ceiling, retrieval=asdict(options),
                  release=plan.manifest, prompt=VERSION, prompt_hash=digest(RULES),
                  answer_provider=args.model if full else None,
                  answer_model=models[args.model.upper()+"_CHAT_MODEL"] if full else None,
                  reranker=models["PINECONE_RERANK_MODEL"] if args.rerank else None,
                  judge=models["GEMINI_CHAT_MODEL"] if args.judge == "gemini" else None,
                  rubric_hash=digest(RUBRIC))
    if args.split == "holdout":
        config["environment"] = environment()
    if args.freeze or args.verify_freeze:
        check(args.split == "holdout", "Only the final holdout plan can be frozen")
        if args.freeze:
            check(not (RESULTS / args.run_id).exists(), "Run ID already used")
        print("Frozen plan verified:", seal(config, create=args.freeze))
        return
    if args.dry_run:
        print(json.dumps({**config, "plan_hash": digest(config)}, indent=2))
        print("Plan only. No questions executed, requests sent or scores created.")
        print(RUBRIC)
        return
    check(args.max_requests >= ceiling, "Insufficient budget for the planned upper bound")
    if args.split == "holdout":
        check(args.approve_holdout == digest(config), "Separate approval of the frozen holdout plan required")
        seal(config)
        check(settings.models == MODELS, "Configured models differ from the frozen defaults")
        check(not args.resume and not (RESULTS / args.run_id).exists(), "One holdout attempt only")
        check(all(k in settings.keys for k in ("PINECONE_API_KEY", "GEMINI_API_KEY", "MISTRAL_API_KEY")),
              "Missing provider credentials")
    selected = cases(args.split, args.limit, authorized=args.split == "holdout")
    config["dataset_hash"] = digest(selected)
    recorder = Recorder(Retriever(plan, options))
    journal = Journal(args.run_id, config, args.resume)
    if all(journal.item(r["id"]).exists() for r in selected):
        if not list(journal.folder.glob("export-*/summary.json")):
            journal.finish([json.loads(journal.item(r["id"]).read_text()) for r in selected])
        print("All items already recorded. No requests sent.")
        return
    with httpx.Client(timeout=35, transport=TimedTransport(journal), trust_env=False,
                      event_hooks={"request": [journal.reserve]}) as client:
        if remote_search:
            try:
                recorder.retriever.provider = Live(client, settings, [plan])
            except Exception as exc:
                immutable(journal.folder / f"setup-error-{journal.requests:05d}.json",
                          {"time": timestamp(), "error": type(exc).__name__, "timeout": journal.timeout})
                raise

        def chat(name, *, judging=False):
            prefix = name.upper()
            return Chat(provider=name, model_id=models[prefix+"_CHAT_MODEL"],
                        key=settings.keys[prefix+"_API_KEY"], client=client, gemini_tokens=4096 if judging else 1024)

        assistant = Assistant(recorder, chat(args.model)) if full else None
        judge = chat("gemini", judging=True) if config["judge"] else None
        batch = paced(selected) if args.split == "holdout" else selected
        folder = run_cases(journal, config, batch, Runner(recorder, assistant, judge))
        print("Saved private export", folder, "requests reserved", journal.requests)


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    try:
        main()
    except Blocked as exc:
        raise SystemExit(str(exc)) from None
    except Exception as exc:
        raise SystemExit(f"Evaluation stopped: {type(exc).__name__}. Check the private run journal.") from None
