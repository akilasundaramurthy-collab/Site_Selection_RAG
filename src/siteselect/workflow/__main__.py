"""Explicitly authorized live questions or four development examples."""
import argparse
import csv
import logging

import httpx

from siteselect.config import ROOT, load_settings, protected
from siteselect.generation.evidence import route
from siteselect.generation.models import Chat
from siteselect.indexing.plan import Blocked, check, plans
from siteselect.ingestion.corpus import KIT
from siteselect.retrieval.core import Options, Retriever
from siteselect.retrieval.live import Live
from .graph import Assistant


def development():
    ids = ("Q03", "Q08", "Q09", "Q10")
    with (KIT / "evaluation/evaluation_questions.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = {r["id"]: r["question"] for r in csv.DictReader(f)
                if r["split"] == "development" and r["id"] in ids}
    check(set(rows) == set(ids), "Missing development examples")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("question", nargs="?")
    source.add_argument("--development", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--json", action="store_true", help="Include exact passages and offsets")
    args = parser.parse_args(argv)
    check(args.live, "Live requests require prior approval and --live")
    check(protected(ROOT), "Unsafe credential file")
    settings = load_settings()
    plan = next(p for p in plans() if p.manifest["config"]["strategy"] == "section")
    questions = development() if args.development else {"query": args.question}
    with httpx.Client(timeout=35, trust_env=False) as client:
        def chat(provider):
            prefix = provider.upper()
            return Chat(provider=provider, model_id=settings.models[prefix + "_CHAT_MODEL"],
                        key=settings.keys[prefix + "_API_KEY"], client=client)

        retrieval = Retriever(plan, Options(rerank=True))
        if any(route(" ".join(q.split())) == "retrieve" for q in questions.values()):
            retrieval.provider = Live(client, settings, [plan])
        assistant = Assistant(retrieval, chat("mistral"), chat("gemini") if args.compare else None)
        for name, question in questions.items():
            result = assistant.ask(question)
            if args.json:
                print(result.model_dump_json(), flush=True)
            else:
                print(name, result.question, result.rerank_status)
                for answer in result.answers.values():
                    print(answer.model, answer.behavior, answer.attempts, "attempt(s)")
                    print(answer.answer)
                print({k: round(v, 2) for k, v in result.timings_ms.items()}, "ms", flush=True)


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    try:
        main()
    except Blocked as exc:
        raise SystemExit(str(exc)) from None
    except Exception as exc:
        raise SystemExit(f"Workflow stopped: {type(exc).__name__}") from None
