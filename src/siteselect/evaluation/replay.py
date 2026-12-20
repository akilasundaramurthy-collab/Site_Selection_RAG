"""Compare generators with the same verified, frozen final hits from a development run."""
import argparse
import json
import logging
from time import monotonic, sleep

import httpx

from siteselect.config import MODELS, ROOT, load_settings, protected
from siteselect.generation.models import Chat, RULES, VERSION
from siteselect.indexing.plan import Blocked, check, digest, plans
from siteselect.retrieval.core import Hit, Options, Trace
from siteselect.workflow.graph import Assistant
from .__main__ import cases
from .judge import RUBRIC
from .paired import report
from .runner import Recorder, Runner, TimedTransport, run_cases
from .storage import RESULTS, Journal


class Replay:
    def __init__(self, plan, options, records):
        self.plan = plan
        self.options = options
        self.hits = {}
        for record in records:
            check(not record["technical_error"], "Cannot replay a failed search")
            hits = []
            for item in record["retrieved"]:
                uid = item["id"]
                row = plan.rows[uid]
                check(row["text"] == item["text"] and row.get("eligible_citations", []) == item["eligible"],
                      "Saved evidence mismatch")
                hits.append(Hit(uid, row, item["ranks"], item["scores"]))
            self.hits[" ".join(record["question"].split())] = hits

    def search(self, question):
        hits = self.hits[question]
        return Trace(self.plan.namespace, self.options, hits, hits, {}, "frozen evidence")


def paced_cases(data, interval):
    """Space development items outside the measured response and judge times."""
    for case in data:
        start = monotonic()
        yield case
        if case is not data[-1]:
            sleep(max(0, interval - (monotonic() - start)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["a", "b", "c", "d"], required=True)
    parser.add_argument("--model", choices=["mistral", "gemini"], required=True)
    parser.add_argument("--approve-live", action="store_true")
    args = parser.parse_args()
    check(args.approve_live and protected(ROOT), "Approval and Git protection required")
    settings = load_settings()
    check(settings.models == MODELS, "Unexpected models")
    data = cases("development", 10)
    folder = RESULTS / ("s8-" + args.source)
    source = json.loads((folder / "config.json").read_text())["config"]
    check(source["split"] == "development" and source["dataset_hash"] == digest(data), "Dataset changed")
    plan = next(p for p in plans() if p.manifest == source["release"])
    records = [json.loads((folder / f"item-{r['id']}.json").read_text()) for r in data]
    check(all(r["question"] == item["question"] for r, item in zip(data, records)), "Question mismatch")
    replay = Replay(plan, Options(**source["retrieval"]), records)
    cfg = {**source, "run_id": "s8-e-" + args.model, "mode": "full", "source_run": folder.name,
           "max_requests": 26, "evidence_hash": digest([r["retrieved"] for r in records]),
           "prompt": VERSION, "prompt_hash": digest(RULES), "answer_provider": args.model,
           "answer_model": MODELS[args.model.upper()+"_CHAT_MODEL"], "judge": MODELS["GEMINI_CHAT_MODEL"],
           "rubric_hash": digest(RUBRIC), "latency_basis": "frozen evidence, excludes judge"}
    cfg["min_item_interval"] = 6.2 if args.model == "mistral" else 12.4
    journal = Journal(cfg["run_id"], cfg)
    with httpx.Client(timeout=35, transport=TimedTransport(journal), trust_env=False,
                      event_hooks={"request": [journal.reserve]}) as client:
        def chat(provider, tokens):
            return Chat(provider=provider, client=client, key=settings.keys[provider.upper()+"_API_KEY"],
                        model_id=MODELS[provider.upper()+"_CHAT_MODEL"], gemini_tokens=tokens)
        recorder = Recorder(replay)
        bot = Assistant(recorder, chat(args.model, 1024))
        runner = Runner(recorder, bot, chat("gemini", 4096))
        report(journal, run_cases(journal, cfg, paced_cases(data, cfg["min_item_interval"]), runner))


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    try:
        main()
    except Blocked as exc:
        raise SystemExit(str(exc)) from None
    except Exception as exc:
        raise SystemExit("Replay stopped: " + type(exc).__name__) from None
