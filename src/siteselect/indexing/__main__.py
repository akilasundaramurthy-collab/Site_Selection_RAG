import argparse
import logging

import httpx
from pinecone import Pinecone, RetryConfig

from siteselect.config import ROOT, load_settings, protected
from .gemini import Gemini
from .plan import BATCH, DIM, INDEX, MODEL, SPEC, Blocked, check, plans
from .publish import inspect_index, publish


def main():
    parser = argparse.ArgumentParser(description="Offline Stage 4 plan unless explicitly authorized.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inspect", action="store_true", help="Read-only Pinecone checks")
    mode.add_argument("--publish", action="store_true", help="Create if absent, embed, upsert and verify")
    args = parser.parse_args()
    builds = plans()
    print(INDEX, SPEC, "dense cosine", MODEL, DIM)
    for plan in builds:
        count = len(plan.rows)
        chars = sum(len(plan.manifest["document_format"].format(title=m["title"], content=m["text"]))
                    for m in plan.rows.values())
        print(plan.namespace, count, "records,", (count + BATCH - 1) // BATCH,
              "initial batches,", chars, "input characters")
    if not (args.inspect or args.publish):
        print("Offline plan only. No provider calls or writes.")
        return
    check(protected(ROOT), "Unsafe Git settings")
    settings = load_settings()
    check(settings.models["GEMINI_EMBEDDING_MODEL"] == MODEL, "Unexpected embedding model")
    if args.publish:
        check("GEMINI_API_KEY" in settings.keys, "Missing Gemini key")
    check("PINECONE_API_KEY" in settings.keys, "Missing Pinecone key")
    with Pinecone(api_key=settings.keys["PINECONE_API_KEY"].get_secret_value(),
                  host="https://api.pinecone.io", timeout=20, retry_config=RetryConfig(max_retries=0)) as pc:
        host = inspect_index(pc, create=args.publish)
        if host:
            with pc.Index(host=host) as index, httpx.Client(timeout=40, trust_env=False) as client:
                gemini = Gemini(client, settings.keys["GEMINI_API_KEY"]) if args.publish else None
                publish(index, host, builds, gemini, write=args.publish)


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    try:
        main()
    except Blocked as exc:
        raise SystemExit(str(exc)) from None
    except Exception as exc:
        status = getattr(exc, "status", None)
        code = f" HTTP {status}" if type(status) is int else ""
        raise SystemExit(f"Stopped: {type(exc).__name__}{code}. No automatic rerun.") from None
