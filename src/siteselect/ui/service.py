"""Read-only UI adapters. Only explicit actions can construct provider clients."""
import json
from types import SimpleNamespace

import httpx

from siteselect.config import ROOT, MODELS, protected, load_settings
from siteselect.evaluation.freeze import FINAL
from siteselect.generation.evidence import route
from siteselect.generation.models import Chat
from siteselect.indexing.plan import STORE, check, digest, plans
from siteselect.retrieval.core import Retriever
from siteselect.retrieval.live import HostedReranker, Live
from siteselect.workflow.graph import Assistant


class SetupError(Exception):
    pass


def settings_for(*providers):
    try:
        if protected(ROOT):
            settings = load_settings()
            if settings.models == MODELS and all(p.upper() + "_API_KEY" in settings.keys
                                                 for p in providers):
                return settings
    except (OSError, ValueError):
        pass
    raise SetupError("Check local API credentials, model settings and .env permissions (600).")


def verified(plan, root=STORE):
    for path in root.glob("*/" + plan.namespace):
        try:
            manifest = json.loads((path / "manifest.json").read_text())["plan"]
            receipt = json.loads((path / "verified.json").read_text())
            if (manifest == dict(plan.manifest, host_hash=path.parent.name)
                    and receipt["plan_hash"] == digest(manifest) and receipt["passes"] >= 2
                    and receipt["exact_fetch_count"] == len(plan.rows)):
                return receipt["exact_fetch_count"], receipt["verified_at"][:10]
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return None


def get_plan(strategy):
    return next(p for p in plans() if p.manifest["config"]["strategy"] == strategy)


def ask(question, model, live):
    question = " ".join(question.split())
    needs_api = route(question) == "retrieve"
    if needs_api and not live:
        raise SetupError("Enable live requests in the sidebar to search and answer. No request sent.")
    plan = get_plan(FINAL.strategy)
    retrieval = Retriever(plan, FINAL)
    name = model.upper() + "_CHAT_MODEL"
    if not needs_api:
        # Local routes terminate before retrieval or generation.
        return Assistant(retrieval, SimpleNamespace(model_id=MODELS[name]),
                         primary_name=model).ask(question)
    settings = settings_for(model, "gemini", "pinecone")
    with httpx.Client(timeout=35, trust_env=False) as client:
        chat = Chat(provider=model, model_id=settings.models[name],
                    key=settings.keys[model.upper() + "_API_KEY"], client=client)
        retrieval.provider = Live(client, settings, [plan])
        return Assistant(retrieval, chat, primary_name=model).ask(question)


def search(question, options, live):
    plan = get_plan(options.strategy)
    retrieval = Retriever(plan, options)
    if options.mode == "keyword" and not options.rerank:
        return retrieval.search(question)
    if not live:
        raise SetupError("Enable live requests in the sidebar or choose BM25 without reranking.")
    with httpx.Client(timeout=35, trust_env=False) as client:
        if options.mode == "keyword":
            retrieval.provider = HostedReranker(client, settings_for("pinecone"))
        else:
            retrieval.provider = Live(client, settings_for("gemini", "pinecone"), [plan])
        return retrieval.search(question)
