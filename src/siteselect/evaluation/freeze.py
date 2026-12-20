"""Write-once Stage 10 plan. This module never opens evaluation rows or credentials."""
import hashlib
import json
import platform
from dataclasses import asdict
from importlib.metadata import version
from time import monotonic, sleep

from siteselect.config import ROOT, MODELS
from siteselect.indexing.plan import check, digest, immutable, timestamp
from siteselect.retrieval.core import Options

FINAL = Options(strategy="section", mode="semantic", top_k=5, depth=10, rerank=False)
PRIMARY = "mistral"
RUN = "s10-holdout"
PATH = ROOT / "docs" / "stage10_freeze.json"
INTERVAL = 6.2


def environment():
    lock = (ROOT / "requirements.lock").read_bytes()
    pins = dict(line.split("==") for line in lock.decode().splitlines() if line.strip())
    check(bool(pins) and all(version(name) == pin for name, pin in pins.items()),
          "Installed dependency differs from requirements.lock")
    return dict(python=platform.python_version(), packages=pins,
                lock_sha256=hashlib.sha256(lock).hexdigest(),
                app_sha256=hashlib.sha256((ROOT / "streamlit_app.py").read_bytes()).hexdigest(),
                temperature=0, max_answer_tokens=400, max_judge_tokens=4096,
                repair_limit=1, transport_retries=0, minimum_case_interval_seconds=INTERVAL)


def seal(config, *, create=False, path=PATH):
    check(config["run_id"] == RUN and config["split"] == "holdout" and
          config["mode"] == "full" and config["limit"] == 10 and
          config["max_requests"] == config["upper_bound"] == 51 and
          config["retrieval"] == asdict(FINAL) and config["reranker"] is None and
          config["answer_provider"] == PRIMARY and
          config["answer_model"] == MODELS["MISTRAL_CHAT_MODEL"] and
          config["judge"] == MODELS["GEMINI_CHAT_MODEL"] and
          config["release"]["model"] == MODELS["GEMINI_EMBEDDING_MODEL"] and
          config["release"]["dimension"] == 1536 and config["release"]["count"] == 45,
          "Configuration differs from selected Stage 10 plan")
    record = dict(plan=config, plan_hash=digest(config))
    if create:
        check(not path.exists(), "Freeze exists. Verify without overwriting.")
        immutable(path, dict(record, frozen_utc=timestamp()))
    check(path.is_file() and not path.is_symlink(), "Missing frozen plan")
    saved = json.loads(path.read_text())
    check(saved.pop("frozen_utc", None) and saved == record, "Frozen configuration drift")
    return record["plan_hash"]


def paced(rows):
    for i, row in enumerate(rows):
        if i:
            sleep(max(0, INTERVAL - (monotonic() - start)))
        start = monotonic()
        yield row
