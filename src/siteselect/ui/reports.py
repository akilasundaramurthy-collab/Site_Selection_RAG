"""Only read known development exports. No evaluation inputs or free text in downloads."""
import csv
import io
import json
from math import isfinite

from siteselect.evaluation.storage import ALIASES, RESULTS
from siteselect.evaluation.metrics import summary
from siteselect.evaluation.scoring import reasons

RUNS = {"s8-a": "A · Fixed semantic", "s8-b": "B · Section semantic",
        "s8-c": "C · Hybrid", "s8-d": "D · Hybrid + rerank",
        "s8-e-mistral": "E · Mistral", "s8-e-gemini": "E · Gemini"}


def read_run(run, reviewed=True, root=RESULTS):
    if run not in RUNS:
        raise ValueError
    folder = root / run
    if folder.is_symlink():
        raise ValueError
    reviews = sorted(folder.glob("review-[0-9][0-9][0-9]")) if reviewed else []
    path = reviews[-1] if reviews else folder / "export-001"
    if path.is_symlink() or any((path / f).is_symlink() for f in ("results.csv", "summary.json")):
        raise ValueError
    rows = []
    mode = "full" if run.startswith("s8-e-") else "retrieval"
    with (path / "results.csv").open(newline="", encoding="utf-8-sig") as handle:
        for i, raw in enumerate(csv.DictReader(handle), 1):
            if (raw["run_id"] != run or raw["split"] != "development" or raw["mode"] != mode
                    or raw["id"] != f"Q{i:02d}" or i > 10):
                raise ValueError
            r = {k: raw[k] for k in ("id", "run_id", "mode", "split")}
            for key, allowed in {
                "review_status": ("human", "provisional", "pending"),
                "behavior": ("answer", "clarify", "refuse", "retrieval", "error"),
                "expected_behavior": ("answer", "clarify", "refuse")
            }.items():
                if raw[key] not in allowed:
                    raise ValueError
                r[key] = raw[key]
            for field, key in ALIASES.items():
                r[key] = None if raw[field] == "NA" else int(raw[field])
            t = raw["latency_seconds"]
            r["latency_seconds"] = None if t == "NA" else float(t)
            if t != "NA" and not (isfinite(float(t)) and float(t) >= 0):
                raise ValueError
            r["timeout"] = raw["timeout"] == "True"
            r["technical_error"] = bool(raw["technical_error"])
            reasons(r)
            rows.append(r)
    scores = summary(rows)
    for r in rows:
        del r["expected_behavior"], r["changes_to_try"]
    if len(rows) != 10 or scores != json.loads((path / "summary.json").read_text()):
        raise ValueError
    return path.name, scores, rows


def download(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()
