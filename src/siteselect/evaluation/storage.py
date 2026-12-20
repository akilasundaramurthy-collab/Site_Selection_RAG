"""Private append-only run records and template-compatible exports."""
import csv
import json
import re
from pathlib import Path

from siteselect.indexing.plan import check, digest, immutable, timestamp
from siteselect.ingestion.corpus import KIT
from .metrics import summary

RESULTS = KIT.parent / "results"
TEMPLATE = KIT / "evaluation" / "evaluation_results_template.csv"
ALIASES = {
    "required_source_groups_found": "groups_found",
    "required_source_groups_total": "groups_total",
    "supported_factual_claims": "supported",
    "total_factual_claims": "claims_total",
    "expected_answer_correct_0_or_1": "correct",
    "fallback_correct_0_or_1_or_NA": "fallback_correct",
    "citation_correct_0_or_1_or_NA": "citation_correct",
}


def cell(value):
    if value is None:
        return "NA"
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def export(folder, rows):
    with TEMPLATE.open(encoding="utf-8-sig", newline="") as f:
        headers = next(csv.reader(f))
    extras = sorted(set().union(*(r.keys() for r in rows)) - set(headers) - set(ALIASES.values()))
    with (folder / "results.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers + extras)
        for row in rows:
            writer.writerow([cell(row.get(ALIASES.get(k, k))) for k in headers + extras])
    immutable(folder / "summary.json", summary(rows))


def run_path(root, run_id):
    check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run_id), "Invalid run ID")
    path = Path(root) / run_id
    check(not path.is_symlink(), "Unsafe run folder")
    return path


class Journal:
    def __init__(self, run_id, config, resume=False, root=RESULTS):
        self.folder = run_path(root, run_id)
        self.limit = config["max_requests"]
        manifest = self.folder / "config.json"
        if resume:
            check(manifest.exists() and json.loads(manifest.read_text())["config"] == config,
                  "Missing or changed run configuration")
        else:
            check(not self.folder.exists(), "Run ID already exists")
            self.folder.mkdir(mode=0o700, parents=True)
            immutable(manifest, {"created": timestamp(), "config": config, "hash": digest(config)})
        self.requests = len(list(self.folder.glob("request-*.json")))
        self.current = "setup"
        self.timeout = False

    def reserve(self, request):
        # Charge the run budget before the transport sends anything, including after resume.
        check(self.requests < self.limit, "Request budget exhausted")
        immutable(self.folder / f"request-{self.requests+1:05d}.json",
                  {"id": self.current, "time": timestamp()})
        self.requests += 1

    def item(self, key):
        return self.folder / f"item-{key}.json"

    def finish(self, rows):
        # Regenerate an interrupted export without touching any previous attempt.
        n = len(list(self.folder.glob("export-*"))) + 1
        folder = self.folder / f"export-{n:03d}"
        folder.mkdir()
        export(folder, rows)
        return folder
