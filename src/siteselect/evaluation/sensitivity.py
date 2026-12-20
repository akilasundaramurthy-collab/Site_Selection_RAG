"""Offline top-k sensitivity on saved development rankings. No new model requests."""
import json

from siteselect.indexing.plan import check, immutable, plans
from .__main__ import cases
from .scoring import evidence_key, groups
from .storage import RESULTS


def inspect_ranks(plan, row, targets):
    found = {}
    for rank, hit in enumerate(row["candidates"], 1):
        for label in plan.rows[hit["id"]].get("eligible_citations", []):
            source = evidence_key(label)
            if source in targets:
                found.setdefault(source, rank)
    check({target for target, rank in found.items() if rank <= 5} == set(row["matched_groups"]),
          "Saved top-five scores disagree")
    return [found.get(target) for target in targets]


def measure(ranks, k):
    outcomes = {key: sum(rank is not None and rank <= k for rank in values)
                for key, values in ranks.items() if values}
    return {"complete": sum(n == len(ranks[key]) for key, n in outcomes.items()),
            "answerable": len(outcomes), "groups_found": sum(outcomes.values()),
            "groups_total": sum(map(len, ranks.values())), "by_question": outcomes}


def analyze():
    data = cases("development", 10)
    releases = plans()
    results = {}
    for run in ("s8-a", "s8-b", "s8-c"):
        folder = RESULTS / run
        config = json.loads((folder / "config.json").read_text())["config"]
        plan = next(p for p in releases if p.manifest == config["release"])
        ranks = {}
        for case in data:
            key = case["id"]
            row = json.loads((folder / f"item-{key}.json").read_text())
            check(row["split"] == "development" and row["question"] == case["question"]
                  and not row["technical_error"], "Incomplete or mismatched development run")
            ranks[key] = inspect_ranks(plan, row, groups(case))
        results[run] = {"first_eligible_ranks": ranks,
                        "sensitivity": {str(k): measure(ranks, k) for k in (3, 5, 8)}}
    return results


if __name__ == "__main__":
    results = analyze()
    path = RESULTS / "s8-sensitivity.json"
    if path.exists():
        check(json.loads(path.read_text()) == results, "Prior analysis differs")
    else:
        immutable(path, results)
    print(path)
