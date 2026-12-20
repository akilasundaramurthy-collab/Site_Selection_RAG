"""Aggregate one split and configuration. None means undefined or pending review."""
from math import ceil
from statistics import median


def ratio(numerator, denominator, missing=0):
    return {"numerator": numerator, "denominator": denominator, "missing": missing,
            "rate": numerator / denominator if denominator and not missing else None}


def binary(rows, field):
    values = [r[field] for r in rows]
    return ratio(sum(v == 1 for v in values), len(rows), values.count(None))


def summary(rows):
    if len({(r["split"], r["run_id"]) for r in rows}) > 1:
        raise ValueError("Summarize each split and run separately")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate evaluation record")
    direct = [r for r in rows if r["expected_behavior"] == "answer"]
    edge = [r for r in rows if r["expected_behavior"] != "answer"]
    times = sorted(r["latency_seconds"] for r in rows if r["latency_seconds"] is not None)
    result = {
        "count": len(rows),
        "technical_errors": sum(bool(r["technical_error"]) for r in rows),
        "timeouts": sum(bool(r["timeout"]) for r in rows),
        "provisional": sum(r["review_status"] == "provisional" for r in rows),
        "pending": sum(r["review_status"] == "pending" for r in rows),
        "human_reviewed": sum(r["review_status"] == "human" for r in rows),
        "complete_retrieval": ratio(sum(r["groups_found"] == r["groups_total"] > 0
                                        for r in direct), len(direct)),
        "group_recall": ratio(sum(r["groups_found"] for r in direct),
                              sum(r["groups_total"] for r in direct)),
        "latency_seconds": {"n": len(times), "missing": len(rows) - len(times),
                            "median": median(times) if times else None,
                            "p95": times[ceil(.95 * len(times)) - 1] if times else None}}
    if rows and rows[0]["mode"] == "retrieval":
        return result
    result["correctness"] = binary(rows, "correct")
    result["citation_correctness"] = binary(direct, "citation_correct")
    result["fallback"] = binary(edge, "fallback_correct")
    for route in ("clarify", "refuse"):
        result[route] = binary([r for r in edge if r["expected_behavior"] == route],
                               "fallback_correct")
    result["faithfulness"] = ratio(
        sum(r["supported"] or 0 for r in rows), sum(r["claims_total"] or 0 for r in rows),
        sum(r["supported"] is None or r["claims_total"] is None for r in rows))
    return result
