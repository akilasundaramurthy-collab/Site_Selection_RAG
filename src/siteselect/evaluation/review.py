"""Apply signed-off corrections offline to a new export, preserving original judgments."""
import argparse
import json
from pathlib import Path

from siteselect.indexing.plan import check, immutable, timestamp
from .scoring import reasons
from .storage import RESULTS, export, run_path


def revise(row, review):
    check(bool(review["note"].strip()) and bool(review["reviewer"].strip()),
          "Document reviewer and rationale")
    new = dict(row, review_status="human", review_note=review["note"], reviewer=review["reviewer"])
    substitutions = review.get("alternatives", {})
    found = list(row["matched_groups"])
    for target, alternative in substitutions.items():
        check(target in row["required_groups"] and target not in found
              and alternative in row["eligible_sections"], "Unverified alternative")
        found.append(target)
    new.update(matched_groups=found, groups_found=len(found), alternatives=substitutions)
    if row["mode"] == "full":
        counts = [review["supported"], review["claims_total"]]
        check(all(type(v) is int for v in counts) and 0 <= counts[0] <= counts[1],
              "Invalid claim counts")
        edge = row["expected_behavior"] != "answer"
        correct, cited = review["correct"], review["citation_correct"]
        check(correct in (0, 1) and (not correct or (
            row["behavior"] == row["expected_behavior"] and counts[0] == counts[1]
            and (edge or counts[1] > 0))), "Inconsistent correctness")
        check(cited in ((None,) if edge and not counts[1] else (0, 1))
              and (not cited or row["citation_ids_valid"] and counts[1] > 0),
              "Invalid citation assessment")
        new.update(supported=counts[0], claims_total=counts[1], correct=correct, citation_correct=cited)
        if edge:
            fallback = review["fallback_correct"]
            check(fallback in (0, 1) and (not fallback or row["expected_behavior"] == row["behavior"]),
                  "Invalid fallback assessment")
            new["fallback_correct"] = fallback
    reasons(new)
    return new


def apply_reviews(folder, reviews, approval=None):
    manifest = json.loads((folder / "config.json").read_text())
    config = manifest["config"]
    check(config["split"] == "development" or approval == manifest["hash"],
          "Holdout review requires separate approval")
    rows = [json.loads(p.read_text()) for p in sorted(folder.glob("item-*.json"))]
    check(len(rows) == config["limit"] and reviews and set(reviews) <= {r["id"] for r in rows},
          "Incomplete run or unknown review IDs")
    revised = [revise(r, reviews[r["id"]]) if r["id"] in reviews else r for r in rows]
    target = folder / f"review-{len(list(folder.glob('review-*'))) + 1:03d}"
    target.mkdir()
    immutable(target / "decisions.json", {"time": timestamp(), "reviews": reviews})
    export(target, revised)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--approve-holdout")
    args = parser.parse_args()
    try:
        print(apply_reviews(run_path(RESULTS, args.run_id), json.loads(args.file.read_text()),
                            args.approve_holdout))
    except Exception as exc:
        raise SystemExit(f"Review stopped: {type(exc).__name__}") from None
