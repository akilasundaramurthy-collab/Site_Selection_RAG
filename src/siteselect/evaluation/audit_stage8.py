"""Recheck the private Stage 8 development artifacts locally without making requests."""
import json
from .__main__ import cases
from .metrics import summary
from .storage import RESULTS
from siteselect.indexing.plan import check, digest, plans
from siteselect.ingestion.corpus import KIT


def read(path):
    return json.loads(path.read_text())


def audit():
    data = cases("development", 10)
    plan = next(p for p in plans() if p.manifest["config"]["strategy"] == "section")
    runs, configs = {}, {}
    for run in ("b", "c", "d", "e-mistral", "e-gemini"):
        folder = RESULTS / f"s8-{run}"
        cfg = read(folder / "config.json")["config"]
        check(cfg["dataset_hash"] == digest(data) and cfg["split"] == "development"
              and cfg["release"] == plan.manifest, "Release or development split changed")
        rows = [read(folder / f"item-{r['id']}.json") for r in data]
        check(all(row["question"] == case["question"] for row, case in zip(rows, data)),
              "Unmatched question")
        check(summary(rows) == read(folder / "export-001" / "summary.json"), "Summary mismatch")
        configs[run], runs[run] = cfg, rows

    for c, d in zip(runs["c"], runs["d"]):
        check([(h["id"], h["ranks"]) for h in c["candidates"]] ==
              [(h["id"], h["ranks"]) for h in d["candidates"]], "Different candidate lists")
    print("D matched all C candidate lists.")
    for key in ("evidence_hash", "prompt_hash", "rubric_hash", "judge"):
        check(configs["e-mistral"][key] == configs["e-gemini"][key], "Comparison settings differ")
    for run in ("e-mistral", "e-gemini"):
        check(configs[run]["evidence_hash"] == digest([r["retrieved"] for r in runs["b"]]),
              "Frozen evidence changed")
        count = 0
        for source, row in zip(runs["b"], runs[run]):
            if row["behavior"] == "answer":
                check(row["retrieved"] == source["retrieved"], "Answer used different evidence")
            for claim in row["claims"]:
                chunk = plan.rows[claim["chunk_id"]]
                original = (KIT / "knowledge_corpus" / chunk["source_file"]).read_text()
                check(claim["chunk_id"] in row["retrieved_chunk_ids_in_order"] and
                      claim["citation"] in chunk["eligible_citations"] and
                      claim["source_file"] == chunk["source_file"] and
                      original[claim["start"]:claim["end"]] == claim["text"] and
                      claim["text"] in chunk["text"] and
                      claim["text"] + " " + claim["citation"] in row["actual_answer"],
                      "Unverified source sentence")
                count += 1
        print(run, count, "source sentences checked against original offsets")
    return runs


if __name__ == "__main__":
    audit()
