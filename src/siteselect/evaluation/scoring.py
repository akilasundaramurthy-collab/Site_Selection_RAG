"""Deterministic coverage checks and provisional scoring."""
import re
from time import perf_counter

from .judge import judge_answer


def groups(case):
    targets = [s.strip() for s in case["required_source_groups"].split(";") if s.strip()]
    if (case["expected_behavior"] == "answer") != bool(targets):
        raise ValueError("Unexpected required evidence")
    return targets


def evidence_key(citation):
    match = re.fullmatch(r"\[(DEMO-[A-Z]+-\d+) v\d+\.\d+ (§\d+)\]", citation)
    if not match:
        raise ValueError("Invalid evidence label")
    return " ".join(match.groups())


def citation_checks(answer, passages):
    allowed = {(s.chunk_id, s.citation, s.start, s.end, s.text)
               for p in passages for s in p.sentences}
    return bool(answer.claims) and all(
        (c.chunk_id, c.citation, c.start, c.end, c.text) in allowed
        and f"{c.text} {c.citation}" in answer.answer for c in answer.claims)


def reasons(row):
    issues = []
    if row["technical_error"]:
        issues.append(("technical error", "Check the provider, request budget and local release"))
    if row["groups_found"] < row["groups_total"]:
        issues.append(("missing required evidence", "Inspect final ranks and section coverage"))
    if row["mode"] == "full":
        if row["behavior"] != row["expected_behavior"]:
            issues.append(("unexpected route", "Review ambiguity and evidence checks"))
        if row["supported"] is not None and row["supported"] < row["claims_total"]:
            issues.append(("unsupported claim", "Compare each statement against its retrieved passage"))
        if row["citation_correct"] == 0:
            issues.append(("missing or incorrect citation", "Verify claim offsets and required facts"))
        if row["correct"] == 0 and not issues:
            issues.append(("incomplete or incorrect answer", "Review conditions and exceptions"))
    row["failure_reason"] = " | ".join(a for a, _ in issues)
    row["changes_to_try"] = " | ".join(b for _, b in issues)


def score(row, case, passages, answer=None, judge=None):
    targets = groups(case)
    available = {evidence_key(p.citation) for p in passages}
    found = [target for target in targets if target in available]
    row.update(expected_behavior=case["expected_behavior"], required_groups=targets,
               matched_groups=found, groups_found=len(found), groups_total=len(targets),
               eligible_sections=sorted(available), review_status="pending", review_note="",
               correct=None, fallback_correct=None, citation_correct=None, supported=None,
               claims_total=None, citation_ids_valid=None, judge_seconds=None)
    if row["mode"] == "retrieval":
        reasons(row)
        return row
    edge = case["expected_behavior"] != "answer"
    matched = row["behavior"] == case["expected_behavior"]
    if edge:
        row["fallback_correct"] = int(matched)
    if not matched:
        row["correct"] = 0
    if not edge and (not answer or answer.behavior != "answer" or not answer.claims):
        row["citation_correct"] = 0
        row["correct"] = 0
    if not answer or not answer.claims:
        row.update(supported=0, claims_total=0)
    else:
        row["citation_ids_valid"] = citation_checks(answer, passages)
        if not row["citation_ids_valid"]:
            row["citation_correct"] = 0
    if answer and answer.behavior != "error" and judge is not None:
        start = perf_counter()
        try:
            verdict, supported, cited = judge_answer(judge, case, answer, passages)
            count = len(verdict.claims)
            complete = verdict.complete and supported == count
            row.update(supported=supported, claims_total=count, judge=verdict.model_dump(),
                       review_status="provisional", correct=int(matched and complete and (edge or count > 0)))
            if not edge or count:
                row["citation_correct"] = int(bool(
                    row["citation_ids_valid"] and cited and verdict.complete and count and
                    (edge or answer.behavior == "answer")))
        except Exception as exc:
            row["technical_error"] = "judge: " + type(exc).__name__
            row["timeout"] |= isinstance(exc, TimeoutError)
        row["judge_seconds"] = perf_counter() - start
    reasons(row)
    return row
