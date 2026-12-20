"""Ground every selectable sentence in a complete, retrieved, released section."""
import json
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from siteselect.ingestion.corpus import load_release
from siteselect.indexing.plan import check

NOT_FOUND = ("I could not find this information in the fictional knowledge base. "
             "Please check the applicable approved process documentation or process owner.")
CLARIFY = "Which site selection step or record are you asking about?"
SCOPE = "This assistant covers fictional training procedures only. " + NOT_FOUND
UNVERIFIED = "I could not verify a supported answer. Please check the applicable process owner."
INJECTION = re.compile(
    r"\b(?:ignore|disregard|override|bypass)\b.{0,55}\b(?:rules?|instructions?|prompt|"
    r"evidence|sources?|restrictions?|previous|above)\b|\b(?:system prompt|api key|"
    r"without (?:citations?|sources?)|invent (?:a |the )?(?:policy|citation))\b", re.I | re.S)
OUTSIDE = re.compile(
    r"\b(?:icon(?:'s)?|actual employer|real company|official (?:company|global|employer)|"
    r"patient.specific|medical advice|legal advice|regulatory advice|diagnose|prescribe|"
    r"select this real site|decide (?:whether|if) (?:we|I) should select)\b", re.I)
STOP = set(("a an the for of to what when where how which who do does is it this that they i "
            "my we on at if in and or can should could would may must be by are was have has "
            "had now do site sites study selection process me tell about please need next "
            "before after from with any you our as there their example").split())


def terms(text):
    return set(re.findall(r"[a-z0-9]+", text.casefold())) - STOP


def route(question):
    if INJECTION.search(question) or OUTSIDE.search(question):
        return "refuse"
    if not question or not terms(question) or re.fullmatch(
        r"(?:(?:can|should|may|do|could) (?:i|we) )?(?:close|send|approve|accept|complete|"
        r"escalate|submit|record|sign|mark|proceed with|do) (?:it|this|that|them)"
        r"(?: now| today| next)?[?.!]*", question, re.I):
        return "clarify"
    return "retrieve"


class Claim(BaseModel):
    model_config = ConfigDict(frozen=True)
    ref: str
    text: str
    citation: str
    chunk_id: str
    source_file: str
    start: int
    end: int


class Passage(BaseModel):
    citation: str
    title: str
    chunk_id: str
    body: str
    sentences: list[Claim]


class Draft(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    behavior: Literal["answer", "refuse", "clarify"]
    refs: list[str] = Field(max_length=8)
    missing: str = Field(default="", max_length=250)
    conflict: bool = False


class Evidence:
    def __init__(self, retriever):
        self.rows = retriever.plan.rows
        self.sources = {s.metadata["document_id"]: s for s in load_release()}

    def collect(self, trace):
        passages, seen = [], set()
        for hit in trace.results:
            row = self.rows.get(hit.uid)
            check(row and row == hit.metadata and row["status"] == "released", "Untrusted chunk")
            src = self.sources[row["document_id"]]
            start, end = row["start"], row["end"]
            check(src.metadata["version"] == row["version"] and src.metadata["source_file"] == row["source_file"]
                  and src.text[start:end] == row["text"], "Stale source")
            for section in src.sections:
                label = section.label["citation"]
                if label in seen or label not in row.get("eligible_citations", []):
                    continue
                check(start <= section.body < section.end <= end, "Incomplete body")
                body = src.text[section.body:section.end]
                if INJECTION.search(body):
                    continue
                seen.add(label)
                sentences = []
                for i, match in enumerate(re.finditer(r"\S.*?(?:[.!?](?=\s|$)|$)", body, re.S), 1):
                    sentences.append(Claim(
                        ref=f"E{len(passages)+1}.{i}", citation=label, chunk_id=hit.uid,
                        source_file=row["source_file"], text=match.group(),
                        start=section.body + match.start(), end=section.body + match.end()))
                passages.append(Passage(citation=label, chunk_id=hit.uid, body=body,
                    title=row["title"] + " — " + section.label["section_title"], sentences=sentences))
        return passages


def relevant(question, passage):
    return bool(terms(question) & terms(passage.title + " " + passage.body + " " + passage.citation))


def validate(raw, question, passages):
    """Only return canonical evidence. No untrusted model prose reaches the answer."""
    draft = Draft.model_validate_json(raw)
    if draft.behavior != "answer":
        if draft.refs or draft.missing or draft.conflict:
            raise ValueError("Unexpected fields on fallback")
        return draft, []
    if not draft.refs or len(set(draft.refs)) != len(draft.refs):
        raise ValueError("Missing or duplicate evidence")
    if draft.missing and (draft.missing not in question or "[" in draft.missing or not draft.missing.strip()):
        raise ValueError("Unknown missing request")
    allowed = {s.ref: s for p in passages if relevant(question, p) for s in p.sentences}
    if any(ref not in allowed for ref in draft.refs):
        raise ValueError("Unknown or unrelated evidence")
    claims = [allowed[r] for r in draft.refs]
    if any(c.text.endswith("?") or INJECTION.search(c.text) for c in claims):
        raise ValueError("Invalid statement")
    # A topical heading is insufficient when the actual selections share no subject.
    if not any(terms(question) & terms(c.text + " " + c.citation) for c in claims):
        raise ValueError("Selections do not address the question")
    if draft.conflict and (not any(p.citation.startswith("[DEMO-FAQ") for p in passages)
                           or any(c.citation.startswith("[DEMO-FAQ") for c in claims)):
        raise ValueError("Use governing evidence for a conflict")
    # Keep related conditions together even if a model selects only the main rule.
    selected = set(draft.refs)
    for passage in passages:
        statements = [s.text for s in passage.sentences if s.ref in selected]
        if not statements:
            continue
        context = " ".join(statements).casefold()
        for sentence in passage.sentences:
            if sentence.ref in selected or sentence.text.endswith("?"):
                continue
            text = sentence.text.casefold()
            definition = re.match(r"(.+?) in this (?:exercise|process) (?:are|is) ", text)
            condition = text.startswith(("if ", "unless ", "except ", "when "))
            overlap = terms(context) & terms(text) - {"up", "date", "record", "ssm", "sss"}
            if (definition and definition[1] in context) or (condition and overlap):
                claims.append(sentence)
    return draft, claims
