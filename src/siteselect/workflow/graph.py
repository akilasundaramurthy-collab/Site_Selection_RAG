"""One retrieval per question, with a shared evidence set for model comparisons."""
from time import perf_counter
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context
from pydantic import BaseModel, Field

from siteselect.generation.evidence import (
    CLARIFY, NOT_FOUND, SCOPE, UNVERIFIED, Claim, Evidence, Passage, relevant, route, validate)
from siteselect.generation.models import VERSION, messages


class Answer(BaseModel):
    behavior: Literal["answer", "clarify", "refuse", "error"]
    answer: str
    model: str
    prompt_version: str = VERSION
    claims: list[Claim] = Field(default_factory=list)
    missing: str = ""
    attempts: int = 0
    generation_ms: float = 0
    validation_ms: float = 0


class Result(BaseModel):
    question: str
    answers: dict[str, Answer]
    sources: list[Passage]
    timings_ms: dict[str, float]
    rerank_status: str


class State(TypedDict, total=False):
    question: str
    route: str
    sources: list[Passage]
    raw: dict[str, str]
    attempts: dict[str, int]
    answers: dict[str, Answer]
    elapsed: dict[str, float]
    generation: dict[str, float]
    validation: dict[str, float]
    rerank_status: str


def ms(start):
    return (perf_counter() - start) * 1000


def normalize(state):
    question = " ".join(state["question"].split())
    return {"question": question, "route": route(question)}


def build_graph(retriever, models):
    evidence = Evidence(retriever)

    def retrieve(state):
        start = perf_counter()
        try:
            trace = retriever.search(state["question"])
            passages = evidence.collect(trace)
        except Exception:
            return {"route": "error", "elapsed": {"retrieval": ms(start)}}
        rerank = trace.timings_ms.get("rerank", 0)
        return {"sources": passages, "rerank_status": trace.rerank_status,
                "elapsed": {"retrieval": ms(start) - rerank, "rerank": rerank}}

    def assess(state):
        if state["route"] == "error":
            return {"route": "error"}
        sufficient = any(relevant(state["question"], p) for p in state["sources"])
        return {"route": "generate" if sufficient else "missing"}

    def fallback(state):
        behavior, text = {
            "clarify": ("clarify", CLARIFY), "refuse": ("refuse", SCOPE),
            "missing": ("refuse", NOT_FOUND),
            "error": ("error", "Retrieval or source verification failed. Please retry later.")
        }[state["route"]]
        return {"answers": {name: Answer(behavior=behavior, answer=text, model=model.model_id)
                            for name, model in models.items()}}

    def generate(state):
        answers = dict(state.get("answers", {}))
        attempts = dict(state.get("attempts", {}))
        elapsed = dict(state.get("generation", {}))
        raw = {}
        for name, model in models.items():
            if name in answers:
                continue
            start = perf_counter()
            attempts[name] = attempts.get(name, 0) + 1
            try:
                prompt = messages(state["question"], state["sources"], attempts[name] > 1)
                raw[name] = model.invoke(prompt).content
            except Exception:
                answers[name] = Answer(behavior="error", model=model.model_id,
                                       answer="Answer service unavailable. Please retry later.")
            elapsed[name] = elapsed.get(name, 0) + ms(start)
        return {"answers": answers, "attempts": attempts, "generation": elapsed, "raw": raw}

    def verify(state):
        answers = dict(state["answers"])
        elapsed = dict(state.get("validation", {}))
        for name, raw in state["raw"].items():
            start = perf_counter()
            model = models[name].model_id
            try:
                draft, claims = validate(raw, state["question"], state["sources"])
                text = CLARIFY if draft.behavior == "clarify" else NOT_FOUND
                if claims:
                    lines = ["Based on fictional training material."]
                    lines.extend(f"{c.text} {c.citation}" for c in claims)
                    if draft.missing:
                        lines.append(f'No supporting information found for “{draft.missing}”.')
                    if draft.conflict:
                        lines.append("The FAQ conflicts with governing material. Check with the Demo Knowledge Owner.")
                    labels = list(dict.fromkeys(c.citation for c in claims))
                    if len(labels) > 1:
                        lines.append("Sources " + " ".join(labels))
                    text = "\n".join(lines)
                answers[name] = Answer(behavior=draft.behavior, answer=text, model=model,
                                       claims=claims, missing=draft.missing)
            except ValueError:
                if state["attempts"][name] >= 2:
                    answers[name] = Answer(behavior="refuse", answer=UNVERIFIED, model=model)
            elapsed[name] = elapsed.get(name, 0) + ms(start)
        return {"answers": answers, "validation": elapsed, "raw": {}}

    graph = StateGraph(State)
    for name, node in (("normalize", normalize), ("retrieve", retrieve), ("assess", assess),
                       ("fallback", fallback), ("generate", generate), ("validate", verify),
                       ("repair", generate)):
        graph.add_node(name, node)
    graph.add_edge(START, "normalize")
    graph.add_conditional_edges("normalize", lambda s: s["route"],
                                {"retrieve": "retrieve", "clarify": "fallback", "refuse": "fallback"})
    graph.add_edge("retrieve", "assess")
    graph.add_conditional_edges("assess", lambda s: s["route"],
                                {"generate": "generate", "missing": "fallback", "error": "fallback"})
    graph.add_edge("generate", "validate")
    graph.add_conditional_edges("validate", lambda s: "repair" if len(s["answers"]) < len(models) else END,
                                ["repair", END])
    graph.add_edge("repair", "validate")
    graph.add_edge("fallback", END)
    return graph.compile()


class Assistant:
    def __init__(self, retriever, primary, comparison=None, *, primary_name="mistral"):
        models = {primary_name: primary}
        if comparison is not None:
            models["gemini"] = comparison
        self.graph = build_graph(retriever, models)

    def ask(self, question):
        start = perf_counter()
        with tracing_context(enabled=False):
            state = self.graph.invoke({"question": question})
        answers = {}
        for name, answer in state["answers"].items():
            answers[name] = answer.model_copy(update={
                "attempts": state.get("attempts", {}).get(name, 0),
                "generation_ms": state.get("generation", {}).get(name, 0),
                "validation_ms": state.get("validation", {}).get(name, 0)})
        times = {"retrieval": 0, "rerank": 0, **state.get("elapsed", {}),
                 "generation": sum(a.generation_ms for a in answers.values()),
                 "validation": sum(a.validation_ms for a in answers.values()), "total": ms(start)}
        return Result(question=state["question"], answers=answers, sources=state.get("sources", []),
                      timings_ms=times, rerank_status=state.get("rerank_status", "not run"))
