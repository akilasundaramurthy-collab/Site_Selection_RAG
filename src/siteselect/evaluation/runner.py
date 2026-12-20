"""Separate the question-only execution boundary from the reference-aware scorer."""
import json
from time import perf_counter

import httpx

from siteselect.generation.evidence import Evidence
from siteselect.indexing.plan import immutable
from .scoring import score


class Recorder:
    def __init__(self, retriever):
        self.retriever = retriever
        self.plan = retriever.plan
        self.trace = None

    def search(self, question):
        self.trace = self.retriever.search(question)
        return self.trace


class TimedTransport(httpx.BaseTransport):
    def __init__(self, journal):
        self.inner = httpx.HTTPTransport(retries=0, trust_env=False)
        self.journal = journal

    def handle_request(self, request):
        try:
            response = self.inner.handle_request(request)
            response.read()
            return response
        except httpx.TimeoutException:
            self.journal.timeout = True
            raise

    def close(self):
        self.inner.close()


class Runner:
    def __init__(self, recorder, assistant=None, judge=None):
        self.recorder = recorder
        self.evidence = Evidence(recorder)
        self.assistant = assistant
        self.judge = judge

    def execute(self, question):
        # No dataset row, reference answer or target is passed into this method.
        self.recorder.trace = None
        start = perf_counter()
        answer, passages = None, []
        row = dict(behavior="retrieval", actual_answer="", cited_source_ids=[], claims=[],
                   retrieval_ms=None, rerank_ms=None, generation_ms=None, validation_ms=None,
                   technical_error="", timeout=False)
        try:
            if self.assistant is None:
                trace = self.recorder.search(question)
                passages = self.evidence.collect(trace)
                rerank = trace.timings_ms.get("rerank", 0)
                row.update(retrieval_ms=trace.timings_ms["total"] - rerank, rerank_ms=rerank)
            else:
                result = self.assistant.ask(question)
                answer, = result.answers.values()
                passages = result.sources
                row.update(behavior=answer.behavior, actual_answer=answer.answer,
                           cited_source_ids=list(dict.fromkeys(c.citation for c in answer.claims)),
                           claims=[c.model_dump() for c in answer.claims], attempts=answer.attempts,
                           retrieval_ms=result.timings_ms["retrieval"], rerank_ms=result.timings_ms["rerank"],
                           generation_ms=answer.generation_ms, validation_ms=answer.validation_ms)
                if answer.behavior == "error":
                    row["technical_error"] = "generation" if answer.attempts else "retrieval"
        except Exception as exc:
            row.update(behavior="error", technical_error=type(exc).__name__,
                       timeout=isinstance(exc, (TimeoutError, httpx.TimeoutException)))
        row["latency_seconds"] = perf_counter() - start
        trace = self.recorder.trace
        hits = trace.results if trace else []
        row.update(retrieved_chunk_ids_in_order=[h.uid for h in hits],
                   retrieved=[dict(id=h.uid, text=h.metadata["text"], scores=h.scores,
                                   ranks=h.ranks, eligible=h.metadata.get("eligible_citations", []))
                              for h in hits],
                   rerank_status=trace.rerank_status if trace else "not run")
        if row["rerank_status"].startswith("baseline retained"):
            row["technical_error"] = row["technical_error"] or "reranking unavailable"
        return row, passages, answer


def run_cases(journal, config, cases, runner):
    rows = []
    for case in cases:
        key = case["id"]
        path = journal.item(key)
        if path.exists():
            rows.append(json.loads(path.read_text()))
            continue
        journal.current, journal.timeout = key, False
        before = journal.requests
        raw, passages, answer = runner.execute(case["question"])
        raw.update(id=key, run_id=config["run_id"], split=config["split"], mode=config["mode"],
                   question=case["question"], category=case["category"])
        row = score(raw, case, passages, answer, runner.judge)
        row["timeout"] |= journal.timeout
        row["requests"] = journal.requests - before
        immutable(path, row)
        rows.append(row)
    return journal.finish(rows)
