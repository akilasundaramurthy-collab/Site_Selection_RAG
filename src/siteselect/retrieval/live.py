"""Read-only adapters. Verify the deployment before sending questions."""
import json

import httpx

from siteselect.indexing.gemini import Gemini, valid
from siteselect.indexing.plan import INDEX, MODEL, STORE, Blocked, check, digest
from siteselect.indexing.publish import index_host
from siteselect.providers.checks import failure


def verify_release(plan, host, root=STORE):
    folder = root / digest(host) / plan.namespace
    check((folder / "manifest.json").is_file() and (folder / "verified.json").is_file(),
          "Missing deployment manifest or verification receipt")
    spec = json.loads((folder / "manifest.json").read_text())["plan"]
    receipt = json.loads((folder / "verified.json").read_text())
    check(spec == dict(plan.manifest, host_hash=digest(host))
          and receipt["plan_hash"] == digest(spec) and receipt["passes"] >= 2
          and receipt["exact_fetch_count"] == len(plan.rows), "Stale deployment manifest")


class HostedReranker:
    """Only the inference endpoint is needed for previously retrieved candidates."""
    def __init__(self, client, settings):
        self.client = client
        self.key = settings.keys["PINECONE_API_KEY"]
        self.model = settings.models["PINECONE_RERANK_MODEL"]
        self.base = "https://api.pinecone.io"

    def request(self, url, payload=None):
        try:
            response = self.client.request("GET" if payload is None else "POST", url,
                headers={"Api-Key": self.key.get_secret_value(), "X-Pinecone-Api-Version": "2026-10"},
                json=payload, follow_redirects=False)
            if not response.is_success:
                raise Blocked("Pinecone: " + failure(response))
            return response.json()
        except (httpx.HTTPError, ValueError):
            raise Blocked("Pinecone transport or response error") from None

    def rerank(self, question, texts):
        try:
            data = self.request(self.base + "/rerank", {
                "model": self.model, "query": question, "documents": [{"text": t} for t in texts],
                "rank_fields": ["text"], "return_documents": False, "top_n": len(texts)})
            check(data["model"] == self.model, "Unexpected reranking model")
            ranked = data["data"]
            check(sorted(r["index"] for r in ranked) == list(range(len(texts))),
                  "Invalid reranking indices")
            return [float(r["score"]) for r in sorted(ranked, key=lambda r: r["index"])]
        except (ValueError, TypeError, KeyError, IndexError):
            raise Blocked("Invalid reranking response") from None


class Live(HostedReranker):
    def __init__(self, client, settings, plans, root=STORE):
        super().__init__(client, settings)
        check(settings.models["GEMINI_EMBEDDING_MODEL"] == MODEL, "Embedding model mismatch")
        self.gemini = Gemini(client, settings.keys["GEMINI_API_KEY"])
        info = self.request(self.base + "/indexes/" + INDEX)
        check(info["name"] == INDEX and info["status"]["ready"], "Index unavailable")
        self.host = index_host(info["host"])
        self.allowed = set()
        for plan in plans:
            verify_release(plan, self.host, root)
            self.allowed.add(plan.namespace)

    def embed(self, questions):
        return self.gemini.batch(["task: question answering | query: " + q for q in questions])

    def search(self, plan, vector, depth):
        check(plan.namespace in self.allowed and valid(vector), "Invalid release or query vector")
        data = self.request("https://" + self.host + "/query", {
            "namespace": plan.namespace, "vector": vector, "topK": depth, "includeMetadata": True,
            "includeValues": False, "filter": {"status": {"$eq": "released"},
                "fingerprint": {"$eq": plan.manifest["fingerprint"]}}})
        pairs = []
        for hit in data["matches"]:
            uid = hit["id"]
            check(uid in plan.rows and hit["metadata"] == plan.rows[uid], "Remote evidence mismatch")
            pairs.append((uid, float(hit["score"])))
        return pairs
