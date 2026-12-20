"""Externally supplied Gemini Embedding 2 vectors, one vector per request item."""
import math
import httpx

from siteselect.providers.checks import failure
from .plan import BATCH, DIM, MODEL, Blocked, check


def valid(values):
    return (isinstance(values, list) and len(values) == DIM
            and all(type(x) in (int, float) and math.isfinite(x) for x in values)
            and any(values))


class Gemini:
    def __init__(self, client: httpx.Client, key):
        self.client = client
        self.key = key

    def batch(self, texts):
        check(0 < len(texts) <= BATCH, "Invalid Gemini batch size")
        model = "models/" + MODEL
        result = self.client.post(
            f"https://generativelanguage.googleapis.com/v1beta/{model}:batchEmbedContents",
            headers={"x-goog-api-key": self.key.get_secret_value()},
            json={"requests": [{"model": model, "content": {"parts": [{"text": t}]},
                                "outputDimensionality": DIM} for t in texts]})
        if not result.is_success:
            raise Blocked("Gemini: " + failure(result))
        vectors = [item["values"] for item in result.json()["embeddings"]]
        check(len(vectors) == len(texts) and all(map(valid, vectors)), "Invalid Gemini vectors")
        return vectors

    def query(self, text):
        return self.batch([f"task: question answering | query: {text}"])[0]
