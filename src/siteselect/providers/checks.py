"""Single-attempt probes. Never return response bodies, headers or exception text."""
import math

import httpx

from siteselect.config import Settings


def failure(response):
    status = response.status_code
    if status in (401, 403):
        return {401: "401 authentication failed", 403: "403 access denied"}[status]
    body = response.text.lower()
    if status == 400 and "api_key_invalid" in body:
        return "400 invalid API key"
    if status == 402 or any(t in body for t in ("quota", "billing", "credit balance", "spend limit")):
        return "quota or billing limit"
    if status == 429:
        return "rate limited"
    if status in (400, 404, 422) and "model" in body:
        return "model unavailable or invalid"
    return f"HTTP {status}"


def embedding(data):
    vector = data["embedding"]["values"]
    return (isinstance(vector, list) and len(vector) == 1536
            and all(type(v) in (float, int) and math.isfinite(v) for v in vector))


def gemini_chat(data):
    parts = data["candidates"][0]["content"]["parts"]
    return any(not part.get("thought") and isinstance(part.get("text"), str)
               and part["text"].strip() for part in parts)


def chat(data):
    content = data["choices"][0]["message"]["content"]
    return isinstance(content, str) and bool(content.strip())


def probes(settings: Settings, client: httpx.Client):
    """Stop at the first failure. Use fixed hosts and isolated auth headers."""
    def bearer(name):
        return {"Authorization": "Bearer " + settings.keys[name].get_secret_value()}

    pc = {"Api-Key": settings.keys["PINECONE_API_KEY"].get_secret_value(),
          "X-Pinecone-Api-Version": "2026-10"}
    google = {"x-goog-api-key": settings.keys["GEMINI_API_KEY"].get_secret_value()}
    base = "https://generativelanguage.googleapis.com/v1beta/models/"
    models = settings.models
    messages = [{"role": "user", "content": "Reply only OK."}]
    comparison = {"contents": [{"parts": [{"text": "Reply only OK."}]}],
                  "generationConfig": {"maxOutputTokens": 64}}

    def listed(data):
        return any(m["model"] == models["PINECONE_RERANK_MODEL"] for m in data["models"])

    requests = [
        ("Pinecone index list", "https://api.pinecone.io/indexes", pc, None,
         lambda d: isinstance(d["indexes"], list), "invalid index response"),
        ("Pinecone reranker listing", "https://api.pinecone.io/models?type=rerank", pc,
         None, listed, "configured model absent"),
        ("Gemini embedding (1536 dimensions)", base + models["GEMINI_EMBEDDING_MODEL"] + ":embedContent",
         google, {"content": {"parts": [{"text": "A fictional site opens on Monday."}]},
                  "outputDimensionality": 1536}, embedding, "invalid vector or dimension"),
        ("Gemini comparison and evaluation model", base + models["GEMINI_CHAT_MODEL"] + ":generateContent",
         google, comparison, gemini_chat, "empty reply"),
        ("Mistral primary chat", "https://api.mistral.ai/v1/chat/completions",
         bearer("MISTRAL_API_KEY"), {"model": models["MISTRAL_CHAT_MODEL"],
         "messages": messages, "max_tokens": 16}, chat, "empty reply"),
    ]
    for label, url, headers, payload, validate, invalid in requests:
        try:
            response = client.request("GET" if payload is None else "POST", url,
                                      headers=headers, json=payload, follow_redirects=False)
            if not response.is_success:
                error = failure(response)
            else:
                error = None if validate(response.json()) else invalid
        except httpx.TimeoutException:
            error = "timeout"
        except httpx.RequestError:
            error = "network or transport failure"
        except (ValueError, TypeError, KeyError, IndexError):
            error = "invalid request or response format"
        except Exception:
            error = "unexpected client error"
        yield label, error
        if error:
            return
