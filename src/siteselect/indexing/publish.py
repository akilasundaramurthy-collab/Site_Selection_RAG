"""Bounded publication with full evidence checks and no implicit overwrite."""
import json
import re
import time

from pinecone import ServerlessSpec

from .gemini import valid
from .plan import BATCH, DIM, INDEX, SPEC, STORE, Blocked, check, digest, immutable, timestamp


def index_host(value):
    """Accept the SDK's HTTPS URL or a bare Pinecone DNS name."""
    host = value.removeprefix("https://").removesuffix("/")
    check(re.fullmatch(r"(?:[A-Za-z0-9-]+\.)+pinecone\.io", host),
          "Unexpected Pinecone host")
    return host


def inspect_index(pc, create=False):
    if INDEX not in pc.list_indexes().names():
        if not create:
            print("Dedicated index absent")
            return None
        pc.create_index(name=INDEX, spec=ServerlessSpec(**SPEC), dimension=DIM,
                        metric="cosine", vector_type="dense", timeout=-1)
        print("Dedicated index creation requested", flush=True)
    for attempt in range(16):
        if attempt:
            time.sleep(3)
        info = pc.describe_index(INDEX)
        location = info.spec.serverless
        check(info.name == INDEX and info.dimension == DIM and info.metric == "cosine"
              and info.vector_type == "dense" and not info.embed and location
              and (location.read_capacity or {}).get("mode", "OnDemand") == "OnDemand"
              and location.cloud == SPEC["cloud"] and location.region == SPEC["region"],
              "Incompatible existing index. No changes made to it.")
        if info.status.ready:
            host = index_host(info.host)
            print("Dedicated index compatible and ready", flush=True)
            return host
    raise Blocked("Index readiness timed out")


def groups(ids):
    for i in range(0, len(ids), BATCH):
        yield ids[i:i + BATCH]


def counts(index):
    return {k: v.vector_count for k, v in index.describe_index_stats().namespaces.items()}


def fetched(index, plan):
    found = set()
    for ids in groups(list(plan.rows)):
        records = index.fetch(ids=ids, namespace=plan.namespace).vectors
        for uid, row in records.items():
            check(uid in ids and row.id == uid and row.metadata == plan.rows[uid]
                  and valid(row.values), "Fetched vector or exact evidence mismatch")
            found.add(uid)
    return found


def verify(index, plan, wait):
    expected = len(plan.rows)
    for attempt in range(12 if wait else 1):
        if attempt:
            time.sleep(2)
        count = counts(index).get(plan.namespace, 0)
        check(count <= expected, "Unexpected extra vectors")
        if count == expected and len(fetched(index, plan)) == expected:
            print(plan.namespace, count, "unique IDs and exact text/metadata verified", flush=True)
            return
    raise Blocked("Count or fetch verification incomplete")


def publish(index, host, plans, gemini, root=STORE, write=False):
    folder = root / digest(host)
    inventory = counts(index)
    pending = []
    # Check both namespaces before sending any document to Gemini.
    for plan in plans:
        ns = plan.namespace
        path = folder / ns / "manifest.json"
        spec = dict(plan.manifest, host_hash=digest(host))
        if path.exists():
            check(json.loads(path.read_text())["plan"] == spec, "Incompatible local manifest")
        else:
            check(ns not in inventory, "Existing namespace without matching local manifest")
        count = inventory.get(ns, 0)
        found = fetched(index, plan) if count else set()
        check(count == len(found), "Unrecognized IDs or inconsistent namespace stats")
        receipt = path.with_name("verified.json")
        if receipt.exists():
            check(len(found) == len(plan.rows), "Previously verified namespace has changed")
        missing = [uid for uid in plan.rows if uid not in found]
        print(ns, len(found), "verified existing records,", len(missing), "missing", flush=True)
        pending.append((plan, path, spec, missing))

    if not write:
        return
    for plan, path, spec, missing in pending:
        if not path.exists():
            immutable(path, {"created_at": timestamp(), "plan": spec})
        for group in groups(list(plan.rows)):
            batch = [uid for uid in group if uid in missing]
            if not batch:
                continue
            texts = [spec["document_format"].format(title=plan.rows[i]["title"],
                                                     content=plan.rows[i]["text"]) for i in batch]
            cache = path.parent / (digest(group) + ".json")
            if cache.exists():
                cached = json.loads(cache.read_text())
                check(cached["hash"] == digest(cached["vectors"]), "Damaged embedding cache")
                vectors = [cached["vectors"][uid] for uid in batch]
            else:
                vectors = gemini.batch(texts)
                mapped = dict(zip(batch, vectors, strict=True))
                immutable(cache, {"vectors": mapped, "hash": digest(mapped)})
            check(len(vectors) == len(batch) and all(map(valid, vectors)), "Bad vector cache")
            rows = [{"id": uid, "values": vector, "metadata": plan.rows[uid]}
                    for uid, vector in zip(batch, vectors, strict=True)]
            response = index.upsert(vectors=rows, namespace=plan.namespace, show_progress=False)
            check(response.upserted_count == len(rows), "Upsert count mismatch")
            print(plan.namespace, "upserted", len(rows), flush=True)
        verify(index, plan, wait=bool(missing))
    for plan, path, spec, _ in pending:
        verify(index, plan, wait=False)
        receipt = path.with_name("verified.json")
        if not receipt.exists():
            immutable(receipt, {"verified_at": timestamp(), "plan_hash": digest(spec),
                                "exact_fetch_count": len(plan.rows), "passes": 2})
    print("Both verification passes complete")
