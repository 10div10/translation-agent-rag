"""
Style/Context DB — "what tone and register does this domain expect?"

Uses ChromaDB in embedded/persistent mode (no separate server process, no
Docker) — this is the lightest option of the three, appropriate since this
collection is small and mostly static (a handful of example passages per
domain x register). Running a server here would be overkill.
"""
import chromadb
from config import CHROMA_DIR

_client = None
_collection = None


def _get_collection():
    global _client, _collection
    if _collection is None:
        _client = chromadb.PersistentClient(path=CHROMA_DIR)
        _collection = _client.get_or_create_collection("style_examples")
    return _collection


def add_examples(examples):
    """examples: list of {"id": str, "text": str, "domain": str, "register": str, "lang": str}"""
    col = _get_collection()
    col.upsert(
        ids=[e["id"] for e in examples],
        documents=[e["text"] for e in examples],
        metadatas=[{"domain": e["domain"], "register": e["register"], "lang": e["lang"]} for e in examples],
    )
    return {"n_examples": len(examples)}


def find_style(text, domain=None, top_k=2):
    col = _get_collection()
    if col.count() == 0:
        return []
    where = {"domain": domain} if domain else None
    results = col.query(query_texts=[text], n_results=min(top_k, col.count()), where=where)
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    return [{"text": d, **m} for d, m in zip(docs, metas)]
