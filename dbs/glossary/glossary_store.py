"""
Glossary / Terminology DB — "how should this specific term be translated?"

Deliberately NOT compressed or IVF-clustered: glossaries are small (hundreds to
low-thousands of entries), so a flat FAISS index is already fast and exact.
Adding IVF-PQ here would only hurt recall for no space benefit — a good example
of matching index choice to data scale rather than reusing the same setup
everywhere.

Retrieval here is a two-stage filter, which is cheap and precise:
1. Keyword substring match (catches exact term mentions, e.g. brand names)
2. Embedding similarity as a fallback for paraphrased/inflected mentions
"""
import json
import os
import faiss

from config import GLOSSARY_INDEX_PATH, GLOSSARY_META_PATH, EMBEDDING_DIM
from embeddings import embed


def _load_meta():
    if not os.path.exists(GLOSSARY_META_PATH):
        return []
    with open(GLOSSARY_META_PATH, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_index(entries):
    """entries: list of {"term": str, "translation": str, "domain": str, "lang_pair": str}"""
    if not entries:
        raise ValueError("No entries provided")
    vecs = embed([e["term"] for e in entries])
    index = faiss.IndexFlatIP(EMBEDDING_DIM)
    index.add(vecs)

    os.makedirs(os.path.dirname(GLOSSARY_INDEX_PATH), exist_ok=True)
    faiss.write_index(index, GLOSSARY_INDEX_PATH)
    with open(GLOSSARY_META_PATH, "w", encoding="utf-8") as f:
        for row in entries:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"n_entries": len(entries)}


def find_terms(text, domain=None, top_k_per_query=3, sim_threshold=0.75):
    """Returns list of glossary hits relevant to `text`. Cheap keyword pass first,
    embedding pass second, deduped by term."""
    meta = _load_meta()
    if not meta:
        return []

    hits = {}

    # Stage 1: keyword substring match (case-insensitive)
    lower_text = text.lower()
    for row in meta:
        if domain and row.get("domain") not in (domain, "general"):
            continue
        if row["term"].lower() in lower_text:
            hits[row["term"]] = row

    # Stage 2: embedding similarity, catches paraphrases keyword match misses
    if os.path.exists(GLOSSARY_INDEX_PATH):
        index = faiss.read_index(GLOSSARY_INDEX_PATH)
        q = embed(text).reshape(1, -1)
        scores, ids = index.search(q, min(top_k_per_query, index.ntotal))
        for score, idx in zip(scores[0], ids[0]):
            if idx == -1 or score < sim_threshold:
                continue
            row = meta[idx]
            if domain and row.get("domain") not in (domain, "general"):
                continue
            hits.setdefault(row["term"], row)

    return list(hits.values())
