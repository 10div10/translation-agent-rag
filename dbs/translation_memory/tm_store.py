"""
Translation Memory DB — "has this (or something very similar) been translated before?"

Uses FAISS with IVF-PQ (product quantization) once the corpus is large enough to
benefit from compression. This is the DB most likely to grow large over time, so
it's the one where space-efficiency matters most:
- Flat index: 384 floats * 4 bytes = 1536 bytes/vector
- IVF-PQ (m=8, nbits=8): ~8 bytes/vector -> ~190x smaller

For small corpora (< ~2000 pairs, common while you're building this out) IVF-PQ
recall is unstable, so we transparently fall back to a flat index and only
upgrade once you have enough data. This tradeoff is intentional and worth
mentioning in your README as a "known limitation".
"""
import json
import os
import faiss
import numpy as np

from config import (
    TM_INDEX_PATH, TM_META_PATH, EMBEDDING_DIM,
    IVF_NLIST, PQ_M, PQ_NBITS, TM_SIMILARITY_THRESHOLD,
)
from embeddings import embed

MIN_VECTORS_FOR_IVFPQ = max(IVF_NLIST * 40, 2000)  # FAISS needs ~40x nlist training points to be stable


def _load_meta():
    if not os.path.exists(TM_META_PATH):
        return []
    with open(TM_META_PATH, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _save_meta(meta):
    os.makedirs(os.path.dirname(TM_META_PATH), exist_ok=True)
    with open(TM_META_PATH, "w", encoding="utf-8") as f:
        for row in meta:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_index(pairs):
    """
    pairs: list of dicts {"source": str, "target": str, "src_lang": str, "tgt_lang": str}
    Rebuilds the index from scratch. Call this from a one-off script when you add
    a new batch of translation memory.
    """
    if not pairs:
        raise ValueError("No pairs provided")

    vecs = embed([p["source"] for p in pairs])
    n = len(pairs)

    if n >= MIN_VECTORS_FOR_IVFPQ:
        quantizer = faiss.IndexFlatIP(EMBEDDING_DIM)
        index = faiss.IndexIVFPQ(quantizer, EMBEDDING_DIM, IVF_NLIST, PQ_M, PQ_NBITS)
        index.train(vecs)
        index.add(vecs)
        index.nprobe = 8
    else:
        # Flat fallback: exact search, fine at small scale, no compression needed yet
        index = faiss.IndexFlatIP(EMBEDDING_DIM)
        index.add(vecs)

    os.makedirs(os.path.dirname(TM_INDEX_PATH), exist_ok=True)
    faiss.write_index(index, TM_INDEX_PATH)
    _save_meta(pairs)
    return {"n_vectors": n, "index_type": type(index).__name__}


def add_pair(source, target, src_lang, tgt_lang):
    """Append one new translated pair and rebuild. Fine for occasional additions;
    for bulk loading use build_index() directly."""
    meta = _load_meta()
    meta.append({"source": source, "target": target, "src_lang": src_lang, "tgt_lang": tgt_lang})
    return build_index(meta)


def query(source_text, top_k=1):
    """Returns best match dict + similarity score, or None if no index / no hit above threshold."""
    if not os.path.exists(TM_INDEX_PATH):
        return None
    index = faiss.read_index(TM_INDEX_PATH)
    meta = _load_meta()
    if index.ntotal == 0:
        return None

    q = embed(source_text).reshape(1, -1)
    scores, ids = index.search(q, top_k)
    best_score, best_id = float(scores[0][0]), int(ids[0][0])
    if best_id == -1 or best_score < TM_SIMILARITY_THRESHOLD:
        return None
    result = dict(meta[best_id])
    result["similarity"] = best_score
    return result
