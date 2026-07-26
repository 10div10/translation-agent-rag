"""
Single shared embedding model instance. Loaded lazily so importing this
module doesn't cost anything until you actually embed something.
"""
from functools import lru_cache
import numpy as np
from config import EMBEDDING_MODEL


@lru_cache(maxsize=1)
def _get_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBEDDING_MODEL)


def embed(texts):
    """Embed a string or list of strings. Returns np.float32 array, L2-normalized
    (so inner product == cosine similarity, which FAISS IndexFlatIP / IVF-PQ expect)."""
    single = isinstance(texts, str)
    if single:
        texts = [texts]
    model = _get_model()
    vecs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    vecs = np.asarray(vecs, dtype="float32")
    return vecs[0] if single else vecs
