"""
Central config. Everything here uses free tools:
- Groq API free tier for the LLM (Llama 3.3 70B)
- sentence-transformers (BGE-small, local, no cost) for embeddings
- FAISS (open source, local) for translation memory + glossary
- ChromaDB (open source, embedded/local) for style examples
"""
import os
from dotenv import load_dotenv

load_dotenv(override=True)

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = "llama-3.3-70b-versatile"

# BGE-small: ~33M params, light enough for 8GB RAM machines, runs on CPU
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TM_INDEX_PATH = os.path.join(BASE_DIR, "dbs", "translation_memory", "tm.faiss")
TM_META_PATH = os.path.join(BASE_DIR, "dbs", "translation_memory", "tm_meta.jsonl")
GLOSSARY_INDEX_PATH = os.path.join(BASE_DIR, "dbs", "glossary", "glossary.faiss")
GLOSSARY_META_PATH = os.path.join(BASE_DIR, "dbs", "glossary", "glossary_meta.jsonl")
CHROMA_DIR = os.path.join(BASE_DIR, "dbs", "style_examples", "chroma_db")

# Routing thresholds (tune based on eval/ results)
TM_SIMILARITY_THRESHOLD = 0.85   # cosine sim above this = reuse translation memory
GLOSSARY_MIN_TERMS = 1           # if >=1 glossary term detected, fetch it
SHORT_TEXT_WORD_LIMIT = 6        # below this, skip retrieval entirely (pure speed path)

# FAISS IVF-PQ params (space-efficient index for translation memory)
# Only kicks in once TM has enough vectors; falls back to flat index when small
IVF_NLIST = 50          # number of clusters
PQ_M = 8                # number of sub-quantizers (must divide EMBEDDING_DIM)
PQ_NBITS = 8            # bits per sub-quantizer code

MAX_CRITIC_RETRIES = 2
