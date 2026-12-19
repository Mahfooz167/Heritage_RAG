"""Shared settings for the Heritage RAG project."""
import os

# Multilingual embedding model: English, Arabic and 50+ other languages share one vector space,
# so an Arabic question can retrieve an English passage and vice versa.
EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

DB_DIR = "chroma_db"
COLLECTION = "heritage"

# Topics to ingest (English Wikipedia titles). Add more cultural-heritage topics here.
TOPICS = [
    "Vasco da Gama",
    "Ferdinand Magellan",
    "Christopher Columbus",
    "Henry the Navigator",
    "Age of Discovery",
    "Camino de Santiago",
]
LANGS = ["en", "ar"]  # each topic is fetched in every language that has a page

CHUNK_CHARS = 900
CHUNK_OVERLAP = 150
TOP_K = 4

# Trustworthy-AI guard: if the best retrieved passage is less similar than this,
# the system refuses instead of guessing. Tune it using eval.py.
MIN_SCORE = 0.35

LLM_MODEL = os.getenv("LLM_MODEL", "claude-sonnet-5-5")
USER_AGENT = "HeritageRAG/1.0 (research prototype; contact: ansarimahfooz167@gmail.com)"
