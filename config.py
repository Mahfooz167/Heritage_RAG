"""Shared settings for the Heritage RAG project."""
import os

# Multilingual retrieval model (e5): English, Arabic and 90+ other languages share one vector space,
# so an Arabic question can retrieve an English passage and vice versa.
EMBED_MODEL = "intfloat/multilingual-e5-small"
QUERY_PREFIX = "query: "      # e5 models are trained with these prefixes
PASSAGE_PREFIX = "passage: "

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
TOP_K = 5

# Trustworthy-AI guard: if the best retrieved passage is less similar than this,
# the system refuses instead of guessing. Tune it using eval.py.
MIN_SCORE = 0.80  # e5 scores are higher than other models; eval.py suggests a value

LLM_MODEL = os.getenv("LLM_MODEL", "claude-sonnet-5-5")
USER_AGENT = "HeritageRAG/1.0 (research prototype; contact: ansarimahfooz167@gmail.com)"
