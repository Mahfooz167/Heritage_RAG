"""Retrieval-Augmented Generation with provenance and a refusal guard."""
import os
import re
import chromadb
from sentence_transformers import SentenceTransformer
from config import *

_model = None
_col = None


def _load():
    global _model, _col
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL)
        _col = chromadb.PersistentClient(path=DB_DIR).get_collection(COLLECTION)
    return _model, _col


def retrieve(query, k=TOP_K):
    """Semantic search: embed the query, return the k nearest chunks with similarity scores."""
    model, col = _load()
    emb = model.encode([QUERY_PREFIX + query], normalize_embeddings=True).tolist()
    res = col.query(query_embeddings=emb, n_results=k)
    hits = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        hits.append({"text": doc, "score": round(1 - dist, 3), **meta})
    return hits


SYSTEM = (
    "You answer questions about cultural heritage using ONLY the numbered sources provided. "
    "Cite every claim with its source number like [1]. Answer in the same language as the question. "
    "If the sources do not contain the answer, say you do not have validated information. Never add outside facts."
)


def _generate(question, hits):
    sources = "\n\n".join(f"[{i+1}] ({h['title']}, {h['lang']}) {h['text']}" for i, h in enumerate(hits))
    if not os.getenv("ANTHROPIC_API_KEY"):
        # Extractive fallback (no LLM): show the best passage with its citation.
        return f"{hits[0]['text']} [1]"
    import anthropic
    client = anthropic.Anthropic()
    msg = client.messages.create(
        model=LLM_MODEL, max_tokens=600, system=SYSTEM,
        messages=[{"role": "user", "content": f"Sources:\n{sources}\n\nQuestion: {question}"}],
    )
    return msg.content[0].text


def answer(question):
    """Return a dict: answer text, sources used, and trust checks."""
    hits = retrieve(question)
    best = hits[0]["score"] if hits else 0
    if best < MIN_SCORE:
        return {"answer": "I do not have validated information on this in my sources.",
                "sources": [], "refused": True, "best_score": best, "citations_valid": True}
    text = _generate(question, hits)
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
    valid = bool(cited) and all(1 <= n <= len(hits) for n in cited)  # every citation points to a real source
    return {"answer": text, "sources": hits, "refused": False, "best_score": best, "citations_valid": valid}
