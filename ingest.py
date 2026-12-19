"""Fetch heritage articles, chunk them, embed them and store them in a vector database (ChromaDB).

Every chunk keeps provenance metadata (topic, language, source URL, retrieval date)
so every answer can be traced back to its source.
"""
import datetime
import requests
import chromadb
from sentence_transformers import SentenceTransformer
from config import *

HEADERS = {"User-Agent": USER_AGENT}


def wiki_api(lang, **params):
    params.update(action="query", format="json", redirects=1)
    r = requests.get(f"https://{lang}.wikipedia.org/w/api.php", params=params, headers=HEADERS, timeout=30)
    r.raise_for_status()
    return r.json()["query"]["pages"]


def fetch_page(lang, title):
    pages = wiki_api(lang, titles=title, prop="extracts|info", explaintext=1, inprop="url")
    page = next(iter(pages.values()))
    if "missing" in page or not page.get("extract"):
        return None
    return page["title"], page["extract"], page["fullurl"]


def arabic_title(en_title):
    pages = wiki_api("en", titles=en_title, prop="langlinks", lllang="ar")
    page = next(iter(pages.values()))
    links = page.get("langlinks")
    return links[0]["*"] if links else None


def chunk(text):
    paragraphs = [p.strip() for p in text.split("\n") if len(p.strip()) > 40]
    chunks, current = [], ""
    for p in paragraphs:
        if len(current) + len(p) > CHUNK_CHARS and current:
            chunks.append(current)
            current = current[-CHUNK_OVERLAP:] + " " + p
        else:
            current = (current + " " + p).strip()
    if current:
        chunks.append(current)
    return chunks


def main():
    model = SentenceTransformer(EMBED_MODEL)
    client = chromadb.PersistentClient(path=DB_DIR)
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    today = datetime.date.today().isoformat()

    for topic in TOPICS:
        for lang in LANGS:
            title = topic if lang == "en" else arabic_title(topic)
            if not title:
                print(f"[skip] no {lang} page for {topic}")
                continue
            result = fetch_page(lang, title)
            if not result:
                print(f"[warn] page not found: {lang}:{title}")
                continue
            page_title, text, url = result
            chunks = chunk(text)
            embeddings = model.encode([PASSAGE_PREFIX + c for c in chunks], normalize_embeddings=True).tolist()
            col.add(
                ids=[f"{lang}:{topic}:{i}" for i in range(len(chunks))],
                documents=chunks,
                embeddings=embeddings,
                metadatas=[{"topic": topic, "lang": lang, "title": page_title, "url": url,
                            "chunk": i, "retrieved": today} for i in range(len(chunks))],
            )
            print(f"[ok] {lang}:{page_title} -> {len(chunks)} chunks")
    print("Done. Vectors stored:", col.count())


if __name__ == "__main__":
    main()
