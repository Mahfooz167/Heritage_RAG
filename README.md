# Heritage Explorer: multilingual, trustworthy RAG for cultural heritage

A retrieval-augmented generation (RAG) prototype that answers questions about maritime exploration and
cultural-route heritage in English and Arabic, using only validated, cited sources.

Built as a prototype for the kind of application described in the UCD AGREE project
(Routes of the Great Atlantic Explorations).

## What it demonstrates
- **LLMs and Generative AI**: answer generation with an LLM, constrained to retrieved sources (Anthropic API; works without a key in extractive mode)
- **RAG, semantic search, embeddings, vector database**: multilingual sentence embeddings stored in ChromaDB, cosine-similarity retrieval
- **Multilingual NLP**: English and Arabic articles and questions share one embedding space (cross-lingual retrieval)
- **Trustworthy AI and information provenance**: every chunk keeps source URL, language and retrieval date; every claim carries a citation number; citations are validated; the system refuses when no relevant source exists
- **Evaluation**: `eval.py` reports Hit@k, MRR, per-language hit rate and refusal accuracy
- **AI application development**: Gradio web interface (`app.py`)

## Run it
```bash
pip install -r requirements.txt
python ingest.py          # downloads articles, embeds them, builds the vector database
python eval.py            # evaluates retrieval and the refusal guard
export ANTHROPIC_API_KEY=your_key   # optional: enables LLM answers; omit for extractive mode
python app.py             # opens the web app
```

## Files
`config.py` settings and topics · `ingest.py` fetch, chunk, embed, store · `rag.py` retrieve, generate, verify ·
`app.py` interface · `qa.json` + `eval.py` evaluation

## Limitations and next steps
Small corpus (Wikipedia articles). Next: add reputable heritage sources, a re-ranker, answer-faithfulness scoring, more languages.
