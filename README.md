# Heritage Explorer

A small multilingual (English/Arabic) RAG prototype for cultural-heritage questions. You ask about maritime exploration; it retrieves the most relevant source passages and answers with numbered citations and links, or refuses when nothing relevant is found.

I built it as hands-on practice with retrieval-augmented generation, multilingual embeddings, source provenance and evaluation.

![Architecture](architecture.png)

## Demo (retrieval-only mode, no API key)

**English question, with cited sources and similarity scores:**

![English demo](demo.png.png)

**Arabic question (cross-lingual retrieval):**

![Arabic demo](demo_arabic.png.png)

**Out-of-scope question, correctly refused:**

![Refusal demo](demo_refusal.png.png)

## How it works

1. **Ingest** (`ingest.py`): downloads English and Arabic Wikipedia articles for 6 topics (12 pages), splits them into 722 chunks, embeds them with `intfloat/multilingual-e5-small` and stores them in ChromaDB. Each chunk keeps its topic, language, source URL and retrieval date.
2. **Retrieve** (`rag.py`): embeds the question and returns the top 5 chunks by cosine similarity. English and Arabic share one embedding space, so a question in one language can find passages in the other.
3. **Refuse or answer**: if the best similarity score is below `MIN_SCORE` (0.83), the system refuses. Otherwise it answers with numbered citations [n] that link to the sources.
   - With an `ANTHROPIC_API_KEY` set, an LLM writes the answer using only the retrieved passages.
   - Without a key (as in the demo above), it shows the best matching passage with its citation.
4. **Citation check**: every citation number is checked to point to a retrieved passage. This does not verify that the claim itself is supported.
5. **Interface** (`app.py`): a Gradio web app.

## Evaluation

Test set: 8 questions in `qa.json` (4 English and 2 Arabic in-scope, 2 out-of-scope). Run with `python eval.py`.

| Metric | Result |
|---|---|
| Retrieval Hit@5 | 6/6 |
| MRR | 0.81 |
| English / Arabic hits | 4/4 and 2/2 |
| Out-of-scope questions refused | 2/2 |

My first embedding model (`paraphrase-multilingual-MiniLM`) scored only 2/6. It is trained to match similar sentences, not to find answers to questions. Switching to a retrieval-trained model (`multilingual-e5`, which needs "query:" and "passage:" prefixes) fixed it. The refusal threshold was then set from the evaluation scores.

## Limitations

- The test set is tiny, and the threshold was tuned on the same questions, so the numbers are indicative, not a benchmark. Only 2 questions are in Arabic.
- The evaluation measures retrieval and refusal only. The optional LLM answering mode is implemented but not evaluated, and the demo uses the retrieval-only mode.
- The sources are Wikipedia, not peer-reviewed or archival heritage material.
- The citation check is shallow, and there is no answer-faithfulness evaluation.

## Run it

```bash
pip install -r requirements.txt
python ingest.py     # builds the vector database
python eval.py       # runs the evaluation
python app.py        # starts the web app
```

Optional: set `ANTHROPIC_API_KEY` to enable LLM-written answers.

## Files

`config.py` settings and topics | `ingest.py` fetch, chunk, embed, store | `rag.py` retrieve, refuse or answer, check citations | `app.py` interface | `qa.json` and `eval.py` evaluation

## Development note

I developed this with AI assistance (Claude), then ran the pipeline, evaluated it, and tuned the embedding model and refusal threshold myself.

## Next steps

Better sources (heritage archives), a re-ranker, answer-faithfulness evaluation, more languages and a larger test set.
