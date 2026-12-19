# Heritage Explorer

A small multilingual (English/Arabic) RAG prototype. You ask a question about maritime exploration; it answers with numbered citations to the source passages, or refuses if nothing relevant is found.

I built it as hands-on practice with RAG, multilingual embeddings and source-grounded answers.

## How it works
1. `ingest.py` downloads English and Arabic Wikipedia articles for 6 topics (12 pages), splits them into 722 chunks, embeds them with `intfloat/multilingual-e5-small` and stores them in ChromaDB with metadata (topic, language, URL, retrieval date).
2. `rag.py` embeds the question and retrieves the top 5 chunks by cosine similarity. If the best score is below `MIN_SCORE` (0.83) it refuses. Otherwise an LLM (Anthropic API) answers using only those passages and cites them as [n]. Without an API key it shows the best passage instead.
3. A simple check confirms every citation number points to a retrieved passage. It does not check that the claim itself is supported.
4. `app.py` is a Gradio interface.

## Results (8 test questions, see `qa.json`)
- Retrieval Hit@5: 6/6, MRR 0.81 (English 4/4, Arabic 2/2)
- Refusal of out-of-scope questions: 2/2
- My first embedding model (`paraphrase-multilingual-MiniLM`) scored only 2/6, because it is trained to match similar sentences, not to find answers. Switching to a retrieval model (e5, which needs "query:"/"passage:" prefixes) fixed it.

## Limitations
- The test set is tiny and I tuned the threshold on the same questions, so these numbers are indicative, not a benchmark. Only 2 Arabic questions.
- The sources are Wikipedia, not peer-reviewed material.
- The citation check is shallow and there is no answer-faithfulness evaluation.

## Run
pip install -r requirements.txt
python ingest.py
python eval.py
python app.py
(Optional: set ANTHROPIC_API_KEY for LLM answers.)

## Development note
I developed this with AI assistance (Claude), then ran the pipeline, evaluated it, and tuned the model and threshold myself.

## Next steps
Better sources (heritage archives), a re-ranker, faithfulness evaluation, more languages and a larger test set.
