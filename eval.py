"""Evaluate retrieval quality and the refusal guard on qa.json.

Metrics: Hit@k, MRR (retrieval), per-language hit rate, and refusal accuracy on out-of-scope
questions. It also prints a suggested MIN_SCORE (the refusal threshold) for config.py.
Edit qa.json to add your own test questions.
"""
import json
from rag import retrieve
from config import *

qa = json.load(open("qa.json", encoding="utf-8"))
in_scope = [q for q in qa if q["expected_topic"]]
out_scope = [q for q in qa if not q["expected_topic"]]

hits_at_k, rr, per_lang, in_best = 0, 0.0, {}, []
for q in in_scope:
    hits = retrieve(q["question"], TOP_K)
    topics = [h["topic"] for h in hits]
    in_best.append(hits[0]["score"])
    ok = q["expected_topic"] in topics
    hits_at_k += ok
    rr += 1 / (topics.index(q["expected_topic"]) + 1) if ok else 0
    per_lang.setdefault(q["lang"], []).append(ok)
    print(("PASS " if ok else "FAIL ") + f"[{q['lang']}] {q['question']}")
    print(f"      best score {hits[0]['score']}, top topics: {topics}")

refused, out_best = 0, []
for q in out_scope:
    best = retrieve(q["question"], 1)[0]["score"]
    out_best.append(best)
    ok = best < MIN_SCORE
    refused += ok
    print(("PASS " if ok else "FAIL ") + f"[refusal] {q['question']} (best score {best})")

print(f"\nHit@{TOP_K}: {hits_at_k}/{len(in_scope)}   MRR: {rr/len(in_scope):.2f}")
for lang, r in per_lang.items():
    print(f"  {lang}: {sum(r)}/{len(r)}")
print(f"Refusal accuracy (out-of-scope): {refused}/{len(out_scope)}")

lo, hi = max(out_best), min(in_best)
if lo < hi:
    print(f"\nSuggested MIN_SCORE: {round((lo + hi) / 2, 2)}  (out-of-scope max {lo}, in-scope min {hi})")
else:
    print(f"\nNo clean threshold: out-of-scope max {lo} >= in-scope min {hi}. Add more test questions.")
