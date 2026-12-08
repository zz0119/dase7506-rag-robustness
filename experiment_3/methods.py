"""Paragraph BM25 for Experiment 3."""

import math
import re
from collections import Counter
from time import perf_counter

TOKEN = re.compile(r"[^\W_]+")
KS = (2, 3)
NOISE = (2, 4, 6)
K1, B = 1.2, 0.75


def tokens(text):
    return TOKEN.findall(text.casefold())


def rank(question, paragraphs):
    term_counts = [Counter(tokens(p["title"] + " " + p["text"])) for p in paragraphs]
    lengths = [sum(doc.values()) for doc in term_counts]
    average = sum(lengths) / len(lengths)
    if not average:
        return list(paragraphs)
    idf = {}
    for term in sorted(set(tokens(question))):
        frequency = sum(term in document for document in term_counts)
        idf[term] = math.log1p((len(paragraphs) - frequency + 0.5) / (frequency + 0.5))
    scores = []
    for document, length in zip(term_counts, lengths):
        norm = K1 * (1 - B + B * length / average)
        scores.append(sum(weight * document[term] * (K1 + 1) / (document[term] + norm)
                          for term, weight in idf.items() if term in document))
    # Equal scores use the input order.
    return [paragraphs[i] for i in sorted(range(len(paragraphs)), key=lambda i: -scores[i])]


def treatments(record, k_values):
    start = perf_counter()
    ordered = rank(record["question"], record["paragraphs"])
    rank_ms = (perf_counter() - start) * 1000
    yield "concat", None, record, 0.0
    yield "rank_all", None, dict(record, paragraphs=ordered), rank_ms
    for k in k_values:
        start = perf_counter()
        selected = ordered[:k]
        yield "top_k", k, dict(record, paragraphs=selected), rank_ms + (perf_counter() - start) * 1000


def trial_id(variant_id, method, k):
    return f"{variant_id}__{method}" if k is None else f"{variant_id}__{method}_{k}"
