"""Document-local lexical and semantic ranking."""

import math
import re
from collections import Counter
from collections.abc import Callable

from bench.data import Document, Evidence


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def retrieve(
    doc: Document, mode: str = "lexical", embed: Callable | None = None, k: int = 8,
) -> list[Evidence]:
    if mode == "document":
        table = [item for item in doc.evidence if item.cells]
        prose = [item for item in doc.evidence if not item.cells]
        return list((table + prose)[:k])
    terms = Counter(words(doc.question))
    corpus = [Counter(words(item.text)) for item in doc.evidence]
    if not corpus:
        return []
    avg_length = sum(sum(row.values()) for row in corpus) / len(corpus) or 1
    idf = {
        term: math.log1p((len(corpus) - sum(term in row for row in corpus) + 0.5)
                         / (sum(term in row for row in corpus) + 0.5))
        for term in terms
    }
    scores = [
        sum(idf[term] * count * row[term] / (row[term] + 1.2 * (0.25 + 0.75 * sum(row.values()) / avg_length))
            for term, count in terms.items() if row[term])
        for row in corpus
    ]
    lexical = sorted(range(len(corpus)), key=lambda i: (-scores[i], i))
    if mode == "lexical":
        return [doc.evidence[i] for i in lexical[:k]]
    if mode not in {"semantic", "hybrid"} or embed is None:
        raise ValueError("Semantic retrieval needs a local embedding provider")
    queries = [f"search_query: {doc.question}"]
    passages = [f"search_document: {item.text[:1200]}" for item in doc.evidence]
    query, *vectors = embed(queries + passages)
    semantic = sorted(range(len(vectors)), key=lambda i: (-sum(a * b for a, b in zip(query, vectors[i], strict=True)), i))
    if mode == "semantic":
        return [doc.evidence[i] for i in semantic[:k]]
    lexical_rank = {index: rank for rank, index in enumerate(lexical, 1)}
    semantic_rank = {index: rank for rank, index in enumerate(semantic, 1)}
    fused = sorted(lexical, key=lambda index: -(
        1 / (20 + lexical_rank[index]) + 1 / (20 + semantic_rank[index])
    ))
    return [doc.evidence[i] for i in fused[:k]]


def bounded(items: list[Evidence], size: int) -> list[Evidence]:
    available = size
    output = []
    for item in items:
        prefix = len(item.id) + 4
        text = item.text[:min(650, available - prefix)]
        if available - prefix < 50:
            break
        output.append(Evidence(item.id, text, item.cells if text == item.text else ()))
        available -= len(text) + prefix
    return output
