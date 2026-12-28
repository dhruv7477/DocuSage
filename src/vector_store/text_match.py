"""
src/vector_store/text_match.py
──────────────────────────────
The sparse half of hybrid search, as plain functions.

Qdrant's `MatchText` needs every word of its text in a chunk, so a whole
question ("Does the job title on the petition match the offer letter?")
matched nothing: no chunk says "does the ... on". The store now searches
for each word worth matching on its own (`query_terms`) and ranks the
chunks that hold any of them (`rank_by_terms`): a chunk scores the
rarity, log(1 + N / df), of every term it holds, so a chunk with "petition"
and "title" ranks above one with only "the offer".
"""

from __future__ import annotations

import math
import re

# Tokens as Qdrant's WORD tokenizer sees them (lowercased letters and digits).
_TOKEN_RE = re.compile(r"[a-z0-9]+")
# The index ignores shorter tokens (min_token_len=2 in qdrant_store).
MIN_TERM_LENGTH = 2
MAX_TERMS = 8
_STOPWORDS = frozenset(
    """
    a an the and or but if of in on at to for from by with without into onto
    about as is are was were be been being am do does did done has have had
    having it its this that these those he she they them his her their we
    our you your i me my not no yes than then there here what which who whom
    whose when where why how all any both each every some such only own same
    so too very can could will would should shall may might must also just
    please tell show give list find say doing
    """.split()
)


def query_terms(query: str) -> list[str]:
    """The words of `query` worth matching, in order, without repeats."""
    terms: list[str] = []
    for token in _TOKEN_RE.findall(query.lower()):
        if (
            len(token) >= MIN_TERM_LENGTH
            and token not in _STOPWORDS
            and token not in terms
        ):
            terms.append(token)
    return terms[:MAX_TERMS]


def rank_by_terms(texts: list[str], terms: list[str]) -> list[tuple[int, float]]:
    """
    (index, score) for each text holding at least one term, best first.
    Ties keep their order in `texts`.
    """
    tokens = [set(_TOKEN_RE.findall(text.lower())) for text in texts]
    total = len(texts)
    frequency = {term: sum(term in t for t in tokens) for term in terms}
    scored = [
        (i, sum(math.log(1 + total / frequency[term]) for term in terms if term in t))
        for i, t in enumerate(tokens)
    ]
    return sorted((s for s in scored if s[1] > 0), key=lambda s: -s[1])
