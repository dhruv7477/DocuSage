"""
tests/unit/test_text_match.py
─────────────────────────────
The sparse half of hybrid search: which words of a question are matched,
and how the chunks that hold them are ranked.
"""

import pytest

from src.vector_store.text_match import MAX_TERMS, query_terms, rank_by_terms

pytestmark = pytest.mark.unit


class TestQueryTerms:
    def test_a_question_keeps_only_its_content_words(self):
        assert query_terms(
            "Does the job title on the petition match the offer letter?"
        ) == ["job", "title", "petition", "match", "offer", "letter"]

    def test_codes_and_dates_split_as_the_index_splits_them(self):
        assert query_terms("Is 03/14/1995 on the H-1B petition?") == [
            "03",
            "14",
            "1995",
            "1b",
            "petition",
        ]

    def test_a_question_of_stopwords_has_no_terms(self):
        assert query_terms("What is this about?") == []

    def test_repeats_are_dropped_and_the_count_is_capped(self):
        terms = query_terms("alpha alpha " + " ".join(f"word{i}" for i in range(20)))
        assert terms[0] == "alpha" and terms.count("alpha") == 1
        assert len(terms) == MAX_TERMS


class TestRankByTerms:
    def test_rare_matched_terms_rank_a_chunk_first(self):
        texts = [
            "The offer letter is attached.",
            "Part B. Position. Job title: Data Engineer II. Petition draft.",
            "Offer letter dated 2 November 2026.",
        ]
        ranked = rank_by_terms(texts, ["job", "title", "petition", "offer", "letter"])
        assert [i for i, _ in ranked] == [1, 0, 2]

    def test_a_chunk_without_any_term_is_left_out(self):
        assert rank_by_terms(["nothing here", "petition"], ["petition"]) == [
            (1, pytest.approx(1.0986, abs=1e-3))
        ]
