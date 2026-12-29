"""
tests/unit/test_citation_grounding.py
──────────────────────────────────────
A citation is shown only when the cited chunk's page text states the
claim. The model sees each chunk's heading path above its text, so it can
cite a chunk for a fact only the heading path carries (a resume's name
heads every chunk); a heading path is never evidence. Such a citation
moves to an included chunk whose text has the fact, or is dropped. An
answer whose claims about the documents have no support says the answer
is not in the documents; an answer with no citations is general knowledge
and carries a "Not from your documents" label and no sources. A claim that
loses every citation it had stays, and the answer gets a note.
"""

from unittest.mock import patch

import pytest

from src.services.citation_grounding import (
    NOT_FROM_DOCUMENTS,
    PARTS_UNLINKED,
    finalize_rag_answer,
    ground_citations,
)
from src.services.prompt_builder import NO_ANSWER_PHRASE
from src.services.rag_service import CitedSource

pytestmark = pytest.mark.unit

NAME_QUESTION = "What is the name of the candidate?"
SOURCES = [
    "AWS Certified Data Engineer, Associate (2024)",  # [1]
    "I am available to start on May 1, 2026.\n\nSincerely,\n\nTalia Brennerholt",  # [2]
    "Portland, Oregon | talia.brennerholt@example.com | (555) 010-0142\n\nMarch 3, 2026",  # [3]
]


class TestGroundCitations:
    def test_a_citation_whose_text_lacks_the_fact_moves_to_one_that_has_it(self):
        g = ground_citations("Talia Brennerholt [1].", SOURCES, question=NAME_QUESTION)
        assert g.answer == "Talia Brennerholt [2]."
        assert g.moved == {1: 2}
        assert g.dropped == set()

    def test_a_moved_citation_that_duplicates_another_is_dropped(self):
        g = ground_citations("Talia Brennerholt[2][3]", SOURCES, question=NAME_QUESTION)
        assert g.answer == "Talia Brennerholt[2]"

    def test_an_email_address_is_not_the_name(self):
        # [3] holds talia.brennerholt@example.com, not "Talia Brennerholt".
        g = ground_citations("Talia Brennerholt [3]", SOURCES, question=NAME_QUESTION)
        assert g.answer == "Talia Brennerholt [2]"

    def test_question_words_are_not_evidence(self):
        g = ground_citations(
            "The candidate's name is Talia Brennerholt [1].",
            SOURCES,
            question=NAME_QUESTION,
        )
        assert g.answer == "The candidate's name is Talia Brennerholt [2]."

    def test_supported_citations_are_left_alone(self):
        answer = (
            "She can start on May 1, 2026 [2]. The letter is dated March 3, 2026 [3]."
        )
        g = ground_citations(answer, SOURCES, question="When can she start?")
        assert g.answer == answer
        assert g.moved == {}
        assert g.dropped == set()

    def test_each_claim_is_checked_against_its_own_citation(self):
        g = ground_citations(
            "She is AWS certified [1]. She can start on May 1, 2026 [1].",
            SOURCES,
            question="Tell me about her.",
        )
        assert g.answer == "She is AWS certified [1]. She can start on May 1, 2026 [2]."

    def test_a_citation_no_chunk_supports_is_dropped(self):
        g = ground_citations(
            "She speaks fluent Portuguese [1].",
            SOURCES,
            question="Which languages does she speak?",
        )
        assert g.answer == "She speaks fluent Portuguese."
        assert g.dropped == {1}

    def test_only_the_unsupported_claim_loses_its_citation(self):
        g = ground_citations(
            "She is AWS Certified [1]. She speaks Portuguese [1].",
            SOURCES,
            question="Tell me about her.",
        )
        assert g.answer == "She is AWS Certified [1]. She speaks Portuguese."

    def test_a_heading_path_is_never_evidence(self):
        # The chunk text the check reads is the page text; the heading path
        # ("Talia Brennerholt > Certifications") is not part of it.
        sources = ["Certifications\n\nAWS Certified Data Engineer, Associate (2024)"]
        g = ground_citations("Talia Brennerholt [1].", sources, question=NAME_QUESTION)
        assert g.answer == "Talia Brennerholt."
        assert g.dropped == {1}

    def test_bullet_lists_and_markdown_are_handled(self):
        answer = (
            "- **Start date:** May 1, 2026 [1]\n- **Letter date:** March 3, 2026 [3]"
        )
        g = ground_citations(answer, SOURCES, question="Which dates are mentioned?")
        assert (
            g.answer
            == "- **Start date:** May 1, 2026 [2]\n- **Letter date:** March 3, 2026 [3]"
        )

    def test_plural_and_possessive_forms_match(self):
        sources = ["The team cut broken dashboards by 80 percent."]
        g = ground_citations(
            "Broken dashboard counts fell 80 percent [1].",
            sources,
            question="What changed?",
        )
        assert g.dropped == set()

    def test_a_short_claim_needs_every_fact_word(self):
        # "AWS Certified Data Engineer" has 2 of the 3 words, not the role.
        sources = [
            "AWS Certified Data Engineer certificate",
            "the Senior Data Engineer role",
        ]
        g = ground_citations(
            "Senior Data Engineer [1].",
            sources,
            question="Which role is she applying for?",
        )
        assert g.answer == "Senior Data Engineer [2]."

    def test_a_month_named_may_is_a_fact(self):
        sources = ["March 3, 2026", "I am available to start on May 1, 2026."]
        g = ground_citations(
            "May 1, 2026 [1].", sources, question="When can she start?"
        )
        assert g.answer == "May 1, 2026 [2]."

    def test_a_claim_of_only_question_words_is_left_alone(self):
        g = ground_citations("Yes [1].", SOURCES, question="Is she certified?")
        assert g.answer == "Yes [1]."
        assert g.dropped == set()

    def test_unicode_hyphens_match_ascii_ones(self):
        # gpt-oss writes phone numbers with non-breaking hyphens (U+2011).
        sources = [
            "Employees may call the USCIS employee hotline at 1-888-897-7781 "
            "or 1-877-875-6028 (TTY)."
        ]
        answer = (
            "USCIS employee hotline: 1\u2011888\u2011897\u20117781 "
            "(TTY 1\u2011877\u2011875\u20116028) [1]."
        )
        g = ground_citations(
            answer, sources, question="What is the USCIS employee hotline phone number?"
        )
        assert g.answer == answer
        assert g.dropped == set()

    def test_a_run_on_its_own_line_is_checked_against_the_list_above_it(self):
        sources = [
            "Experience\n\nSenior Data Engineer, Pellwick Freight (2022 to present)"
            "\n\nData Engineer, Orrin Labs (2019 to 2022)",
            "AWS Certified Data Engineer, Associate (2024)",
        ]
        g = ground_citations(
            "- Senior Data Engineer at Pellwick Freight\n- Data Engineer at Orrin Labs\n[2]",
            sources,
            question="Tell me about her work history.",
        )
        assert g.answer.endswith("\n[1]")
        assert g.moved == {2: 1}

    def test_short_codes_are_not_facts(self):
        sources = [
            "The CSF Core Functions are Govern, Identify, Protect, Detect, "
            "Respond, and Recover."
        ]
        answer = (
            "Govern (GV), Identify (ID), Protect (PR), Detect (DE), "
            "Respond (RS), Recover (RC) [1]."
        )
        g = ground_citations(answer, sources, question="What are the six Functions?")
        assert g.answer == answer

    def test_initials_do_not_end_a_claim(self):
        # The claim is the whole line, not just "in Computer Science".
        sources = [
            "Education\n\nB.S. in Computer Science, University of Eastmoor, 2018",
            "Volunteering\n\nComputer Science tutor for first-year students",
        ]
        g = ground_citations(
            "University of Eastmoor, B.S. in Computer Science [2].",
            sources,
            question="Where did the candidate go to university?",
        )
        assert g.answer == "University of Eastmoor, B.S. in Computer Science [1]."

    def test_reporting_words_are_not_facts(self):
        # "lists" is how the answer refers to the page, not what the page says.
        sources = ["| Job title | Data Engineer II |\n| SOC code | 15-1243 |"]
        g = ground_citations(
            "The petition lists Data Engineer II [1].",
            sources,
            question="What is the job title on the petition?",
        )
        assert g.answer == "The petition lists Data Engineer II [1]."

    def test_a_specific_number_on_the_page_supports_its_claim(self):
        # The words naming the document are not on the page; the date is.
        sources = ["| Family name | KULKARNI |\n| Date of birth | 03/14/1995 |"]
        g = ground_citations(
            "03/14/1995 (as listed in the H-1B petition summary) [1].",
            sources,
            question="What is the date of birth on the petition?",
        )
        assert g.dropped == set()

    def test_a_bare_year_is_not_enough_on_its_own(self):
        sources = ["Highest degree: M.S. Computer Science, 2020"]
        g = ground_citations(
            "She studied Mechanical Engineering until 2020 [1].",
            sources,
            question="What did she study?",
        )
        assert g.dropped == {1}

    def test_a_two_letter_roman_numeral_is_a_fact(self):
        # "Data Engineer II" is not the offer letter's "Senior Data Engineer".
        g = ground_citations(
            "The petition lists Data Engineer II [1].",
            ["| Job title | Senior Data Engineer |"],
            question="What is the job title on the petition?",
        )
        assert g.dropped == {1}

    def test_a_comparison_run_finds_its_numbers_across_its_chunks(self):
        sources = ["| Date of birth | 03/14/1995 |", "Date of birth\n\n14/03/1994"]
        answer = "No: the petition lists 03/14/1995 and the passport 14/03/1994 [1][2]."
        g = ground_citations(
            answer, sources, question="Does the date of birth on the petition match?"
        )
        assert g.answer == answer

    def test_each_chunk_of_a_comparison_run_must_state_one_of_its_numbers(self):
        sources = ["| Date of birth | 03/14/1995 |", "Passport number\n\nX0000001"]
        g = ground_citations(
            "03/14/1995 (as listed in the H-1B petition summary) [1][2].",
            sources,
            question="What is the date of birth on the petition?",
        )
        assert g.answer == "03/14/1995 (as listed in the H-1B petition summary) [1]."

    def test_a_date_restated_in_words_matches_the_date_on_the_page(self):
        sources = ["| Date of birth | 03/14/1995 |"]
        question = "What is the date of birth on the petition?"
        same = ground_citations(
            "03/14/1995, that is 14 March 1995 [1].", sources, question=question
        )
        other = ground_citations(
            "03/14/1995, that is 14 March 1996 [1].", sources, question=question
        )
        assert (same.dropped, other.dropped) == (set(), {1})

    def test_marks_is_a_reporting_word(self):
        sources = [
            "Part E. Paralegal checklist\n\nJob title matches offer letter\n\nYes"
        ]
        g = ground_citations(
            "The paralegal checklist marks the job title as matching [1].",
            sources,
            question="Does the job title on the petition match the offer letter?",
        )
        assert g.dropped == set()

    def test_an_answer_without_citations_is_unchanged(self):
        g = ground_citations("No markers here.", SOURCES, question=NAME_QUESTION)
        assert g.answer == "No markers here."


def _source(n: int, text: str, document_id: str = "doc-1") -> CitedSource:
    return CitedSource(
        document_id=document_id,
        chunk_id=f"chunk-{n}",
        source_filename="resume.pdf",
        page_number=n,
        chunk_index=n,
        relevance_score=0.0,
        text=text,
    )


class TestFinalizeRagAnswer:
    """What the stream endpoint sends: the answer, its sources and its label."""

    @staticmethod
    def _sources() -> list[CitedSource]:
        return [_source(n, text) for n, text in enumerate(SOURCES, 1)]

    def test_a_supported_answer_keeps_its_sources_and_has_no_label(self):
        final = finalize_rag_answer(
            "Talia Brennerholt [1].", self._sources(), question=NAME_QUESTION
        )
        assert final.answer == "Talia Brennerholt [2]."
        assert len(final.sources) == 3
        assert final.label is None

    def test_cited_claims_nothing_supports_say_the_answer_is_not_in_the_documents(
        self,
    ):
        final = finalize_rag_answer(
            "She speaks fluent Portuguese [1].",
            self._sources(),
            question="Which languages does she speak?",
        )
        assert final.answer == NO_ANSWER_PHRASE
        assert final.sources == []
        assert final.label is None

    def test_an_uncited_answer_is_general_knowledge(self):
        final = finalize_rag_answer(
            "Data engineers build and run the pipelines that move data.",
            self._sources(),
            question="What does a data engineer do?",
        )
        assert (
            final.answer == "Data engineers build and run the pipelines that move data."
        )
        assert final.sources == []
        assert final.label == NOT_FROM_DOCUMENTS == "not_from_documents"

    def test_a_model_decline_has_no_sources_and_no_label(self):
        final = finalize_rag_answer(
            NO_ANSWER_PHRASE, self._sources(), question="What is her salary?"
        )
        assert (final.answer, final.sources, final.label) == (
            NO_ANSWER_PHRASE,
            [],
            None,
        )

    def test_a_claim_that_lost_its_citations_gets_a_note(self):
        final = finalize_rag_answer(
            "She is AWS Certified [1]. She speaks Portuguese [1].",
            self._sources(),
            question="Tell me about her.",
        )
        assert final.answer == "She is AWS Certified [1]. She speaks Portuguese."
        assert final.label == PARTS_UNLINKED == "parts_unlinked"
        assert len(final.sources) == 3

    def test_a_sentence_never_cited_gets_no_note(self):
        final = finalize_rag_answer(
            "She is AWS Certified [1]. She would be a strong hire.",
            self._sources(),
            question="Tell me about her.",
        )
        assert final.label is None

    def test_a_dropped_duplicate_leaves_its_claim_linked(self):
        # [3] moves to [2], which the claim already cites: nothing is unlinked.
        final = finalize_rag_answer(
            "Talia Brennerholt [2][3].", self._sources(), question=NAME_QUESTION
        )
        assert final.answer == "Talia Brennerholt [2]."
        assert final.label is None


class TestDatesInWords:
    """
    A date written in words is the same date as its numeric form on the page:
    the model wrote "14 March 1994 [3]" for a passport reading "14/03/1994".
    """

    PASSPORT = (
        "Date of birth\n\n14/03/1994\n\nDates on this page are in DD/MM/YYYY format."
    )
    PETITION = "| Date of birth | 03/14/1995 |"
    QUESTION = "Does the date of birth on the passport match the petition?"

    def _dropped(self, claim: str, page: str) -> set[int]:
        return ground_citations(claim, [page], question=self.QUESTION).dropped

    def test_day_month_year_in_words_matches_the_numeric_date(self):
        claim = "The passport lists the date of birth as 14 March 1994 [1]."
        assert self._dropped(claim, self.PASSPORT) == set()

    def test_month_day_year_in_words_matches_the_numeric_date(self):
        assert (
            self._dropped("The petition gives March 14, 1995 [1].", self.PETITION)
            == set()
        )

    def test_a_different_year_in_words_does_not_match(self):
        assert self._dropped(
            "The passport gives 14 March 1995 [1].", self.PASSPORT
        ) == {1}

    def test_the_same_date_in_the_other_numeric_order_matches(self):
        # The petition writes the passport's expiry month first, the passport
        # day first; a model may restate either in the other order.
        petition = "| Passport expiry | 06/21/2032 |"
        passport = "Date of expiry\n\n21/06/2032"
        assert (
            self._dropped("The passport expires on 06/21/2032 [1].", passport) == set()
        )
        assert self._dropped("The petition gives 21/06/2032 [1].", petition) == set()
        assert self._dropped("The petition gives 21/07/2032 [1].", petition) == {1}

    def test_an_ambiguous_numeric_date_matches_either_reading(self):
        page = "Signed on 03/04/2020."
        assert self._dropped("Signed on 4 March 2020 [1].", page) == set()
        assert self._dropped("Signed on 3 April 2020 [1].", page) == set()
        assert self._dropped("Signed on 5 March 2020 [1].", page) == {1}


class TestGroupedMarkers:
    """
    A model comparing two documents may put both markers after the first
    value ("Data Engineer II [8] [6], while the offer letter specifies Senior
    Data Engineer."). Each marker belongs with the claim its page states.
    """

    PETITION = (
        "Part B. Position\n\nJob title\n\nData Engineer II\n\nSOC code\n\n15-1243"
    )
    OFFER = "Job title\n\nSenior Data Engineer\n\nStart date\n\n1 October 2027"
    QUESTION = "Does the job title on the petition match the offer letter?"

    def _finalize(self, answer: str):
        sources = [
            _source(1, self.PETITION, "petition"),
            _source(2, self.OFFER, "offer-letter"),
        ]
        return finalize_rag_answer(answer, sources, question=self.QUESTION)

    def test_a_marker_moves_to_the_later_claim_its_page_states(self):
        final = self._finalize(
            "No. The petition lists the position as **Data Engineer II** [1] [2], "
            "while the offer letter specifies the role as **Senior Data Engineer**."
        )
        assert final.answer == (
            "No. The petition lists the position as **Data Engineer II** [1], "
            "while the offer letter specifies the role as **Senior Data Engineer** [2]."
        )
        assert final.label is None

    def test_markers_already_on_their_own_claims_stay(self):
        answer = (
            "No. The petition lists **Data Engineer II** [1], while the offer "
            "letter lists **Senior Data Engineer** [2]."
        )
        assert self._finalize(answer).answer == answer

    def test_a_grouped_marker_whose_page_states_neither_claim_is_dropped(self):
        final = self._finalize(
            "No. The petition lists Data Engineer II [1] [2], while the offer "
            "letter lists a Principal Engineer."
        )
        assert final.answer == (
            "No. The petition lists Data Engineer II [1], while the offer letter "
            "lists a Principal Engineer."
        )

    def test_a_grouped_marker_moves_to_the_next_bullet(self):
        final = self._finalize(
            "No:\n- Petition: Data Engineer II [1] [2]\n- Offer letter: Senior Data Engineer"
        )
        assert final.answer == (
            "No:\n- Petition: Data Engineer II [1]\n- Offer letter: Senior Data Engineer [2]"
        )
        assert final.label is None


class TestNamesBesideNumbers:
    """
    A specific number on the page supports its claim even when the words
    naming the document are not there, but not when the claim states a name
    or title the page contradicts: the wage matches, the title does not.
    """

    PETITION = "| Job title | Data Engineer II |\n| Offered wage | $128,000 per year |"
    OFFER = "| Job title | Senior Data Engineer |\n| Base salary | $128,000 per year |"
    BENEFICIARY = "| Family name | KULKARNI |\n| Given name | AARAV |\n| Date of birth | 03/14/1995 |"
    QUESTION = "What does the petition say?"

    def _dropped(self, claim: str, page: str, name: str = "petition.pdf") -> set[int]:
        g = ground_citations(claim, [page], question=self.QUESTION, source_names=[name])
        return g.dropped

    def test_a_title_the_page_does_not_state_fails_despite_the_wage(self):
        claim = "The petition lists Senior Data Engineer at $128,000 [1]."
        assert self._dropped(claim, self.PETITION) == {1}

    def test_the_title_the_page_states_passes_with_the_wage(self):
        claim = "The offer letter lists Senior Data Engineer at $128,000 [1]."
        assert self._dropped(claim, self.OFFER, "offer-letter.pdf") == set()
        claim = "The petition lists Data Engineer II at $128,000 [1]."
        assert self._dropped(claim, self.PETITION) == set()

    def test_a_name_the_page_does_not_state_fails_despite_the_date(self):
        claim = "Rosalind Kettleborne was born on 03/14/1995 [1]."
        assert self._dropped(claim, self.BENEFICIARY) == {1}
        claim = "Aarav Kulkarni was born on 03/14/1995 [1]."
        assert self._dropped(claim, self.BENEFICIARY) == set()

    def test_words_naming_the_document_and_months_are_not_names(self):
        page = self.BENEFICIARY
        name = "03_H-1B_Petition_Summary.pdf"
        for claim in (
            "03/14/1995 (as listed in the H-1B Petition Summary) [1].",
            "Born on 03/14/1995, that is 14 March 1995 [1].",
        ):
            assert self._dropped(claim, page, name) == set(), claim

    def test_a_comparison_run_checks_names_on_its_chunks_together(self):
        sources = [
            self.BENEFICIARY,
            "| Surname | KULKARNI |\n| Date of birth | 14/03/1994 |",
        ]
        names = ["petition.pdf", "passport.pdf"]
        same = "Aarav Kulkarni: 03/14/1995 on the petition, 14/03/1994 on the passport [1][2]."
        other = "Rosalind Kettleborne: 03/14/1995 on the petition, 14/03/1994 on the passport [1][2]."
        q = "Does the date of birth match?"
        assert (
            ground_citations(same, sources, question=q, source_names=names).dropped
            == set()
        )
        assert ground_citations(
            other, sources, question=q, source_names=names
        ).dropped == {1, 2}


class TestDocuments:
    """A citation that fails is never moved onto another document."""

    def test_a_citation_stays_within_its_document(self):
        sources = [
            _source(1, "| Job title | Data Engineer II |", "petition"),
            _source(2, "| Job title | Senior Data Engineer |", "offer-letter"),
        ]
        final = finalize_rag_answer(
            "The petition gives Senior Data Engineer [1].",
            sources,
            question="Which job title does the petition give?",
        )
        # [2] states the words but is a different document: [1] is dropped.
        assert final.answer == NO_ANSWER_PHRASE

    def test_a_citation_still_moves_within_its_document(self):
        sources = [
            _source(1, "Part B. Position", "petition"),
            _source(2, "| Offered wage | $128,000 per year |", "petition"),
        ]
        final = finalize_rag_answer(
            "The offered wage is $128,000 per year [1].",
            sources,
            question="What is the offered wage?",
        )
        assert final.answer == "The offered wage is $128,000 per year [2]."

    def test_an_answer_replaced_by_the_decline_is_logged(self):
        with patch("src.services.citation_grounding.log") as log:
            finalize_rag_answer(
                "She speaks fluent Portuguese [1].",
                [_source(1, "AWS Certified Data Engineer")],
                question="Which languages does she speak?",
            )
        events = [
            c
            for c in log.info.call_args_list
            if c.args[0] == "answer_replaced_by_decline"
        ]
        assert len(events) == 1
        assert events[0].kwargs["preview"] == "She speaks fluent Portuguese [1]."


class TestPartialAnswers:
    """
    A question the documents answer only in part ("Does the wage level on the
    LCA match the petition?" with no LCA among the files) is answered with
    the part they hold, cited, and a plain sentence on what is missing.
    """

    PETITION = "| Wage level | III |\n| LCA case number | I-200-00000-000000 (sample) |"
    PASSPORT = "Passport data page\n| Surname | KULKARNI |"
    QUESTION = "Does the wage level on the LCA match the petition?"

    def _final(self, answer: str):
        return finalize_rag_answer(
            answer,
            [
                _source(1, self.PETITION, "petition"),
                _source(2, self.PASSPORT, "passport"),
            ],
            question=self.QUESTION,
        )

    def test_the_part_held_is_cited_and_the_missing_part_needs_no_source(self):
        final = self._final(
            "The petition gives wage level III [1]. The LCA itself is not "
            "among your documents, so the two cannot be compared."
        )
        assert final.label is None
        assert "III [1]" in final.answer

    def test_a_wrong_source_on_a_sentence_about_what_is_missing_brings_no_note(self):
        final = self._final(
            "The petition gives wage level III [1]. The LCA is not included in "
            "these files [2]."
        )
        assert final.label is None
        assert "[2]" not in final.answer
        assert "III [1]" in final.answer

    def test_a_claim_with_a_value_still_needs_its_source(self):
        # "not listed" does not excuse a claim that states a value.
        final = self._final(
            "The petition gives wage level III [1]. The LCA case number "
            "I-200-99999-000000 is not listed in the passport [2]."
        )
        assert final.label == PARTS_UNLINKED

    def test_an_unsupported_claim_still_brings_the_note(self):
        final = self._final(
            "The petition gives wage level III [1]. The LCA shows level II [2]."
        )
        assert final.label == PARTS_UNLINKED

    def test_an_uncited_answer_on_what_is_missing_is_shown_without_a_label(self):
        final = self._final("The documents do not mention an annual bonus.")
        assert final.label is None
        assert final.sources == []
        assert final.answer == "The documents do not mention an annual bonus."

    def test_an_uncited_answer_with_a_value_is_still_general_knowledge(self):
        final = self._final("No bonus is listed; bonuses are usually about 10%.")
        assert final.label == NOT_FROM_DOCUMENTS
