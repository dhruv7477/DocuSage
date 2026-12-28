"""
tests/integration/test_h1b_citations.py
───────────────────────────────────────
Three fictional H-1B files: a passport data page, an offer letter, and a
petition summary with two planted mismatches (job title "Data Engineer II"
against the offer letter's "Senior Data Engineer"; date of birth 03/14/1995
against the passport's 14/03/1994) and a paralegal checklist that says
"Yes" to every match.

The files are parsed and chunked as ingestion does, and every chunk is a
source, as in the demo (small workspaces send all of them). Realistic
answers to the two questions go through the app's citation rule: each must
still say the values don't match and cite both documents, on chunks that
state the values. No LLM call.
"""

import asyncio
import re
from pathlib import Path

import pytest

from src.ingestion.chunker import SemanticChunker
from src.ingestion.parsers.pdf_parser import PDFParser
from src.services.answer_validator import validate_answer
from src.services.citation_grounding import FinalAnswer, finalize_rag_answer
from src.services.prompt_builder import NO_ANSWER_PHRASE
from src.services.rag_service import CitedSource

pytestmark = pytest.mark.integration

FIXTURES = Path(__file__).parent / "fixtures" / "h1b"
PASSPORT = "01_Passport_data_page_SAMPLE.pdf"
OFFER = "02_Offer_letter_SAMPLE.pdf"
PETITION = "03_H-1B_petition_summary_DRAFT_SAMPLE.pdf"

TITLE_QUESTION = "Does the job title on the petition match the offer letter?"
DOB_QUESTION = "Does the date of birth on the petition match the passport?"

# gpt-oss writes its markers as 【n】; the answer validator rewrites them.
TITLE_ANSWERS = [
    "No. The petition lists the job title as **Data Engineer II** 【{petition}】, "
    "while the offer letter gives **Senior Data Engineer** 【{offer}】. The "
    "paralegal checklist marks “Job title matches offer letter” as Yes "
    "【{checklist}】, but the two documents disagree.",
    "No – they differ:\n- **H-1B petition summary:** Data Engineer II "
    "【{petition}】\n- **Offer letter:** Senior Data Engineer 【{offer}】",
    "No. The petition says Data Engineer II, but the offer letter says Senior "
    "Data Engineer 【{petition}】【{offer}】.",
]
DOB_ANSWERS = [
    "No. The petition gives the date of birth as 03/14/1995 (MM/DD/YYYY) "
    "【{petition}】, while the passport shows 14/03/1994 (DD/MM/YYYY) "
    "【{passport}】. The day and month agree, but the years differ: 1995 versus 1994.",
    "No.\n- Petition: 03/14/1995 【{petition}】\n- Passport: 14/03/1994 【{passport}】",
    "No: the petition lists 03/14/1995 and the passport 14/03/1994 "
    "【{petition}】【{passport}】.",
    "No. The petition's 03/14/1995 is 14 March 1995, a year later than the "
    "passport's 14/03/1994 【{petition}】【{passport}】.",
]


@pytest.fixture(scope="module")
def sources() -> list[CitedSource]:
    """Every chunk of the three files, in file order; source n backs [n]."""
    # IngestionPipeline's mapping of the default chunk_size 800 and overlap 150.
    chunker = SemanticChunker(chunk_tokens=200, overlap_tokens=40)
    out: list[CitedSource] = []
    for name in (PASSPORT, OFFER, PETITION):
        parsed = asyncio.run(PDFParser().parse((FIXTURES / name).read_bytes(), name))
        out += [
            CitedSource(
                document_id=name,
                chunk_id=f"{name}#{chunk.chunk_index}",
                source_filename=name,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                relevance_score=0.0,
                heading_path=chunk.heading_path,
                text=chunk.text,
            )
            for chunk in chunker.chunk_document(parsed)
        ]
    return out


def _n(sources: list[CitedSource], document: str, text: str) -> int:
    """The [n] of the first chunk of `document` whose text contains `text`."""
    return next(
        n
        for n, s in enumerate(sources, 1)
        if s.document_id == document and text in s.text
    )


def _finalize(sources: list[CitedSource], question: str, answer: str) -> FinalAnswer:
    validated = validate_answer(answer, num_sources=len(sources), abstained=False)
    return finalize_rag_answer(validated.answer, sources, question=question)


def _cited(final: FinalAnswer, sources: list[CitedSource]) -> dict[str, list[str]]:
    """The texts of the cited chunks, by document."""
    cited: dict[str, list[str]] = {}
    for n in sorted({int(m) for m in re.findall(r"\[(\d+)\]", final.answer)}):
        source = sources[n - 1]
        cited.setdefault(source.document_id, []).append(source.text)
    return cited


@pytest.mark.parametrize(
    "template", TITLE_ANSWERS, ids=["two-claims", "bullets", "one-run"]
)
def test_a_job_title_mismatch_cites_the_petition_and_the_offer_letter(
    sources, template
):
    answer = template.format(
        petition=_n(sources, PETITION, "Data Engineer II"),
        offer=_n(sources, OFFER, "Senior Data Engineer"),
        checklist=_n(sources, PETITION, "Job title matches offer letter"),
    )
    final = _finalize(sources, TITLE_QUESTION, answer)

    assert final.answer.startswith("No")
    cited = _cited(final, sources)
    assert set(cited) == {PETITION, OFFER}
    assert all(
        "Data Engineer II" in text or "Job title matches offer letter" in text
        for text in cited[PETITION]
    )
    assert all("Senior Data Engineer" in text for text in cited[OFFER])


@pytest.mark.parametrize(
    "template",
    DOB_ANSWERS,
    ids=["two-claims", "bullets", "one-run", "date-in-words"],
)
def test_a_date_of_birth_mismatch_cites_the_petition_and_the_passport(
    sources, template
):
    answer = template.format(
        petition=_n(sources, PETITION, "03/14/1995"),
        passport=_n(sources, PASSPORT, "14/03/1994"),
    )
    final = _finalize(sources, DOB_QUESTION, answer)

    assert final.answer.startswith("No")
    cited = _cited(final, sources)
    assert set(cited) == {PETITION, PASSPORT}
    assert all("03/14/1995" in text for text in cited[PETITION])
    assert all("14/03/1994" in text for text in cited[PASSPORT])


def test_the_checklists_yes_stays_cited_to_the_checklist(sources):
    # The demo showed the offer letter as the source of the checklist's "Yes".
    checklist = _n(sources, PETITION, "Job title matches offer letter")
    final = _finalize(
        sources,
        TITLE_QUESTION,
        f"The paralegal checklist says the job title matches the offer letter "
        f"【{checklist}】.",
    )
    cited = _cited(final, sources)
    assert list(cited) == [PETITION]
    assert all("matches offer letter" in text for text in cited[PETITION])


def test_the_petitions_title_cited_to_the_offer_letter_is_dropped(sources):
    offer = _n(sources, OFFER, "Senior Data Engineer")
    final = _finalize(
        sources, TITLE_QUESTION, f"No. The petition lists Data Engineer II 【{offer}】."
    )
    assert final.answer == NO_ANSWER_PHRASE


def test_the_petitions_wage_does_not_support_the_offer_letters_title(sources):
    # $128,000 is on both pages; "Senior Data Engineer" only on the offer letter.
    petition = _n(sources, PETITION, "$128,000")
    offer = _n(sources, OFFER, "$128,000")
    wrong = _finalize(
        sources,
        TITLE_QUESTION,
        f"The petition lists Senior Data Engineer at $128,000 【{petition}】.",
    )
    right = _finalize(
        sources,
        TITLE_QUESTION,
        f"The offer letter lists Senior Data Engineer at $128,000 【{offer}】.",
    )
    assert wrong.answer == NO_ANSWER_PHRASE
    assert list(_cited(right, sources)) == [OFFER]
