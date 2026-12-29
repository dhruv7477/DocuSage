"""
src/services/citation_grounding.py
──────────────────────────────────
Checks every citation in a finished answer against the cited chunk's page
text, and decides what the answer shows. Deterministic, no LLM call.

The rule: a citation is shown only when the page text supports the claim.
The evidence is the chunk's own text (the words on its page, including a
heading printed in that chunk), never its heading path: the model sees the
path above each chunk (prompt_builder), and a resume's name heads every
chunk, so "Rosalind Kettleborne [1]" may point at a hackathons chunk on
another page that never states it.

For each run of markers, the claim it closes (the text back to the start
of its sentence or line, or to the previous markers; for a run on a line of
its own after a list, the whole list) is reduced to its fact words: no
stopwords, no one- or two-letter codes, and no words of the question,
which restate rather than support. Text is compared after Unicode
normalisation, so "1\u2011888" (a non-breaking hyphen, as gpt-oss writes
phone numbers) matches "1-888". A cited chunk supports the claim when its text holds
all of them for a short claim (`SHORT_CLAIM_WORDS`), or at least
`SUPPORT_SHARE` of them for a longer one. Otherwise the citation moves to the
included chunk that does (and is dropped if that chunk is already cited
there), or, when none does, it is dropped.

`finalize_rag_answer` applies the rule to a whole answer: cited claims of
which none is supported become the "not in your documents" reply, and an
answer that cites nothing is general knowledge, shown with the
`NOT_FROM_DOCUMENTS` label and no sources. An answer that keeps some
citations but has a claim that lost all of its own gets the
`PARTS_UNLINKED` label, shown as a note under the answer.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from src.core.logger import get_logger
from src.services.prompt_builder import NO_ANSWER_PHRASE
from src.services.rag_service import CitedSource

log = get_logger(__name__)

# The label of an answer that cites none of the documents.
NOT_FROM_DOCUMENTS = "not_from_documents"
# The label of an answer with a claim whose citations were all dropped.
PARTS_UNLINKED = "parts_unlinked"

# Share of a claim's fact words the cited chunk's own text must contain.
SUPPORT_SHARE = 0.6
# A claim this short (a name, a role, a date) needs every fact word: "AWS
# Certified Data Engineer" has two of the three words of "Senior Data
# Engineer" but does not state the role.
SHORT_CLAIM_WORDS = 3

_GROUP_RE = re.compile(r"(?:[ \t]*\[\d+\])+")  # a run of markers, e.g. " [1][3]"
_MARKER_RE = re.compile(r"\[(\d+)\]")
_LEADING_SPACE_RE = re.compile(r"^[ \t]*")
# Where a claim starts: after a sentence end followed by a space, or a line break.
_CLAIM_START_RE = re.compile(r"[.!?](?=\s)|\n")
# A period that ends initials (B.S., U.S.) or one of these does not end a claim.
_INITIALS_RE = re.compile(r"\(?(?:[A-Za-z]\.)+")
_ABBREVIATIONS = frozenset("e.g. i.e. etc. vs. no. approx.".split())
# Unicode hyphens and dashes read as "-"; a soft hyphen is dropped.
_DASHES = dict.fromkeys(
    (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212, 0xFE58, 0xFE63, 0xFF0D),
    "-",
) | {0x00AD: None}
_PERCENT_RE = re.compile(r"\s*%")
_THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")
_EDGE_PUNCTUATION = "\"'`*_()[]{}<>,.;:!?…“”‘’|-#"
_POSSESSIVE_RE = re.compile(r"['’]s$")
_STOPWORDS = frozenset(
    """
    a an the and or but if of in on at to for from by with without into onto
    about as is are was were be been being am do does did done has have had
    having it its this that these those he she they them his her their hers
    theirs him we our you your i me my mine not no yes than then there here
    what which who whom whose when where why how all any both each more most
    other some such only own same so too very can will just should would
    could might must shall also
    """.split()
)
# Words that say how a document puts something, or join two facts, not
# what it states: "the petition lists Data Engineer II" is supported by a
# page reading "Job title: Data Engineer II", which never says "lists".
# Compared after `_words` normalisation (so "lists" arrives as "list").
_REPORTING_WORDS = frozenset(
    """
    list listed listing show showed shown showing state stated stating
    give gave given giving say said saying read reading mention mentioned
    record recorded note noted appear appeared indicate indicated
    specifie specify specified describe described refer referred call called
    whereas while however instead respectively both either neither
    match matche matched matching differ different same
    mark marked confirm confirmed claim claimed report reported
    """.split()
)
# A token that is a number, date or amount ("03/14/1995", "128000", "15-1243").
_NUMERIC_RE = re.compile(r"^[$€£]?\d[\d/.:-]*$")
# Two-letter Roman numerals stay facts: "Data Engineer II" is not the
# "Senior Data Engineer" of another page.
_ROMAN_RE = re.compile(r"[ivx]{2}")
_NUMBER_PARTS_RE = re.compile(r"[/.:-]")
# Months restate a date whose numbers are checked on their own.
_MONTHS = frozenset(
    """
    january february march april may june july august september october
    november december jan feb mar apr jun jul aug sep sept oct nov dec
    """.split()
)
_FILE_NAME_SEPARATORS_RE = re.compile(r"[_.]+")
# Dates in the forms answers and pages use, read to a canonical YYYY-MM-DD
# word, so "14 March 1994" in an answer matches "14/03/1994" on a page.
_MONTH_NUMBERS = {
    name: number
    for number, names in enumerate(
        (
            ("january", "jan"),
            ("february", "feb"),
            ("march", "mar"),
            ("april", "apr"),
            ("may",),
            ("june", "jun"),
            ("july", "jul"),
            ("august", "aug"),
            ("september", "sep", "sept"),
            ("october", "oct"),
            ("november", "nov"),
            ("december", "dec"),
        ),
        1,
    )
    for name in names
}
_MONTH = "|".join(sorted(_MONTH_NUMBERS, key=len, reverse=True))
_NUMERIC_DATE_RE = re.compile(r"\b(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})\b")
_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_DAY_MONTH_RE = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH})\.?,?\s+(\d{{4}})\b"
)
_MONTH_DAY_RE = re.compile(
    rf"\b({_MONTH})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b"
)
_RUN_END = (",", ";", ":", ".", "!", "?")
# A claim that says what the documents do not show ("The LCA is not among
# your documents."). It needs no citation, so losing one that does not
# support it leaves nothing unlinked.
_ABSENCE_RE = re.compile(
    r"\b(?:"
    r"not (?:among|in|included|provided|attached|available|present|part of"
    r"|listed|stated|given|shown|mentioned|specified)"
    r"|(?:does|do|did)(?: not|n't) (?:state|list|include|mention|show|give|say"
    r"|specify|contain|provide)"
    r"|(?:is|are|was|were)(?: not|n't) (?:stated|listed|given|shown|mentioned"
    r"|specified|provided|included)"
    r"|no (?:[\w-]+ ){0,4}(?:is|are) (?:given|listed|stated|mentioned|provided"
    r"|shown|included)"
    r"|missing|absent|nowhere"
    r")\b",
    re.IGNORECASE,
)


@dataclass
class GroundedCitations:
    """The answer with its citations checked against the chunks' own text."""

    answer: str
    moved: dict[int, int] = field(default_factory=dict)  # source n -> source m
    dropped: set[int] = field(default_factory=set)  # cited, never supported
    unlinked: int = 0  # claims that had citations and lost all of them
    # Sources whose marker moved to a later claim of the same sentence or
    # list, the one their page states.
    placed: set[int] = field(default_factory=set)


@dataclass(frozen=True)
class FinalAnswer:
    """What a document answer shows: its text, its sources and its label."""

    answer: str
    sources: list[CitedSource]
    label: str | None = None


def ground_citations(
    answer: str,
    source_texts: list[str],
    *,
    question: str,
    source_documents: list[str] | None = None,
    source_names: list[str] | None = None,
) -> GroundedCitations:
    """
    Re-point each [n] in `answer` to a source whose text states the claim,
    and drop it when none does.

    `source_texts[n - 1]` is the page text of the chunk behind [n]. Markers
    outside that range are left for the answer validator. When
    `source_documents[n - 1]` names the document behind [n], a citation only
    moves to another chunk of the same document: moving "the petition says
    X [1]" onto the offer letter would show the wrong document as its source.
    `source_names[n - 1]`, the file name behind [n], keeps the words that name
    that document from counting as a name the page must state.

    A model comparing documents may put every marker after the first value
    ("Data Engineer II [1] [2], while the offer letter specifies Senior Data
    Engineer."). A marker whose page does not state its own claim but states
    the next uncited one, up to the next sentence end, line or marker, is
    placed at the end of that claim instead.
    """
    question_words = _words(question)
    chunk_words = [_words(text) for text in source_texts]
    name_words = [_file_name_words(name) for name in source_names or []]
    moved: dict[int, int] = {}
    supported: set[int] = set()
    dropped: set[int] = set()
    placed: set[int] = set()
    unlinked = 0
    parts: list[str] = []
    last = 0
    groups = list(_GROUP_RE.finditer(answer))
    # Markers placed after a later claim: position in `answer` -> sources.
    insertions: dict[int, list[int]] = {}

    for i, group in enumerate(groups):
        original = [int(m) for m in _MARKER_RE.findall(group.group())]
        run = [chunk_words[m - 1] for m in original if 1 <= m <= len(chunk_words)]
        segment = answer[last : group.start()]
        claim = _claim(segment)
        facts = _words(claim) - question_words - _REPORTING_WORDS
        if not facts:
            # A run on its own line closes the list or paragraph above it.
            claim = segment
            facts = _words(claim) - question_words - _REPORTING_WORDS
        names = _named(claim) - question_words - _REPORTING_WORDS
        next_start = groups[i + 1].start() if i + 1 < len(groups) else len(answer)
        tail = _uncited_tail(answer, group.end(), next_start)
        if tail is not None:
            tail_text = answer[tail[0] : tail[1]]
            tail_facts = _words(tail_text) - question_words - _REPORTING_WORDS
            tail_names = _named(tail_text) - question_words - _REPORTING_WORDS
        targets: list[int] = []
        for n in original:
            target: int | None = n
            if facts and 1 <= n <= len(chunk_words):
                chunk = chunk_words[n - 1]
                document_words = name_words[n - 1] if n <= len(name_words) else set()
                own = names - document_words
                if _supports(chunk, facts, own) or _supports_jointly(
                    chunk, run, facts, own
                ):
                    supported.add(n)
                elif tail is not None and _states(
                    chunk, tail_facts, tail_names - document_words
                ):
                    at = insertions.setdefault(tail[1], [])
                    if n not in at:
                        at.append(n)
                    placed.add(n)
                    target = None
                else:
                    target = _best_support(
                        chunk_words,
                        facts,
                        own,
                        same_document_as=n,
                        documents=source_documents,
                    )
                    if target is None:
                        dropped.add(n)
                    else:
                        moved[n] = target
                        supported.add(target)
            if target is not None and target not in targets:
                targets.append(target)

        parts.append(_with_insertions(answer, last, group.start(), insertions))
        if targets == original:
            parts.append(group.group())
        elif targets:
            lead = _LEADING_SPACE_RE.match(group.group()).group()  # type: ignore[union-attr]
            parts.append(lead + "".join(f"[{t}]" for t in targets))
        elif not _states_absence(claim):
            unlinked += 1
        last = group.end()

    parts.append(_with_insertions(answer, last, len(answer), insertions))
    return GroundedCitations(
        answer="".join(parts),
        moved=moved,
        dropped=dropped,
        unlinked=unlinked,
        placed=placed,
    )


def _uncited_tail(answer: str, start: int, end: int) -> tuple[int, int] | None:
    """
    The claim right after a run of markers, as (start, end) in `answer`, when
    no marker follows it: it ends at a sentence end or a line break before
    the next run, or at the end of the answer. The end excludes the closing
    punctuation, so a marker goes before it.
    """
    content = re.search(r"[^\W_]", answer[start:end])
    if content is None:
        return None
    first = start + content.start()
    boundary = _CLAIM_START_RE.search(answer, first, end)
    if boundary is not None:
        stop = boundary.start()
    elif end == len(answer):
        stop = end
    else:
        return None  # it runs into the next run of markers: that run cites it
    while stop > first and answer[stop - 1] in " \t.,;:!?":
        stop -= 1
    return first, stop


def _with_insertions(
    answer: str, start: int, end: int, insertions: dict[int, list[int]]
) -> str:
    """`answer[start:end]` with the placed markers written in."""
    out: list[str] = []
    for at in sorted(p for p in insertions if start <= p <= end):
        out.append(answer[start:at] + " " + "".join(f"[{n}]" for n in insertions[at]))
        start = at
    out.append(answer[start:end])
    return "".join(out)


def finalize_rag_answer(
    answer: str, sources: list[CitedSource], *, question: str
) -> FinalAnswer:
    """
    Apply the citation rule to a validated document answer whose markers
    index the context-ordered `sources` (source n backs [n]).

    - The model's own decline keeps its text and shows no sources, and so
      does an uncited answer that only says what the documents do not show.
    - Any other answer that cites nothing is general knowledge: its text,
      the `NOT_FROM_DOCUMENTS` label, no sources.
    - Otherwise each citation is grounded; when none survives, no claim
      about the documents is supported and the answer is the decline.
    - When some survive but a claim lost all of its citations, the answer
      keeps that claim and gets the `PARTS_UNLINKED` label. A sentence the
      model never cited does not count, nor one that only says what the
      documents do not show.
    """
    if answer.strip().startswith(NO_ANSWER_PHRASE):
        return FinalAnswer(answer, [])
    if not _MARKER_RE.search(answer):
        if _states_absence(answer):
            return FinalAnswer(answer, [])
        log.info("answer_not_from_documents", preview=answer[:120])
        return FinalAnswer(answer, [], NOT_FROM_DOCUMENTS)
    grounded = ground_citations(
        answer,
        [s.text for s in sources],
        question=question,
        source_documents=[s.document_id for s in sources],
        source_names=[s.source_filename for s in sources],
    )
    if grounded.moved or grounded.dropped or grounded.placed:
        log.info(
            "citations_grounded",
            moved=grounded.moved,
            dropped=sorted(grounded.dropped),
            placed=sorted(grounded.placed),
        )
    if not _MARKER_RE.search(grounded.answer):
        # Every citation failed: record what the model wrote, so a wrongly
        # dropped answer can be told apart from a real "not in the documents".
        log.info("answer_replaced_by_decline", preview=answer[:200])
        return FinalAnswer(NO_ANSWER_PHRASE, [])
    if grounded.unlinked:
        return FinalAnswer(grounded.answer, sources, PARTS_UNLINKED)
    return FinalAnswer(grounded.answer, sources)


def _claim(text: str) -> str:
    """The text a run of markers closes: back to its sentence or line start."""
    starts = [
        m.end()
        for m in _CLAIM_START_RE.finditer(text)
        if m.group() == "\n" or not _ends_abbreviation(text[: m.end()])
    ]
    return text[starts[-1] :] if starts else text


def _states_absence(claim: str) -> bool:
    """
    The claim says what the documents do not show and states no value: no
    number, amount, date or code ("I-200-00000-000000") at all.
    """
    return bool(_ABSENCE_RE.search(claim)) and not any(c.isdigit() for c in claim)


def _ends_abbreviation(text: str) -> bool:
    """True when `text` ends with initials ("B.S.") or an abbreviation ("e.g.")."""
    last = text.split()[-1] if text.split() else ""
    return bool(_INITIALS_RE.fullmatch(last)) or last.lower() in _ABBREVIATIONS


def _normalise(text: str) -> str:
    """NFKC, ASCII hyphens, "%" as "percent", no thousands separators."""
    text = unicodedata.normalize("NFKC", text).translate(_DASHES)
    return _THOUSANDS_RE.sub("", _PERCENT_RE.sub(" percent", text))


def _words(text: str) -> set[str]:
    """
    Normalised content words: lowercased, edge punctuation stripped (so an
    email address stays one word), possessives and plural -s removed, and
    no stopwords, punctuation-only tokens or one- and two-letter codes
    ("GV", "RS": an answer's labels, not facts).
    """
    words: set[str] = set()
    for raw in _normalise(text).lower().split():
        word = _POSSESSIVE_RE.sub("", raw.strip(_EDGE_PUNCTUATION))
        word = word.strip(_EDGE_PUNCTUATION)
        if not any(ch.isalnum() for ch in word):
            continue
        if word.isalpha() and len(word) <= 2 and not _ROMAN_RE.fullmatch(word):
            continue
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        if word not in _STOPWORDS:
            words.add(word)
    return words | _dates(text)


def _dates(text: str) -> set[str]:
    """
    Every date in `text` as a YYYY-MM-DD word. A numeric date whose day and
    month could be either way round ("03/04/2020") gives both readings.
    """
    lowered = _normalise(text).lower()
    found: set[str] = set()

    def add(year: str, month: int, day: int) -> None:
        if 1 <= month <= 12 and 1 <= day <= 31:
            found.add(f"{year}-{month:02d}-{day:02d}")

    for a, b, year in _NUMERIC_DATE_RE.findall(lowered):
        add(year, int(a), int(b))  # month first (03/14/1995)
        add(year, int(b), int(a))  # day first (14/03/1994)
    for year, month, day in _ISO_DATE_RE.findall(lowered):
        add(year, int(month), int(day))
    for day, month, year in _DAY_MONTH_RE.findall(lowered):
        add(year, _MONTH_NUMBERS[month], int(day))
    for month, day, year in _MONTH_DAY_RE.findall(lowered):
        add(year, _MONTH_NUMBERS[month], int(day))
    return found


def _supports(chunk: set[str], facts: set[str], names: set[str] | None = None) -> bool:
    # Dates, amounts and codes are the facts that matter most and the ones a
    # page states verbatim: "03/14/1995 (as listed in the H-1B petition
    # summary)" is supported by a page that reads "Date of birth: 03/14/1995",
    # though the words naming the document are not on it.
    # A bare year or a small number is too common to decide on its own, so at
    # least one of them must be specific (a full date, a code, an amount).
    numbers = _numbers(facts)
    # A claim about such a value holds only where the names and titles it
    # states are on the page too, whichever rule would accept it: the
    # petition's $128,000 does not support "Senior Data Engineer at $128,000".
    if any(_is_specific(w) for w in numbers) and not (names or set()) <= chunk:
        return False
    if _numbers_on_page(numbers, chunk):
        return True
    if len(facts) <= SHORT_CLAIM_WORDS:
        return facts <= chunk
    return len(facts & chunk) >= SUPPORT_SHARE * len(facts)


def _states(chunk: set[str], facts: set[str], names: set[str]) -> bool:
    """The page states the claim, with every name and title it gives."""
    return bool(facts) and names <= chunk and _supports(chunk, facts, names)


def _supports_jointly(
    chunk: set[str], run: list[set[str]], facts: set[str], names: set[str]
) -> bool:
    """
    A claim that compares values from the chunks its run cites ("the
    petition lists 03/14/1995 and the passport 14/03/1994 [1][2]"): its
    numbers and names are on the run's chunks taken together, and this chunk
    states a specific number.
    """
    numbers = _numbers(facts)
    together = set().union(*run) if run else set()
    return (
        len(run) > 1
        and any(_is_specific(w) for w in numbers & chunk)
        and _numbers_on_page(numbers, together)
        and names <= together
    )


def _named(claim: str) -> set[str]:
    """
    The words of the names and titles a claim states: runs of capitalised
    words ("Senior Data Engineer", "Aarav Kulkarni"), except a lone one that
    opens the claim ("Born on ..."). Codes with digits ("H-1B") and months
    are left out: numbers are checked on their own.
    """
    runs: list[tuple[list[str], bool]] = []
    run: list[str] = []
    opens = False
    position = 0
    for raw in claim.split():
        token = raw.strip(_EDGE_PUNCTUATION)
        if not any(ch.isalnum() for ch in token):
            continue
        if token[:1].isupper() and not any(ch.isdigit() for ch in token):
            if not run:
                opens = position == 0
            run.append(token)
        elif run:
            runs.append((run, opens))
            run = []
        position += 1
        if run and raw.rstrip("*_)\"'”’").endswith(_RUN_END):
            runs.append((run, opens))
            run = []
    if run:
        runs.append((run, opens))
    named = " ".join(" ".join(r) for r, first in runs if len(r) > 1 or not first)
    return _words(named) - _MONTHS


def _file_name_words(name: str) -> set[str]:
    """The words of a file name: "03_H-1B_petition.pdf" gives h-1b and petition."""
    return _words(_FILE_NAME_SEPARATORS_RE.sub(" ", name))


def _numbers_on_page(numbers: set[str], page: set[str]) -> bool:
    """
    At least one number is specific, every specific one is on the page, and
    every other one is on it too or is part of a date or code there ("14
    March 1995" against "03/14/1995"; a different year is not). A numeric
    date is on the page when the page has the same date in any form: the
    petition's "06/21/2032" is the passport's "21/06/2032".
    """
    specific = {w for w in numbers if _is_specific(w)}
    if not specific:
        return False
    # The readings of a numeric date stand for it, rather than each one being
    # required on the page.
    dates = {w: _dates(w) for w in specific if _NUMERIC_DATE_RE.fullmatch(w)}
    readings = set().union(*dates.values())
    if not all(w in page or found & page for w, found in dates.items()):
        return False
    if not specific - dates.keys() - readings <= page:
        return False
    parts = {
        part.lstrip("0")
        for word in _numbers(page)
        for part in _NUMBER_PARTS_RE.split(word.lstrip("$€£"))
    }
    return all(w in page or w.lstrip("0") in parts for w in numbers - specific)


def _numbers(facts: set[str]) -> set[str]:
    """The numbers, dates, amounts and codes among `facts`."""
    return {w for w in facts if _NUMERIC_RE.match(w)}


def _is_specific(number: str) -> bool:
    """A full date, a code or an amount; not a bare year or a small count."""
    return len(number) >= 5 or not number.lstrip("$€£").isdigit()


def _best_support(
    chunks: list[set[str]],
    facts: set[str],
    names: set[str] | None = None,
    *,
    same_document_as: int | None = None,
    documents: list[str] | None = None,
) -> int | None:
    """
    The 1-based source whose text covers most of `facts`, if any covers
    enough. With `documents`, only chunks of the same document as source
    `same_document_as` are candidates.
    """
    docs = documents or []
    document = None
    if same_document_as and 1 <= same_document_as <= len(docs):
        document = docs[same_document_as - 1]
    best, best_share = None, 0.0
    for n, chunk in enumerate(chunks, 1):
        if document is not None and n <= len(docs) and docs[n - 1] != document:
            continue
        share = len(facts & chunk) / len(facts)
        if share > best_share and _supports(chunk, facts, names):
            best, best_share = n, share
    return best
