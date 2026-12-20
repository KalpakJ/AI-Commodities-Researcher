"""Gas market reports and news (GIE, ACER, ENTSOG, ENTSO-E): fetch, extract text, chunk.

The documents to load are listed in `report_sources.json` (a curated catalogue: URL, publisher
and, where the page does not say, title and publication date). Any other public HTML page or PDF
can be added with `gasdesk ingest reports --url`. None of these publishers offers a working RSS
feed, so new reports are added to the catalogue by hand.

Each document becomes one `ReportDocument` row and a list of `ReportChunk` passages of about
`CHUNK_CHARS` characters, split on paragraph and sentence boundaries and tagged with their PDF
page. Passages are what the agent retrieves and cites: document title, publication date, URL.

A document is re-embedded only when its text changes (SHA-256 of the extracted text) or the
embedding model changes, so a daily re-run costs one download per document and no embedding.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from html.parser import HTMLParser
from importlib import resources
from typing import Final, Literal
from urllib.parse import unquote, urlparse

import httpx
from pydantic import BaseModel, ConfigDict, Field, HttpUrl

from gasdesk.ingest.common import get_response
from gasdesk.ingest.quality import QualityIssue
from gasdesk.store.embeddings import DIMENSIONS

CHUNK_CHARS: Final = 1200  # target passage size: a few paragraphs, ~250 tokens
MIN_TEXT_CHARS: Final = 400  # less than this is a cookie wall, a JS shell or a failed extract
USER_AGENT: Final = (
    "GasDesk/0.1 (open-source research agent; github.com/kalpakj/ai-commodities-researcher)"
)

ContentType = Literal["html", "pdf"]


class ReportSource(BaseModel):
    """One catalogue entry. Title and date are optional: they are read from the page or PDF
    when missing, and the catalogue wins when both are present."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    url: HttpUrl
    publisher: str = Field(min_length=1, description="GIE, ACER, ENTSOG, ENTSO-E, ...")
    title: str | None = None
    published_on: date | None = None


class ReportDocument(BaseModel):
    """A stored report (table `report_documents`). `source` is the publisher."""

    source_url: str
    source: str
    title: str
    published_on: date
    content_type: ContentType
    content_sha256: str
    text_chars: int
    pages: int
    embedding_model: str
    ingested_at_utc: datetime


class ReportChunk(BaseModel):
    """One passage of a report (table `report_chunks`)."""

    source_url: str
    chunk_no: int
    page: int | None  # 1-based PDF page; None for HTML
    text: str
    embedding: list[float]


@dataclass
class Extracted:
    """Text pulled from a fetched document, before chunking."""

    content_type: ContentType
    pages: list[str]  # one entry per PDF page; HTML is a single page
    title: str | None = None
    published_on: date | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n\n".join(self.pages)


def load_catalogue() -> list[ReportSource]:
    text = resources.files("gasdesk.ingest").joinpath("report_sources.json").read_text("utf-8")
    return [ReportSource.model_validate(entry) for entry in json.loads(text)]


# ---------------------------------------------------------------------------------------------
# Fetch
# ---------------------------------------------------------------------------------------------


def fetch(url: str, client: httpx.Client) -> tuple[bytes, ContentType]:
    response = get_response(client, url, headers={"User-Agent": USER_AGENT})
    is_pdf = "pdf" in response.headers.get("content-type", "") or response.content[:5] == b"%PDF-"
    return response.content, "pdf" if is_pdf else "html"


def extract(content: bytes, content_type: ContentType) -> Extracted:
    return extract_pdf(content) if content_type == "pdf" else extract_html(content)


# ---------------------------------------------------------------------------------------------
# Dates
# ---------------------------------------------------------------------------------------------

_ISO_DATE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
_URL_DATE = re.compile(r"/(20\d{2})/(\d{1,2})/(\d{1,2})/")


def parse_iso_date(value: str | None) -> date | None:
    """The date at the start of an ISO 8601 date or timestamp, e.g. '2026-11-13T09:00:00+01:00'."""
    if not value:
        return None
    match = _ISO_DATE.search(value)
    if match is None:
        return None
    try:
        return date(int(match[1]), int(match[2]), int(match[3]))
    except ValueError:
        return None


DATE_SEARCH_CHARS: Final = 400  # a page's own date is near its top, under the headline
_MONTH_NAMES: Final = {
    m: i
    for i, names in enumerate(
        [("jan", "january"), ("feb", "february"), ("mar", "march"), ("apr", "april"),
         ("may",), ("jun", "june"), ("jul", "july"), ("aug", "august"),
         ("sep", "sept", "september"), ("oct", "october"), ("nov", "november"),
         ("dec", "december")],
        start=1,
    )
    for m in names
}  # fmt: skip
_TEXT_DATES: Final = (
    # 7.7.2026 or 07/07/2026 (day first, as European sites write it)
    (re.compile(r"\b(\d{1,2})[./](\d{1,2})[./](20\d{2})\b"), ("d", "m", "y")),
    # 9 April 2026
    (re.compile(r"\b(\d{1,2})\s+([A-Za-z]{3,9})\.?\s+(20\d{2})\b"), ("d", "mon", "y")),
    # April 9, 2026
    (re.compile(r"\b([A-Za-z]{3,9})\.?\s+(\d{1,2}),?\s+(20\d{2})\b"), ("mon", "d", "y")),
)


def date_in_text(text: str) -> date | None:
    """The first date written out in the text, e.g. '7.7.2026', '9 April 2026' or
    'April 9, 2026'. Used only on the top of a page, where its own date is printed."""
    found: list[tuple[int, date]] = []
    for pattern, order in _TEXT_DATES:
        for match in pattern.finditer(text):
            parts = dict(zip(order, match.groups(), strict=True))
            month = _MONTH_NAMES.get(parts["mon"].lower()) if "mon" in parts else int(parts["m"])
            if month is None:
                continue
            try:
                found.append((match.start(), date(int(parts["y"]), month, int(parts["d"]))))
            except ValueError:
                continue
            break
    return min(found)[1] if found else None


def date_from_url(url: str) -> date | None:
    """A /YYYY/MM/DD/ date in the URL path, as in ENTSO-E and WordPress news links."""
    match = _URL_DATE.search(urlparse(url).path)
    if match is None:
        return None
    try:
        return date(int(match[1]), int(match[2]), int(match[3]))
    except ValueError:
        return None


# ---------------------------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------------------------

_SKIP: Final = frozenset(
    {"script", "style", "noscript", "nav", "header", "footer", "aside", "form", "svg", "button",
     "iframe", "template", "select"}
)  # fmt: skip
_BLOCK: Final = frozenset(
    {"p", "div", "li", "ul", "ol", "br", "tr", "table", "section", "article", "main", "h1", "h2",
     "h3", "h4", "h5", "h6", "blockquote", "figcaption", "dd", "dt"}
)  # fmt: skip
_VOID: Final = frozenset({"br", "img", "meta", "link", "input", "hr", "source", "wbr"})
_DATE_META: Final = (
    "article:published_time",
    "og:published_time",
    "datepublished",
    "dc.date",
    "dc.date.issued",
    "dcterms.date",
    "dcterms.issued",
    "citation_publication_date",
    "publication_date",
    "date",
)


class _HtmlText(HTMLParser):
    """Visible text of a page, split into paragraphs, plus its title and date metadata. Text in
    <article> or <main> is kept apart, so page chrome can be dropped when there is a main part."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.skip_depth = 0
        self.main_depth = 0
        self.in_title = False
        self.title_parts: list[str] = []
        self.meta: dict[str, str] = {}
        self.time_values: list[str] = []
        self.link_depth = 0
        self.all_parts: list[str] = []
        self.main_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {k.lower(): v or "" for k, v in attrs}
        if tag == "meta":
            key = values.get("property") or values.get("name") or values.get("itemprop") or ""
            if key and values.get("content"):
                self.meta.setdefault(key.lower(), values["content"].strip())
            return
        if tag == "time" and values.get("datetime"):
            self.time_values.append(values["datetime"])
        if tag in _VOID:
            if tag == "br":
                self._add("\n")
            return
        if tag in _SKIP:
            self.skip_depth += 1
        elif tag in ("article", "main"):
            self.main_depth += 1
        if tag == "title":
            self.in_title = True
        if tag == "a":
            self.link_depth += 1
        if tag in _BLOCK:
            self._add("\n\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP and self.skip_depth:
            self.skip_depth -= 1
        elif tag in ("article", "main") and self.main_depth:
            self.main_depth -= 1
        if tag == "title":
            self.in_title = False
        if tag == "a" and self.link_depth:
            self.link_depth -= 1
        if tag in _BLOCK:
            self._add("\n\n")

    def handle_data(self, data: str) -> None:
        if self.in_title:
            self.title_parts.append(data)
            return
        if not self.skip_depth:
            self._add(data)

    def _add(self, text: str) -> None:
        if self.link_depth and text.strip():
            text = f"{_LINK_START}{text}{_LINK_END}"
        self.all_parts.append(text)
        if self.main_depth:
            self.main_parts.append(text)


_BOILERPLATE: Final = (
    "related news",
    "related content",
    "related publications",
    "note to editors",
    "notes to editors",
    "who is gie",
    "for media enquiries",
    "media contact",
    "press contact",
    "share this",
    "about entso-e",
    "about entsog",
    "about acer",
    "about gie",
    "follow us",
    "subscribe to",
)


def drop_boilerplate_tail(body: Sequence[str]) -> list[str]:
    """Cut a press release at its closing boilerplate ('For media enquiries', 'About ENTSO-E',
    'Share this article'), if that starts after the first third of the page."""
    for i, paragraph in enumerate(body):
        start = re.sub(r"^[^A-Za-z]+", "", paragraph).lower()  # '↓ Related News'
        if i > 0 and i >= len(body) / 3 and start.startswith(_BOILERPLATE):
            return list(body[:i])
    return list(body)


_LINK_START, _LINK_END = "\x01", "\x02"  # mark link text while parsing
_LINK_TEXT = re.compile(f"{_LINK_START}[^{_LINK_END}]*{_LINK_END}")
_JUNK_PARAGRAPH = re.compile(
    r"(share on:?|share this( article| page)?|image|read more|"
    r"to access social media, you must accept cookies\.?|last updated on .*)",
    re.IGNORECASE,
)


_SHORTCODE = re.compile(r"\[[a-z][a-z0-9_-]*(?:\s+[a-z_]+=[^\]]*)*\]")  # WordPress, unrendered


def page_paragraphs(text: str) -> list[str]:
    """Paragraphs of a parsed page without its menus and widgets: a paragraph made only of link
    text (a menu item, 'Read More', a related-news title) or a known widget line ('Share on:',
    the cookie notice, 'Last updated on ...') is dropped, as are unrendered WordPress
    shortcodes and a paragraph that repeats the one before it."""
    out: list[str] = []
    for raw in re.split(r"\n\s*\n", text):
        if not re.search(r"[A-Za-z0-9]{2,}", _LINK_TEXT.sub("", raw)):
            continue
        paragraph = _clean(_SHORTCODE.sub(" ", raw.replace(_LINK_START, "").replace(_LINK_END, "")))
        if not paragraph or _JUNK_PARAGRAPH.fullmatch(paragraph):
            continue
        if out and out[-1] == paragraph:  # a headline repeated as an image caption
            continue
        out.append(paragraph)
    return out


def extract_html(content: bytes) -> Extracted:
    parser = _HtmlText()
    parser.feed(content.decode("utf-8", errors="replace"))
    parser.close()
    main = page_paragraphs("".join(parser.main_parts))
    body = (
        main
        if len(" ".join(main)) >= MIN_TEXT_CHARS
        else page_paragraphs("".join(parser.all_parts))
    )
    body = drop_boilerplate_tail(body)
    title = parser.meta.get("og:title") or _clean(" ".join(parser.title_parts)) or None
    published = next(
        (d for key in _DATE_META if (d := parse_iso_date(parser.meta.get(key))) is not None),
        None,
    ) or next((d for v in parser.time_values if (d := parse_iso_date(v)) is not None), None)
    published = published or date_in_text(" ".join(body)[:DATE_SEARCH_CHARS])
    return Extracted("html", ["\n\n".join(body)], title=title, published_on=published)


# ---------------------------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------------------------


def extract_pdf(content: bytes) -> Extracted:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(content))
    raw_pages = []
    notes = []
    for number, page in enumerate(reader.pages, start=1):
        try:
            raw_pages.append(page.extract_text() or "")
        except Exception as exc:  # one bad page should not lose the report
            raw_pages.append("")
            notes.append(f"page {number}: text extraction failed ({exc})")
    raw_pages = [drop_layout_lines(raw) for raw in drop_running_lines(raw_pages)]
    pages = [pdf_page_text(raw) for raw in raw_pages]
    if pages:  # a press release PDF ends with its contacts and "About" text
        pages[-1] = "\n\n".join(drop_boilerplate_tail(paragraphs(pages[-1])))
    meta = reader.metadata
    title = _clean(meta.title) if meta is not None and meta.title else None
    created = meta.creation_date if meta is not None else None
    return Extracted(
        "pdf",
        pages,
        title=title or None,
        published_on=created.date() if created is not None else None,
        notes=notes,
    )


def _line_key(line: str) -> str:
    """A line with its digits masked, so 'Page 3 of 56' and 'Page 4 of 56' compare equal."""
    return re.sub(r"\d+", "#", _clean(line)).lower()


EDGE_LINES: Final = 3  # running headers and footers sit in a page's first or last lines


def _edges(raw: str) -> list[tuple[int, str]]:
    lines = [(i, ln) for i, ln in enumerate(raw.splitlines()) if ln.strip()]
    if len(lines) <= 2 * EDGE_LINES:
        return lines
    return lines[:EDGE_LINES] + lines[-EDGE_LINES:]


def drop_running_lines(raw_pages: Sequence[str], share: float = 0.5) -> list[str]:
    """Remove running headers and footers: lines among a page's first or last few that recur
    (digits masked) on at least `share` of the pages of a PDF with 4 or more pages, such as
    'Winter Supply Outlook 2025/26 / Page 32 of 56', and bare page numbers. Without this every
    passage would start with the same header."""
    if len(raw_pages) < 4:
        return list(raw_pages)
    counts: dict[str, int] = {}
    for raw in raw_pages:
        for key in {_line_key(ln) for _, ln in _edges(raw)}:
            counts[key] = counts.get(key, 0) + 1
    running = {k for k, n in counts.items() if n >= share * len(raw_pages)} | {"#"}
    out = []
    for raw in raw_pages:
        drop = {i for i, ln in _edges(raw) if _line_key(ln) in running}
        out.append("\n".join(ln for i, ln in enumerate(raw.splitlines()) if i not in drop))
    return out


_PAGE_LINE = re.compile(r"\s*(page\s+)?\d+(\s*(of|/)\s*\d+)?\s*", re.IGNORECASE)
_PAGE_PREFIX = re.compile(r"^\s*page\s+\d+\s*(of|/)\s*\d+\s*", re.IGNORECASE)
_DOT_LEADER = re.compile(r"(\.\s?){4,}|\u2026{2,}|(\u2026\s?){3,}|_{4,}")


def drop_layout_lines(raw: str) -> str:
    """Remove page-number lines ('Page 32 of 56', '32') and table-of-contents lines (dot
    leaders: 'Seasonal spreads ...... 12') anywhere on a PDF page."""
    kept = []
    for line in raw.splitlines():
        if _PAGE_LINE.fullmatch(line) or _DOT_LEADER.search(line):
            continue
        kept.append(_PAGE_PREFIX.sub("", line))
    return "\n".join(kept)


def pdf_page_text(raw: str) -> str:
    """A PDF page's lines as paragraphs: words hyphenated across a line break are joined, lines
    are joined within a paragraph, and blank lines separate paragraphs."""
    return "\n\n".join(paragraphs(re.sub(r"(\w)-\n(\w)", r"\1\2", raw)))


# ---------------------------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------------------------

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


_PRIVATE_USE = re.compile("[\ue000-\uf8ff]")  # symbol-font bullets and arrows in PDFs


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", _PRIVATE_USE.sub(" ", text)).strip()


def paragraphs(text: str) -> list[str]:
    return [p for p in (_clean(x) for x in re.split(r"\n\s*\n", text)) if p]


def _units(paragraph: str, limit: int) -> list[str]:
    """A paragraph as-is if it fits, else its sentences (hard-split if one is still too long)."""
    if len(paragraph) <= limit:
        return [paragraph]
    out = []
    for sentence in _SENTENCE_END.split(paragraph):
        while len(sentence) > limit:
            cut = sentence.rfind(" ", 0, limit)
            cut = cut if cut > limit // 2 else limit
            out.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if sentence:
            out.append(sentence)
    return out


def chunk_text(text: str, limit: int = CHUNK_CHARS) -> list[str]:
    """Pack paragraphs (or sentences of long ones) into passages of at most `limit` chars."""
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs(text):
        for unit in _units(paragraph, limit):
            if current and len(current) + 1 + len(unit) > limit:
                chunks.append(current)
                current = unit
            else:
                current = f"{current}\n{unit}" if current else unit
    if current:
        chunks.append(current)
    return chunks


def chunk_pages(pages: Sequence[str], content_type: ContentType) -> list[tuple[int | None, str]]:
    """(page, passage) pairs. PDF passages never span pages, so each cites one page."""
    out: list[tuple[int | None, str]] = []
    for number, page in enumerate(pages, start=1):
        for passage in chunk_text(page):
            if is_prose(passage):
                out.append((number if content_type == "pdf" else None, passage))
    return out


MIN_PASSAGE_WORDS: Final = 20
_WORD_TOKEN: Final = re.compile("[(\"']?[A-Za-z][A-Za-z'\u2019-]*[.,;:!?)\"']*")


def is_prose(passage: str) -> bool:
    """False for passages that are not sentences: tables of contents (dot leaders and page
    numbers), chart axes, back covers with a few links. They match no question well, so a
    search with no good answer would return them as noise."""
    tokens = passage.split()
    words = [t for t in tokens if _WORD_TOKEN.fullmatch(t)]
    return len(words) >= MIN_PASSAGE_WORDS and len(words) >= 0.6 * len(tokens)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fallback_title(url: str) -> str:
    """The file or last path segment of a URL, readable: 'ACER LNG Monitoring Report 2026'."""
    name = unquote(urlparse(url).path.rstrip("/").rsplit("/", 1)[-1])
    name = re.sub(r"\.(pdf|html?)$", "", name, flags=re.I)
    return _clean(re.sub(r"[-_]+", " ", name)) or url


def resolve_metadata(source: ReportSource, extracted: Extracted) -> tuple[str, date | None]:
    """Title and publication date: the catalogue first, then the document, then the URL."""
    url = str(source.url)
    title = source.title or extracted.title or fallback_title(url)
    published = source.published_on or extracted.published_on or date_from_url(url)
    return title, published


# ---------------------------------------------------------------------------------------------
# Quality
# ---------------------------------------------------------------------------------------------


def check(
    document: ReportDocument, chunks: Sequence[ReportChunk], today: date
) -> list[QualityIssue]:
    """Checks for one document and its passages before they are stored."""
    issues = []
    label = document.source_url
    if document.text_chars < MIN_TEXT_CHARS:
        issues.append(
            QualityIssue(
                "text_length",
                "error",
                f"{label}: only {document.text_chars} chars of text (a cookie wall, a "
                "JavaScript-only page or a scanned PDF?)",
            )
        )
    if document.published_on > today:
        issues.append(
            QualityIssue("published_on", "error", f"{label}: published {document.published_on}, "
                         "after today")
        )  # fmt: skip
    if document.published_on.year < 2015:
        issues.append(
            QualityIssue("published_on", "warning", f"{label}: published {document.published_on};"
                         " check the date (PDF creation dates can be wrong)")
        )  # fmt: skip
    if not chunks:
        issues.append(QualityIssue("chunks", "error", f"{label}: no passages"))
    bad = [
        c.chunk_no
        for c in chunks
        if len(c.embedding) != DIMENSIONS or not all(map(_finite, c.embedding))
    ]
    if bad:
        issues.append(
            QualityIssue(
                "embedding",
                "error",
                f"{label}: {len(bad)} passage(s) without a finite {DIMENSIONS}-dim embedding "
                f"(e.g. passage {bad[0]})",
            )
        )
    texts = [c.text for c in chunks]
    repeats = len(texts) - len(set(texts))
    if texts and repeats / len(texts) > 0.2:
        issues.append(
            QualityIssue(
                "duplicates", "warning", f"{label}: {repeats} of {len(texts)} passages repeat"
            )
        )
    return issues


def _finite(x: float) -> bool:
    return x == x and abs(x) != float("inf")
