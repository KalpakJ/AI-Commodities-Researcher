from collections.abc import Sequence
from datetime import UTC, date, datetime

import httpx
import pytest

from gasdesk import cli
from gasdesk.ingest import reports
from gasdesk.ingest.quality import QualityError
from gasdesk.store.embeddings import DIMENSIONS, HashEmbedder
from tests.reports_helpers import NEWS_HTML, OUTLOOK_PDF, PAGE_URL, PDF_URL

TODAY = date(2026, 12, 18)


# --- extraction --------------------------------------------------------------------------------


def test_html_keeps_the_article_and_drops_page_chrome() -> None:
    page = reports.extract_html(NEWS_HTML.encode())
    assert page.content_type == "html"
    assert page.title == "EU will need higher LNG imports to refill gas storage"
    assert page.published_on == date(2026, 10, 27)
    text = page.text
    assert "15% more LNG imports" in text
    assert "Troll" in text
    for chrome in ("Cookie settings", "tracking", "newsletter", "Home"):
        assert chrome not in text


def test_html_without_a_main_part_uses_the_body_and_time_tag() -> None:
    body = "<p>" + "Storage withdrawals were heavy this week. " * 20 + "</p>"
    html = f"<html><head><title>GIE news</title></head><body>{body}"
    html += '<time datetime="2026-12-01">1 Dec</time></body></html>'
    page = reports.extract_html(html.encode())
    assert page.title == "GIE news"
    assert page.published_on == date(2026, 12, 1)
    assert page.text.startswith("Storage withdrawals were heavy")


def test_pdf_pages_title_and_creation_date() -> None:
    pdf = reports.extract_pdf(OUTLOOK_PDF)
    assert pdf.content_type == "pdf"
    assert pdf.title == "ENTSOG Winter Supply Outlook 2026/27"
    assert pdf.published_on == date(2026, 10, 8)
    assert len(pdf.pages) == 2
    assert "shortfall of up to 15% of demand" in pdf.pages[0]
    assert "6.5 TWh per day" in pdf.pages[1]


def test_pdf_lines_reflow_into_paragraphs() -> None:
    raw = "Storage is low-\ner than last year\nand falling.\n\nNew paragraph here."
    assert reports.pdf_page_text(raw) == (
        "Storage is lower than last year and falling.\n\nNew paragraph here."
    )


def test_fetch_detects_pdf_by_header_or_magic_bytes() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(".pdf"):
            return httpx.Response(200, content=OUTLOOK_PDF)  # no content type
        assert "GasDesk" in request.headers["user-agent"]
        return httpx.Response(200, html=NEWS_HTML)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert reports.fetch(PDF_URL, client)[1] == "pdf"
    assert reports.fetch(PAGE_URL, client)[1] == "html"


# --- dates and titles --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2026-11-13T09:00:00+01:00", date(2026, 11, 13)),
        ("2026-11-13", date(2026, 11, 13)),
        ("13/11/2026", None),
        ("2026-02-30", None),
        (None, None),
    ],
)
def test_parse_iso_date(value: str | None, expected: date | None) -> None:
    assert reports.parse_iso_date(value) == expected


def test_date_from_url() -> None:
    assert reports.date_from_url(PAGE_URL) == date(2026, 10, 27)
    assert reports.date_from_url(PDF_URL) is None


def test_fallback_title_reads_the_file_name() -> None:
    assert reports.fallback_title(PDF_URL) == "Winter Supply Outlook 2026 27"


def test_catalogue_wins_over_the_document_and_the_url() -> None:
    page = reports.extract_html(NEWS_HTML.encode())
    plain = reports.ReportSource(url=PAGE_URL, publisher="ACER")
    assert reports.resolve_metadata(plain, page) == (page.title, date(2026, 10, 27))
    curated = reports.ReportSource(
        url=PAGE_URL, publisher="ACER", title="Curated", published_on=date(2026, 10, 26)
    )
    assert reports.resolve_metadata(curated, page) == ("Curated", date(2026, 10, 26))
    bare = reports.Extracted("html", ["text"])
    assert reports.resolve_metadata(plain, bare)[1] == date(2026, 10, 27)  # from the URL


def test_catalogue_is_valid_and_unique() -> None:
    catalogue = reports.load_catalogue()
    assert len(catalogue) >= 8
    urls = [str(s.url) for s in catalogue]
    assert len(urls) == len(set(urls))
    assert {s.publisher for s in catalogue} >= {"GIE", "ACER", "ENTSOG", "ENTSO-E"}


# --- chunking ----------------------------------------------------------------------------------


def test_chunks_respect_the_limit_and_keep_every_word() -> None:
    sentence = "Storage withdrawals rose as temperatures fell below normal. "
    text = "\n\n".join([sentence * 3, sentence * 40, "Short closing paragraph."])
    chunks = reports.chunk_text(text, limit=300)
    assert all(len(c) <= 300 for c in chunks)
    assert len(chunks) > 5
    assert " ".join(chunks).split() == text.split()


def test_a_word_longer_than_the_limit_is_hard_split() -> None:
    chunks = reports.chunk_text("x" * 700, limit=300)
    assert [len(c) for c in chunks] == [300, 300, 100]


def test_pdf_passages_stay_on_their_page() -> None:
    pieces = reports.chunk_pages(["Page one text.", "", "Page three text."], "pdf")
    assert pieces == [(1, "Page one text."), (3, "Page three text.")]
    assert reports.chunk_pages(["Web text."], "html") == [(None, "Web text.")]


# --- quality -----------------------------------------------------------------------------------


def _document(**changes: object) -> reports.ReportDocument:
    fields: dict[str, object] = {
        "source_url": PAGE_URL,
        "source": "ACER",
        "title": "t",
        "published_on": date(2026, 10, 27),
        "content_type": "html",
        "content_sha256": "x",
        "text_chars": 2000,
        "pages": 1,
        "embedding_model": "hash-bow-384",
        "ingested_at_utc": datetime(2026, 12, 18, tzinfo=UTC),
    }
    return reports.ReportDocument.model_validate(fields | changes)


def _chunk(n: int, text: str = "t", embedding: list[float] | None = None) -> reports.ReportChunk:
    vector = embedding if embedding is not None else [0.1] * DIMENSIONS
    return reports.ReportChunk(
        source_url=PAGE_URL, chunk_no=n, page=None, text=text, embedding=vector
    )


def test_a_good_document_passes() -> None:
    assert reports.check(_document(), [_chunk(0, "a"), _chunk(1, "b")], TODAY) == []


@pytest.mark.parametrize(
    ("document", "chunks", "check", "severity"),
    [
        (_document(text_chars=120), [_chunk(0)], "text_length", "error"),
        (_document(published_on=date(2027, 1, 5)), [_chunk(0)], "published_on", "error"),
        (_document(published_on=date(2009, 1, 5)), [_chunk(0)], "published_on", "warning"),
        (_document(), [], "chunks", "error"),
        (_document(), [_chunk(0, embedding=[0.1] * 10)], "embedding", "error"),
        (_document(), [_chunk(0, embedding=[float("nan")] * DIMENSIONS)], "embedding", "error"),
        (_document(), [_chunk(n, "same") for n in range(5)], "duplicates", "warning"),
    ],
)
def test_quality_checks(
    document: reports.ReportDocument,
    chunks: list[reports.ReportChunk],
    check: str,
    severity: str,
) -> None:
    issues = reports.check(document, chunks, TODAY)
    assert [(i.check, i.severity) for i in issues] == [(check, severity)]


# --- ingest (fetch, extract, embed, check, store) ------------------------------------------------


class FakeStore:
    def __init__(self) -> None:
        self.documents: dict[str, tuple[reports.ReportDocument, list[reports.ReportChunk]]] = {}

    def stored(self, url: str) -> tuple[str, str] | None:
        if url not in self.documents:
            return None
        document = self.documents[url][0]
        return document.content_sha256, document.embedding_model

    def write(self, document: reports.ReportDocument, chunks: Sequence[reports.ReportChunk]) -> int:
        self.documents[document.source_url] = (document, list(chunks))
        return len(chunks)


def _client(pages: dict[str, httpx.Response]) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(lambda r: pages[str(r.url)]))


def test_ingest_stores_html_and_pdf_then_skips_unchanged() -> None:
    client = _client(
        {
            PAGE_URL: httpx.Response(200, html=NEWS_HTML),
            "https://www.entsog.test/files/Winter%20Supply%20Outlook%202026_27.pdf": (
                httpx.Response(
                    200, content=OUTLOOK_PDF, headers={"content-type": "application/pdf"}
                )
            ),
        }
    )
    sources = [
        reports.ReportSource(url=PAGE_URL, publisher="ACER"),
        reports.ReportSource(url=PDF_URL, publisher="ENTSOG"),
    ]
    store = FakeStore()
    embedder = HashEmbedder()

    def run(force: bool = False) -> tuple[int, int, list[str]]:
        return cli.ingest_reports(
            sources,
            client=client,
            embedder=embedder,
            stored=store.stored,
            write=store.write,
            today=TODAY,
            force=force,
        )

    written, skipped, failed = run()
    assert failed == []
    assert skipped == 0
    assert written == sum(len(c) for _, c in store.documents.values())

    news, news_chunks = store.documents[PAGE_URL]
    assert (news.source, news.published_on, news.content_type) == (
        "ACER",
        date(2026, 10, 27),
        "html",
    )
    assert all(len(c.embedding) == DIMENSIONS for c in news_chunks)
    pdf_url = str(sources[1].url)
    outlook, outlook_chunks = store.documents[pdf_url]
    assert (outlook.title, outlook.pages) == ("ENTSOG Winter Supply Outlook 2026/27", 2)
    assert [c.page for c in outlook_chunks] == [1, 2]

    assert run() == (0, 2, [])
    assert run(force=True)[1] == 0


def test_one_failure_does_not_stop_the_rest() -> None:
    client = _client(
        {
            "https://gone.test/report.pdf": httpx.Response(404),
            PAGE_URL: httpx.Response(200, html=NEWS_HTML),
        }
    )
    sources = [
        reports.ReportSource(url="https://gone.test/report.pdf", publisher="GIE"),
        reports.ReportSource(url=PAGE_URL, publisher="ACER"),
    ]
    store = FakeStore()
    written, _, failed = cli.ingest_reports(
        sources,
        client=client,
        embedder=HashEmbedder(),
        stored=store.stored,
        write=store.write,
        today=TODAY,
    )
    assert written > 0
    assert list(store.documents) == [PAGE_URL]
    assert len(failed) == 1
    assert "gone.test" in failed[0]
    assert "404" in failed[0]


def test_a_document_without_a_date_is_refused() -> None:
    url = "https://www.gie.test/press/storage-update/"
    html = f"<html><body><main>{'<p>Storage is filling slowly this season.</p>' * 30}</main>"
    client = _client({url: httpx.Response(200, html=html + "</body></html>")})
    with pytest.raises(QualityError, match="no publication date"):
        cli.ingest_report(
            reports.ReportSource(url=url, publisher="GIE"),
            client=client,
            embedder=HashEmbedder(),
            stored=lambda _: None,
            write=lambda d, c: 0,
            today=TODAY,
        )


def test_a_cookie_wall_is_refused() -> None:
    url = "https://www.gie.test/2026/12/01/cookies/"
    client = _client({url: httpx.Response(200, html="<p>Please accept cookies.</p>")})
    with pytest.raises(QualityError, match="text_length"):
        cli.ingest_report(
            reports.ReportSource(url=url, publisher="GIE"),
            client=client,
            embedder=HashEmbedder(),
            stored=lambda _: None,
            write=lambda d, c: 0,
            today=TODAY,
        )


def test_cli_url_needs_a_publisher() -> None:
    assert cli.main(["ingest", "reports", "--url", PAGE_URL, "--dry-run"]) == 2
