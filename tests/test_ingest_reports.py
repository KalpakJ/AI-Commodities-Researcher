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


PROSE = (
    "Storage withdrawals rose sharply this week as a cold spell reached northwest Europe, "
    "and LNG send-out stayed close to its seasonal high while pipeline imports were steady."
)


def test_pdf_passages_stay_on_their_page() -> None:
    pieces = reports.chunk_pages([PROSE, "", PROSE], "pdf")
    assert pieces == [(1, PROSE), (3, PROSE)]
    assert reports.chunk_pages([PROSE], "html") == [(None, PROSE)]


@pytest.mark.parametrize(
    "junk",
    [
        "1 Introduction ........................ 5 2 Supply ........................ 9 "
        "3 Demand ........................ 14 4 Storage ........................ 21",
        "15 4 48 20 7 16 23 19 3 4 2 4 10 5 22 22 22 2 9 9 7 2 5 4 9 5 14 0 10 20 30 40 50",
        "@eu-acer.bsky.social linkedin.com/company/eu-acer info@acer.europa.eu acer.europa.eu",
        "Figure 26. Cold Winter case.",
    ],
)
def test_tables_of_contents_chart_axes_and_covers_are_dropped(junk: str) -> None:
    assert not reports.is_prose(junk)
    assert reports.chunk_pages([junk], "pdf") == []


def test_running_headers_and_page_numbers_are_removed() -> None:
    topics = ["storage", "LNG", "demand", "supply", "prices"]
    raw = [
        f"Winter Supply Outlook 2025/26 SO0071-25 October 2025\nPage {n} of 56\n"
        f"This page is about {topic}.\nMore on {topic}.\nFigure {n}.\nA note on {topic}.\n"
        f"Ends with {topic}.\nClosing {topic}.\n{n}"
        for n, topic in enumerate(topics, start=1)
    ]
    cleaned = reports.drop_running_lines(raw)
    lines = cleaned[2].splitlines()
    # The header, the page line and the page number go; "Figure 3." in mid-page stays.
    assert lines[0] == "This page is about demand."
    assert "Figure 3." in lines
    assert lines[-1] == "Closing demand."
    assert reports.drop_running_lines(raw[:3]) == raw[:3]  # too few pages to tell


def test_private_use_glyphs_are_removed() -> None:
    assert reports.paragraphs("\uf03e In the Cold Winter case") == ["In the Cold Winter case"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("News 7.7.2026 The EU will need more LNG", date(2026, 7, 7)),
        ("Press release April 9, 2026 Europe's gas security", date(2026, 4, 9)),
        ("Brussels, 13 November 2026. ENTSO-E publishes", date(2026, 11, 13)),
        ("Published 23.4.2026, last updated on 30.10.2026", date(2026, 4, 23)),
        ("No date here, only 90% and 2026 targets", None),
    ],
)
def test_date_in_text(text: str, expected: date | None) -> None:
    assert reports.date_in_text(text) == expected


def test_html_date_printed_under_the_headline_is_found() -> None:
    body = "<p>" + PROSE + "</p>"
    html = f"<html><body><main><h1>Gas news</h1><p>7.7.2026</p>{body * 4}</main></body></html>"
    assert reports.extract_html(html.encode()).published_on == date(2026, 7, 7)


def test_press_release_boilerplate_tail_is_cut() -> None:
    body = [PROSE, PROSE, PROSE, "For media enquiries contact press", "About ENTSO-E ..."]
    assert reports.drop_boilerplate_tail(body) == [PROSE] * 3
    gie = [PROSE, PROSE, "Note to editors", "Who is GIE?", "Downloads"]
    assert reports.drop_boilerplate_tail(gie) == [PROSE] * 2
    assert reports.drop_boilerplate_tail(["Share this", PROSE]) == ["Share this", PROSE]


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


ACER_STYLE_HTML = f"""<html><head><title>ACER</title></head><body><main>
<div>[custom-twitter-feeds feed=6]</div>
<div>23.4.2026</div><h1>Middle East impact on EU gas storage</h1>
<figcaption>Middle East impact on EU gas storage</figcaption>
<div>Last updated on 15.12.2026</div><div>Share on:</div>
<p>To access social media, you must accept cookies.</p><div>Image</div>
<p>{PROSE} One.</p><p>{PROSE} Two.</p><p>{PROSE} Three.</p>
<h2>\u2193 Related News</h2>
<div><a href="/n1">ACER opinion on the Slovenian tariff methodology</a></div>
<div>13 November 2026</div><div><a href="/n1">Read More</a></div>
</main></body></html>"""

MENU_ONLY_HTML = (
    "<html><body><div class='menu'><ul>"
    + "".join(
        f"<li><a href='/{i}'>Menu item number {i} about our governance and members</a></li>"
        for i in range(30)
    )
    + "</ul></div></body></html>"
)


def test_news_page_widgets_and_related_news_are_dropped() -> None:
    page = reports.extract_html(ACER_STYLE_HTML.encode())
    assert page.published_on == date(2026, 4, 23)
    assert page.text.split("\n\n")[:2] == ["23.4.2026", "Middle East impact on EU gas storage"]
    for junk in (
        "Last updated",
        "Share on",
        "cookies",
        "Image",
        "Related",
        "Slovenian",
        "Read",
        "twitter",
    ):
        assert junk not in page.text
    assert page.text.count(PROSE) == 3


def test_a_page_that_is_only_a_menu_has_no_text() -> None:
    assert reports.extract_html(MENU_ONLY_HTML.encode()).text == ""


def test_a_menu_only_page_is_refused_at_ingest() -> None:
    url = "https://www.gie.test/2026/04/09/press/"
    client = _client({url: httpx.Response(200, html=MENU_ONLY_HTML)})
    with pytest.raises(QualityError, match="text_length"):
        cli.ingest_report(
            reports.ReportSource(url=url, publisher="GIE"),
            client=client,
            embedder=HashEmbedder(),
            stored=lambda _: None,
            write=lambda d, c: 0,
            today=TODAY,
        )


def test_page_number_and_table_of_contents_lines_are_dropped() -> None:
    raw = "\n".join(
        [
            "Page 32 of 56 supply, and 31% for LNG",
            "Seasonal spreads \u2026\u2026\u2026\u2026 12",
            "38 3.9 High demand events ............ 41",
            "32",
            "Body line one.",
        ]
    )
    assert reports.drop_layout_lines(raw) == "supply, and 31% for LNG\nBody line one."
