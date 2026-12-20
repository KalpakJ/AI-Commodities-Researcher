"""Report passages in Postgres + pgvector: store, replace and hybrid search, directly and
through the MCP tool. Run with `uv run pytest -m integration` after `docker compose up -d`."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime

import anyio
import psycopg
import pytest

from gasdesk.ingest import reports
from gasdesk.mcp_server import server, tools
from gasdesk.store import reports as store
from gasdesk.store.arctic import TimeSeriesStore
from gasdesk.store.embeddings import HashEmbedder

pytestmark = pytest.mark.integration

Conn = psycopg.Connection[tuple[object, ...]]
TODAY = date(2026, 12, 18)
EMBEDDER = HashEmbedder()

DOCS = [
    (
        "https://acer.test/news/lng",
        "ACER",
        "EU will need higher LNG imports",
        date(2026, 10, 27),
        [
            "ACER expects the EU to need 15% more LNG imports to refill gas storage.",
            "Summer-winter spreads are too narrow to reward injection.",
        ],
    ),
    (
        "https://entsog.test/wso.pdf",
        "ENTSOG",
        "Winter Supply Outlook 2026/27",
        date(2026, 10, 8),
        [
            "A cold winter could leave a supply shortfall of up to 15% of demand.",
            "Norwegian maintenance at Troll reduces pipeline supply in September.",
        ],
    ),
    (
        "https://gie.test/2026/12/10/storage",
        "GIE",
        "Storage withdrawals accelerate",
        date(2026, 12, 10),
        ["Cold weather in early December drove record storage withdrawals across the EU."],
    ),
]


def _store_all(conn: Conn) -> None:
    for url, publisher, title, published, texts in DOCS:
        document = reports.ReportDocument(
            source_url=url,
            source=publisher,
            title=title,
            published_on=published,
            content_type="pdf" if url.endswith(".pdf") else "html",
            content_sha256=reports.sha256(" ".join(texts)),
            text_chars=2000,
            pages=1,
            embedding_model=EMBEDDER.name,
            ingested_at_utc=datetime(2026, 12, 18, tzinfo=UTC),
        )
        vectors = EMBEDDER.embed_passages(texts)
        chunks = [
            reports.ReportChunk(
                source_url=url,
                chunk_no=n,
                page=1 if url.endswith(".pdf") else None,
                text=t,
                embedding=v,
            )
            for n, (t, v) in enumerate(zip(texts, vectors, strict=True))
        ]
        store.replace_document(conn, document, chunks)


@pytest.fixture
def loaded(conn: Conn) -> Conn:
    _store_all(conn)
    return conn


def _search(conn: Conn, query: str, **kw: object) -> list[store.Hit]:
    args: dict[str, object] = {
        "model": EMBEDDER.name,
        "start": date(2000, 1, 1),
        "end": TODAY,
    } | kw
    return store.search(conn, query, EMBEDDER.embed_query(query), **args)  # type: ignore[arg-type]


def test_search_finds_the_matching_passage_first(loaded: Conn) -> None:
    [top, *_] = _search(loaded, "Troll maintenance Norway pipeline")
    assert top.source_url == "https://entsog.test/wso.pdf"
    assert "Troll" in top.text
    assert top.page == 1


def test_search_filters_by_date_and_publisher(loaded: Conn) -> None:
    hits = _search(loaded, "storage", start=date(2026, 12, 1))
    assert {h.publisher for h in hits} == {"GIE"}
    hits = _search(loaded, "storage LNG", publisher="acer")
    assert {h.publisher for h in hits} == {"ACER"}
    assert _search(loaded, "storage", model="another-model") == []


def test_replace_document_drops_old_passages(loaded: Conn) -> None:
    assert store.stored_version(loaded, "https://acer.test/news/lng") == (
        reports.sha256(" ".join(DOCS[0][4])),
        EMBEDDER.name,
    )
    url, publisher, title, published, _ = DOCS[0]
    [vector] = EMBEDDER.embed_passages(["Only one passage now."])
    document = reports.ReportDocument(
        source_url=url,
        source=publisher,
        title=title,
        published_on=published,
        content_type="html",
        content_sha256="new",
        text_chars=500,
        pages=1,
        embedding_model=EMBEDDER.name,
        ingested_at_utc=datetime(2026, 12, 19, tzinfo=UTC),
    )
    chunk = reports.ReportChunk(
        source_url=url, chunk_no=0, page=None, text="Only one passage now.", embedding=vector
    )
    store.replace_document(loaded, document, [chunk])
    row = loaded.execute(
        "SELECT count(*) FROM report_chunks WHERE source_url = %s", (url,)
    ).fetchone()
    assert row == (1,)
    assert store.stored_range(loaded, EMBEDDER.name) == (3, date(2026, 10, 8), date(2026, 12, 10))


def test_tool_cites_each_document_once(loaded: Conn) -> None:
    result = tools.search_reports(
        loaded, EMBEDDER, "ACER LNG imports injection spreads", None, None, None, 6, today=TODAY
    )
    urls = [p.url for p in result.data]
    assert len(urls) > len(set(urls))  # several passages of one document...
    assert sorted(c.url for c in result.source) == sorted(set(urls))  # ...one citation each
    acer = next(c for c in result.source if c.url == "https://acer.test/news/lng")
    assert acer.dataset == "ACER: EU will need higher LNG imports"
    assert acer.first_date == acer.last_date == date(2026, 10, 27)


def test_tool_says_what_is_stored_when_nothing_matches(loaded: Conn) -> None:
    with pytest.raises(tools.NoData, match="3 report\\(s\\) stored, published 2026-10-08"):
        tools.search_reports(
            loaded, EMBEDDER, "LNG", date(2025, 1, 1), date(2025, 2, 1), None, 6, today=TODAY
        )


def test_tool_on_an_empty_store_says_to_ingest(conn: Conn) -> None:
    with pytest.raises(tools.NoData, match="gasdesk ingest reports"):
        tools.search_reports(conn, EMBEDDER, "LNG", None, None, None, 6, today=TODAY)


def test_server_search_reports(loaded: Conn) -> None:
    @contextmanager
    def use_fixture() -> Iterator[Conn]:
        yield loaded

    backends = server.Backends(
        connect=use_fixture,
        store=lambda: pytest.fail("not used"),
        today=lambda: TODAY,
        embedder=lambda: EMBEDDER,
    )
    ok, text = anyio.run(
        server.call_tool,
        backends,
        "search_reports",
        {"query": "cold winter shortfall", "publisher": "ENTSOG", "limit": 2},
    )
    assert ok, text
    body = json.loads(text)
    assert body["data"][0]["title"] == "Winter Supply Outlook 2026/27"
    assert body["source"] == [
        {
            "dataset": "ENTSOG: Winter Supply Outlook 2026/27",
            "first_date": "2026-10-08",
            "last_date": "2026-10-08",
            "url": "https://entsog.test/wso.pdf",
        }
    ]


def test_why_answer_cites_prices_and_a_report(loaded: Conn, price_store: TimeSeriesStore) -> None:
    """The agent loop with a scripted model: measure the move, search the news, cite both."""
    from tests.test_agent_loop import ScriptedModel, ask

    @contextmanager
    def use_fixture() -> Iterator[Conn]:
        yield loaded

    backends = server.Backends(
        connect=use_fixture,
        store=lambda: price_store,
        today=lambda: TODAY,
        embedder=lambda: EMBEDDER,
    )
    plan = json.dumps(
        {
            "steps": [
                {"tool": "get_prices", "purpose": "TTF 15 to 17 Dec"},
                {"tool": "search_reports", "purpose": "news on the move"},
            ]
        }
    )
    calls = {
        "get_prices": {"series": "ttf", "start": "2026-12-15"},
        "search_reports": {
            "query": "cold weather storage withdrawals",
            "published_from": "2026-12-01",
        },
    }
    answer_text = (
        "TTF fell from 30.1 on 15 Dec to 29.8 EUR/MWh on 17 Dec 2026 [S1]. "
        "GIE reported on 10 Dec 2026 that cold weather drove record storage withdrawals [S2]."
    )
    model = ScriptedModel(plan, calls, answer_text)
    answer = ask(model, backends, "Why did TTF move?")
    assert not answer.refused, answer.issues
    assert [s.dataset for s in answer.sources] == [
        "Yahoo Finance TTF=F",
        "GIE: Storage withdrawals accelerate",
    ]
    assert "[S2] GIE: Storage withdrawals accelerate, 2026-12-10: https://gie.test/" in (
        answer.markdown()
    )


def test_an_unrelated_query_finds_nothing_rather_than_neighbours(loaded: Conn) -> None:
    assert _search(loaded, "chocolate cake recipe") != []  # no floor: nearest neighbours
    assert _search(loaded, "chocolate cake recipe", min_similarity=0.2) == []
    with pytest.raises(tools.NoData, match="are about 'chocolate cake recipe'"):
        tools.search_reports(
            loaded, EMBEDDER, "chocolate cake recipe", None, None, None, 6, today=TODAY
        )


def test_a_keyword_match_passes_the_floor(loaded: Conn) -> None:
    hits = _search(loaded, "Troll", min_similarity=0.99)  # no vector is that close
    assert [h.source_url for h in hits] == ["https://entsog.test/wso.pdf"]
