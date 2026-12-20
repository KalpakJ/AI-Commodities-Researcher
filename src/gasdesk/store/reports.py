"""Report passages in Postgres + pgvector: store a document, and search its passages.

Search is hybrid. Passages are ranked twice, by cosine distance to the query embedding (pgvector
HNSW index) and by Postgres full-text rank (GIN index), and the two lists are merged with
reciprocal rank fusion (RRF): score = sum of 1 / (RRF_K + rank) over the lists a passage is in.
Embeddings find passages that say the same thing in other words; full text finds exact terms
such as "Norwegian outage" or "Gate terminal" that small embedding models blur.

A passage must be relevant on at least one count: its cosine similarity to the query is at
least the embedder's `min_similarity`, or it matches the query's words. Without that floor a
query with no answer in the corpus ("Troll outage") would still return its nearest neighbours,
and the agent would be handed unrelated passages to cite instead of "nothing found".
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Final

import psycopg
from psycopg.rows import dict_row

from gasdesk.ingest.reports import ReportChunk, ReportDocument

Conn = psycopg.Connection[tuple[object, ...]]

RRF_K: Final = 60  # the usual constant; damps the weight of the very top ranks
CANDIDATES: Final = 40  # passages taken from each ranking before fusion


def vector_literal(vector: Sequence[float]) -> str:
    """A pgvector text literal, '[0.1,0.2,...]', so no client-side adapter is needed."""
    return "[" + ",".join(f"{x:.7g}" for x in vector) + "]"


def stored_version(conn: Conn, source_url: str) -> tuple[str, str] | None:
    """(content_sha256, embedding_model) of the stored document, or None."""
    row = conn.execute(
        "SELECT content_sha256, embedding_model FROM report_documents WHERE source_url = %s",
        (source_url,),
    ).fetchone()
    return None if row is None else (str(row[0]), str(row[1]))


def replace_document(conn: Conn, document: ReportDocument, chunks: Sequence[ReportChunk]) -> int:
    """Store a document and its passages in one transaction, replacing any earlier version.
    Returns the number of passages written."""
    columns = list(ReportDocument.model_fields)
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("DELETE FROM report_documents WHERE source_url = %s", (document.source_url,))
        cur.execute(
            (
                f"INSERT INTO report_documents ({', '.join(columns)}) "
                f"VALUES ({', '.join(['%s'] * len(columns))})"
            ).encode(),
            tuple(getattr(document, c) for c in columns),
        )
        cur.executemany(
            "INSERT INTO report_chunks (source_url, chunk_no, page, text, embedding) "
            "VALUES (%s, %s, %s, %s, %s::vector)",
            [
                (c.source_url, c.chunk_no, c.page, c.text, vector_literal(c.embedding))
                for c in chunks
            ],
        )
    conn.commit()
    return len(chunks)


@dataclass(frozen=True)
class Hit:
    source_url: str
    publisher: str
    title: str
    published_on: date
    page: int | None
    chunk_no: int
    text: str
    score: float


_SEARCH: Final = f"""
WITH docs AS (
    SELECT source_url FROM report_documents
    WHERE embedding_model = %(model)s
      AND published_on BETWEEN %(start)s AND %(end)s
      AND (%(publisher)s::text IS NULL OR lower(source) = lower(%(publisher)s::text))
),
by_vector AS (
    SELECT c.source_url, c.chunk_no,
           row_number() OVER (ORDER BY c.embedding <=> %(vector)s::vector) AS rank
    FROM report_chunks c JOIN docs USING (source_url)
    WHERE c.embedding <=> %(vector)s::vector <= %(max_distance)s
    ORDER BY c.embedding <=> %(vector)s::vector
    LIMIT {CANDIDATES}
),
by_text AS (
    SELECT c.source_url, c.chunk_no,
           row_number() OVER (ORDER BY ts_rank_cd(c.text_search, q) DESC) AS rank
    FROM report_chunks c JOIN docs USING (source_url),
         websearch_to_tsquery('english', %(query)s) AS q
    WHERE c.text_search @@ q
    ORDER BY ts_rank_cd(c.text_search, q) DESC
    LIMIT {CANDIDATES}
),
fused AS (
    SELECT source_url, chunk_no, sum(1.0 / ({RRF_K} + rank)) AS score
    FROM (SELECT * FROM by_vector UNION ALL SELECT * FROM by_text) ranked
    GROUP BY source_url, chunk_no
)
SELECT f.source_url, d.source AS publisher, d.title, d.published_on, c.page, c.chunk_no,
       c.text, f.score::float8 AS score
FROM fused f
JOIN report_chunks c USING (source_url, chunk_no)
JOIN report_documents d USING (source_url)
ORDER BY f.score DESC, d.published_on DESC, f.source_url, f.chunk_no
LIMIT %(limit)s
"""


def search(
    conn: Conn,
    query: str,
    query_vector: Sequence[float],
    *,
    model: str,
    start: date,
    end: date,
    publisher: str | None = None,
    limit: int = 6,
    min_similarity: float = 0.0,
) -> list[Hit]:
    """The best `limit` passages for the query among documents published in [start, end] that
    match its words or have at least `min_similarity` cosine similarity to it."""
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            _SEARCH.encode(),
            {
                "model": model,
                "start": start,
                "end": end,
                "publisher": publisher,
                "vector": vector_literal(query_vector),
                "query": query,
                "limit": limit,
                "max_distance": 1.0 - min_similarity,
            },
        )
        return [Hit(**row) for row in cur.fetchall()]


def stored_range(conn: Conn, model: str) -> tuple[int, date | None, date | None]:
    """(documents, first, last publication date) stored for this embedding model."""
    row = conn.execute(
        "SELECT count(*), min(published_on), max(published_on) FROM report_documents "
        "WHERE embedding_model = %s",
        (model,),
    ).fetchone()
    assert row is not None
    count, first, last = row
    assert isinstance(count, int)
    return (
        count,
        first if isinstance(first, date) else None,
        last if isinstance(last, date) else None,
    )
