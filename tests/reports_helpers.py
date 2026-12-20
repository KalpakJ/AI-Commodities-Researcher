"""Small report documents for tests: an HTML news page and a hand-built text PDF."""

from __future__ import annotations

PAGE_URL = "https://www.acer.test/news/2026/10/27/lng-imports-refill-storage/"
PDF_URL = "https://www.entsog.test/files/Winter%20Supply%20Outlook%202026_27.pdf"

NEWS_HTML = """<!doctype html>
<html><head>
<title>Site | ACER</title>
<meta property="og:title" content="EU will need higher LNG imports to refill gas storage">
<meta property="article:published_time" content="2026-10-27T09:30:00+01:00">
<script>var tracking = "12345";</script>
</head><body>
<header><nav><a href="/">Home</a> <a href="/news">News</a> Cookie settings 999</nav></header>
<main><article>
<h1>EU will need higher LNG imports to refill gas storage</h1>
<p>ACER expects the EU to need 15% more LNG imports next summer to reach the 90% storage target,
because storage ended the winter at 34% full, the lowest in four years.</p>
<p>The agency said a cold snap in January drew storage down faster than the five-year average,
and that Norwegian maintenance at Troll reduced pipeline supply by 1.2 TWh per day for a week.</p>
<p>Regulators warned that summer-winter spreads remain too narrow to reward injection, so
market participants have little incentive to refill storage early in the season.</p>
</article></main>
<footer>Copyright ACER 2026. Subscribe to our newsletter 777.</footer>
</body></html>
"""


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def make_pdf(pages: list[list[str]], title: str, created: str = "D:20261008090000Z") -> bytes:
    """A minimal PDF with one line of Helvetica text per string, one page per list."""
    objects: list[bytes] = []
    n_pages = len(pages)
    page_ids = [4 + 2 * i for i in range(n_pages)]
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{i} 0 R" for i in page_ids)
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>".encode())
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for i, lines in enumerate(pages):
        content_id = page_ids[i] + 1
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font "
            f"<< /F1 3 0 R >> >> /Contents {content_id} 0 R >>".encode()
        )
        ops = ["BT", "/F1 10 Tf", "14 TL", "50 750 Td"]
        for line in lines:
            ops.append(f"({_escape(line)}) Tj T*")
        ops.append("ET")
        stream = "\n".join(ops).encode("latin-1")
        objects.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    info_id = len(objects) + 1
    objects.append(f"<< /Title ({_escape(title)}) /CreationDate ({created}) >>".encode())

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R /Info {info_id} 0 R >>\n"
        f"startxref\n{xref}\n%%EOF\n"
    ).encode()
    return bytes(out)


OUTLOOK_PDF = make_pdf(
    [
        [
            "Winter Supply Outlook 2026/27",
            "Executive summary",
            "",
            "In a cold winter the EU could face a supply shortfall of up to 15% of demand",
            "unless LNG imports rise. Storage starts the winter at 83% full, below the",
            "five-year average of 91%.",
        ],
        [
            "LNG",
            "",
            "Regasification capacity of 6.5 TWh per day is enough to cover the shortfall if",
            "cargoes are available. Competition with Asia for LNG cargoes is the main risk.",
            "Demand reduction in industry and power would ease the balance in a cold spell.",
        ],
    ],
    title="ENTSOG Winter Supply Outlook 2026/27",
)
