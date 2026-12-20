import pytest

from gasdesk.agent import citations
from gasdesk.agent.citations import Registry

STORAGE = {
    "data": [
        {"gas_day": "2026-12-17", "full_pct": 72.43, "gas_in_storage_twh": 801.2, "status": "C"},
        {"gas_day": "2026-12-18", "full_pct": 71.18, "gas_in_storage_twh": 787.4, "status": "C"},
    ],
    "source": [
        {
            "dataset": "GIE AGSI+",
            "first_date": "2026-12-17",
            "last_date": "2026-12-18",
            "url": "https://agsi.gie.eu/api?country=EU",
        }
    ],
}


@pytest.fixture
def registry() -> Registry:
    r = Registry()
    r.add_result(STORAGE)
    return r


@pytest.mark.parametrize(
    ("sentence", "expected"),
    [
        ("Storage was 71.2% full on 18 Dec 2026 [S1].", ["71.2"]),
        ("On 2026-12-18 it held 787 TWh, against the 5-year mean.", ["787"]),
        ("In December 18, 2026 and over 30 days nothing changed in Q1.", []),
        ("Prices rose to 1,234.5 EUR/MWh in 2025.", ["1,234.5"]),
        ("Down -3.1 TWh [S2].", ["-3.1"]),
    ],
)
def test_figures_skip_dates_years_spans_and_ids(sentence: str, expected: list[str]) -> None:
    assert citations.figures(sentence) == expected


def test_add_result_labels_sources_and_reuses_ids(registry: Registry) -> None:
    again = registry.add_result(STORAGE)
    assert again["source"][0]["id"] == "S1"
    assert list(registry.sources) == ["S1"]
    assert registry.sources["S1"].label() == "GIE AGSI+, 2026-12-17 to 2026-12-18"


def test_cited_and_grounded_answer_passes(registry: Registry) -> None:
    answer = (
        "EU storage was 71.2% full on 18 Dec 2026 [S1]. It held 787.4 TWh, down 13.8 TWh on "
        "the day [S1].\nThat is well within the 5-year range."
    )
    assert citations.check(answer, registry) == []
    assert citations.cited_ids(answer) == ["S1"]


@pytest.mark.parametrize(
    ("answer", "problem"),
    [
        ("EU storage was 71.2% full.", "without a source"),
        ("EU storage was 71.2% full [S7].", "unknown source S7"),
        ("EU storage was 75% full [S1].", "75 not found"),
        ("EU storage was 71.25% full [S1].", "71.25 not found"),  # more precise than the data
    ],
)
def test_bad_citations_are_reported(registry: Registry, answer: str, problem: str) -> None:
    issues = citations.check(answer, registry)
    assert len(issues) == 1
    assert problem in issues[0]


def test_answer_without_numbers_needs_no_source() -> None:
    assert citations.check("EU storage data is not available.", Registry()) == []
