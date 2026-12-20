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


def lng(first: str, last: str, send_out: list[float]) -> dict[str, object]:
    return {
        "data": [{"gas_day": f"day {i}", "send_out_twh": v} for i, v in enumerate(send_out)],
        "source": [
            {
                "dataset": "GIE ALSI",
                "first_date": first,
                "last_date": last,
                "url": f"https://alsi.gie.eu/api?country=EU&from={first}&to={last}",
            }
        ],
    }


@pytest.fixture
def two_winters() -> Registry:
    r = Registry()
    r.add_result(lng("2026-10-01", "2026-10-03", [4.0, 5.0, 6.0]))  # S1: total 15, mean 5
    r.add_result(lng("2025-10-01", "2025-10-03", [5.0, 5.5, 5.5]))  # S2: total 16, mean 5.33
    return r


def test_season_totals_averages_and_their_change_pass(two_winters: Registry) -> None:
    answer = (
        "Send-out so far this winter is 15.0 TWh against 16.0 TWh last winter, 6.3% lower "
        "and down 1 TWh [S1, S2]. The daily average is 5.0 TWh/d vs 5.33 TWh/d [S1, S2]."
    )
    assert citations.check(answer, two_winters) == []


def test_cross_season_change_needs_both_sources_cited(two_winters: Registry) -> None:
    issues = citations.check("Send-out is 6.3% below last winter [S1].", two_winters)
    assert len(issues) == 1
    assert "6.3 not found" in issues[0]


def test_cross_source_change_only_compares_like_with_like(two_winters: Registry) -> None:
    # 15 (S1 total) vs 5.33 (S2 mean) is +181%: not a comparison the check allows.
    issues = citations.check("Send-out is 181% above last winter [S1, S2].", two_winters)
    assert "181 not found" in issues[0]


TTF_WEEK = {
    "data": [
        {"date": "2026-12-11", "price_eur_per_mwh": 74.67},  # last Friday
        {"date": "2026-12-14", "price_eur_per_mwh": 70.10},
        {"date": "2026-12-15", "price_eur_per_mwh": 70.90},
        {"date": "2026-12-18", "price_eur_per_mwh": 71.69},
    ],
    "source": [
        {
            "dataset": "Yahoo Finance TTF=F",
            "first_date": "2026-12-08",
            "last_date": "2026-12-18",
            "url": "https://query1.finance.yahoo.com/v8/finance/chart/TTF=F",
        }
    ],
}


def test_week_on_week_move_from_any_close_to_the_latest_passes() -> None:
    r = Registry()
    r.add_result(TTF_WEEK)
    answer = (
        "TTF fell 4.0% on the week, from 74.67 EUR/MWh last Friday to 71.69 on 18 Dec [S1]. "
        "It rose 2.3% from Monday's 70.10, down 2.98 EUR/MWh on the week overall [S1]."
    )
    assert citations.check(answer, r) == []


def test_unsupported_percentage_is_still_caught() -> None:
    r = Registry()
    r.add_result(TTF_WEEK)
    issues = citations.check("TTF rallied 9% this week [S1].", r)
    assert "9 not found" in issues[0]


REPORTS = {
    "data": [
        {
            "publisher": "ACER",
            "title": "LNG imports",
            "published_on": "2026-10-27",
            "page": None,
            "text": "The EU will need 15% more LNG to reach the 90% target; storage ended at 34%.",
            "url": "https://acer.test/lng",
        },
        {
            "publisher": "ENTSOG",
            "title": "Winter Supply Outlook",
            "published_on": "2026-10-08",
            "page": 4,
            "text": "A cold winter could leave a shortfall of up to 1,234.5 GWh/d.",
            "url": "https://entsog.test/wso.pdf",
        },
    ],
    "source": [
        {
            "dataset": "ACER: LNG imports",
            "first_date": "2026-10-27",
            "last_date": "2026-10-27",
            "url": "https://acer.test/lng",
        },
        {
            "dataset": "ENTSOG: Winter Supply Outlook",
            "first_date": "2026-10-08",
            "last_date": "2026-10-08",
            "url": "https://entsog.test/wso.pdf",
        },
    ],
}


def test_figures_quoted_from_a_report_pass_with_its_source() -> None:
    r = Registry()
    r.add_result(REPORTS)
    answer = (
        "ACER said on 27 Oct 2026 that the EU needs 15% more LNG to reach 90% [S1]. "
        "ENTSOG warned of a shortfall of up to 1,234.5 GWh/d in a cold winter [S2]."
    )
    assert citations.check(answer, r) == []
    assert r.sources["S1"].label() == "ACER: LNG imports, 2026-10-27"


def test_a_report_figure_cited_to_another_report_fails() -> None:
    r = Registry()
    r.add_result(REPORTS)
    [issue] = citations.check("ENTSOG says storage ended the winter at 34% full [S2].", r)
    assert "34" in issue
    assert "S2" in issue


def test_a_figure_in_no_passage_fails() -> None:
    r = Registry()
    r.add_result(REPORTS)
    assert citations.check("ACER expects 20% more LNG imports [S1].", r)
