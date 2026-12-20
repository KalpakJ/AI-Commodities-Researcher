"""Readable Gemini API errors (no network: the messages are built from the error fields)."""

from gasdesk.agent.gemini import describe_api_error, first_line

# Shaped like Google's real 429 text: several sentences over several lines.
QUOTA_MESSAGE = (
    "You exceeded your current quota, please check your plan and billing details.\n"
    "* Quota exceeded for metric: generativelanguage.googleapis.com/"
    "generate_content_free_tier_requests, limit: 20, model: gemini-3.8-flash\n"
    "Please retry in 41.2s."
)
DAILY_DETAILS = {"error": {"details": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel"}]}}


def test_daily_quota_explains_the_free_tier_limit() -> None:
    text = describe_api_error(429, QUOTA_MESSAGE, DAILY_DETAILS)
    assert "\n" not in text
    assert "daily quota" in text
    assert "midnight Pacific" in text
    assert "GASDESK_GEMINI_MODEL" in text
    assert text.endswith("please check your plan and billing details.")


def test_other_429_mentions_both_limits() -> None:
    text = describe_api_error(429, QUOTA_MESSAGE, {"quotaId": "PerMinute"})
    assert "rate limit" in text
    assert "per minute and per day" in text
    assert "\n" not in text


def test_other_errors_keep_the_code_and_first_sentence() -> None:
    assert (
        describe_api_error(400, "API key not valid. Please pass a valid API key.")
        == "Gemini API error 400: API key not valid."
    )
    assert describe_api_error(500, None) == "Gemini API error 500: "


def test_first_line_is_short() -> None:
    assert first_line("a  b\n c") == "a b c"
    assert len(first_line("x" * 500)) == 200
