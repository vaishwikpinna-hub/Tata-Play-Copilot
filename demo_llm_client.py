"""demo_llm_client.py -- Part D, Task 1 demonstrations for llm_client.py.

Runs five required demonstrations offline against mock_llm.py:
A. Missing Authorization header -> HTTP 401
B. Incorrect URL -> HTTP 404
C. max_tokens=3 -> finish_reason="length"
D. Conversation memory (isolated vs multi-turn)
E. Rate-limit recovery (30 requests, 3 recovered 429s, 33 total mock POST calls)

Saves the verification report to reports/llm_client_report.txt.
"""

from pathlib import Path
import warnings
import mock_llm
from llm_client import LLMAPIError, call_llm, get_last_metadata


REPORT_PATH = Path("reports") / "llm_client_report.txt"


def run_demo_a_missing_auth() -> str:
    """Demo A: Verify missing Authorization header raises HTTP 401."""
    mock_llm.reset()
    try:
        call_llm(
            messages=[{"role": "user", "content": "Hello"}],
            headers={"Content-Type": "application/json"},
        )
    except LLMAPIError as exc:
        assert exc.status_code == 401, f"Expected 401, got {exc.status_code}"
        return f"PASS -> Raised LLMAPIError with HTTP {exc.status_code}: {exc.message}"
    raise AssertionError("Expected HTTP 401 error when Authorization header is missing.")


def run_demo_b_bad_url() -> str:
    """Demo B: Verify incorrect URL raises HTTP 404."""
    mock_llm.reset()
    bad_url = "https://openrouter.ai/api/v1/invalid-endpoint"
    try:
        call_llm(
            messages=[{"role": "user", "content": "Hello"}],
            url=bad_url,
        )
    except LLMAPIError as exc:
        assert exc.status_code == 404, f"Expected 404, got {exc.status_code}"
        return f"PASS -> Raised LLMAPIError with HTTP {exc.status_code} for '{bad_url}': {exc.message}"
    raise AssertionError("Expected HTTP 404 error for incorrect URL.")


def run_demo_c_truncation() -> str:
    """Demo C: Verify max_tokens=3 triggers finish_reason='length' while returning text."""
    mock_llm.reset()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        reply = call_llm(
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Tell me what you can do."},
            ],
            max_tokens=3,
        )
    meta = get_last_metadata()
    assert meta["finish_reason"] == "length", f"Expected finish_reason='length', got {meta['finish_reason']}"
    assert meta["truncated"] is True
    assert len(caught) >= 1, "Expected RuntimeWarning when finish_reason == 'length'"
    return (
        f"PASS -> reply='{reply}' | finish_reason='{meta['finish_reason']}' | "
        f"truncated={meta['truncated']} | warning_issued=True"
    )


def run_demo_d_memory() -> str:
    """Demo D: Verify isolated prompt vs multi-turn conversation memory."""
    mock_llm.reset()
    isolated_reply = call_llm(
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is my name?"},
        ]
    )
    assert isolated_reply == "I do not know your name.", f"Unexpected isolated reply: {isolated_reply}"

    multi_turn_reply = call_llm(
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "My name is Asha."},
            {"role": "assistant", "content": "Nice to meet you, Asha."},
            {"role": "user", "content": "What is my name?"},
        ]
    )
    assert multi_turn_reply == "Your name is Asha.", f"Unexpected multi-turn reply: {multi_turn_reply}"
    return (
        f"PASS -> Isolated: '{isolated_reply}' | Multi-turn: '{multi_turn_reply}'"
    )


def run_demo_e_rate_limit_recovery() -> str:
    """Demo E: Make 30 requests after reset; confirm 3 recovered 429s and 33 total POSTs."""
    mock_llm.reset()
    total_retries = 0
    responses = []
    for i in range(1, 31):
        reply = call_llm(
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": f"Simple request #{i}"},
            ]
        )
        meta = get_last_metadata()
        total_retries += int(meta["retries_429"])
        responses.append(reply)

    actual_post_calls = int(mock_llm._state["calls"])
    assert len(responses) == 30, f"Expected 30 successful responses, got {len(responses)}"
    assert total_retries == 3, f"Expected 3 recovered rate-limited responses, got {total_retries}"
    assert actual_post_calls == 33, f"Expected 33 total mock POST calls, got {actual_post_calls}"
    return (
        f"PASS -> Completed requests={len(responses)} | Recovered 429s={total_retries} | "
        f"Actual mock POST calls={actual_post_calls}"
    )


def main() -> None:
    """Execute all Task 1 client demonstrations and write reports/llm_client_report.txt."""
    results = [
        ("A. Missing Authorization Header (HTTP 401)", run_demo_a_missing_auth()),
        ("B. Incorrect URL (HTTP 404)", run_demo_b_bad_url()),
        ("C. Token Truncation (max_tokens=3, finish_reason='length')", run_demo_c_truncation()),
        ("D. Conversation Memory (Isolated vs Multi-Turn)", run_demo_d_memory()),
        ("E. Rate-Limit Recovery (30 Requests -> 3 Retries -> 33 POSTs)", run_demo_e_rate_limit_recovery()),
    ]

    lines = [
        "=" * 78,
        "PART D — TASK 1: LLM CLIENT VERIFICATION REPORT",
        "=" * 78,
        f"Endpoint (mock default) : {mock_llm.URL}",
        "Model                   : openai/gpt-4o-mini",
        "Retry policy            : HTTP 429 only, max 3 retries, delays = (0.05s, 0.10s, 0.20s)",
        "Fail-fast errors        : HTTP 400, 401, 404",
        "",
        "DEMONSTRATION RESULTS:",
        "-" * 78,
    ]
    for title, outcome in results:
        lines.append(f"{title}")
        lines.append(f"  {outcome}")
    lines.extend([
        "",
        "VALIDATION STATUS:",
        "-" * 78,
        "All 5 LLM client demonstrations PASSED.",
        "=" * 78,
    ])

    report_text = "\n".join(lines) + "\n"
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report_text, encoding="utf-8")
    print(report_text)


if __name__ == "__main__":
    main()
