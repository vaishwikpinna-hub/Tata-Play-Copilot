"""ticket_extractor.py -- Part D, Task 3: Validated structured extraction with retry.

Uses Pydantic v2 (TicketRecord), LangChain ChatPromptTemplate with .partial(),
PydanticOutputParser, and llm_client.call_llm() against mock_llm.py across all
150 tickets in data/raw/tickets.csv (including unreadable '...' tickets).

Outputs:
- outputs/ticket_extractions.jsonl (150 lines)
- reports/ticket_extraction_report.txt
"""

import json
from pathlib import Path
from typing import Literal, Optional
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from pydantic import BaseModel, Field, ValidationError
import mock_llm
from llm_client import call_llm, get_last_metadata


TICKETS_CSV = Path("data") / "raw" / "tickets.csv"
OUTPUT_JSONL = Path("outputs") / "ticket_extractions.jsonl"
REPORT_PATH = Path("reports") / "ticket_extraction_report.txt"

MAX_RETRIES = 2  # initial attempt + up to 2 retries = 3 max attempts

_last_raw_model_text: str = ""


class TicketRecord(BaseModel):
    """Validated structured extraction schema for a customer support ticket."""

    subscriber_id: Optional[str]
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def run_pydantic_demonstrations() -> list[str]:
    """Run and return the three required hand-made Pydantic validation demonstrations."""
    demo_lines: list[str] = []

    # 1. String urgency="3" coerced to int 3
    valid_rec = TicketRecord(
        subscriber_id="TP00001",
        category="billing",
        urgency="3",
        wants_refund=True,
    )
    assert isinstance(valid_rec.urgency, int) and valid_rec.urgency == 3
    demo_lines.append(
        f"Demo 1 (urgency='3') -> VALID: {valid_rec.model_dump()} "
        f"(type(urgency)={type(valid_rec.urgency).__name__})"
    )

    # 2. urgency=9 -> ValidationError
    try:
        TicketRecord(
            subscriber_id="TP00001",
            category="billing",
            urgency=9,
            wants_refund=False,
        )
        raise AssertionError("Expected ValidationError for urgency=9")
    except ValidationError as exc:
        err = exc.errors()[0]
        demo_lines.append(
            f"Demo 2 (urgency=9) -> ValidationError: field={err['loc']}, "
            f"type={err['type']}, msg={err['msg']}"
        )

    # 3. category="refund" -> ValidationError
    try:
        TicketRecord(
            subscriber_id="TP00001",
            category="refund",
            urgency=2,
            wants_refund=True,
        )
        raise AssertionError("Expected ValidationError for category='refund'")
    except ValidationError as exc:
        err = exc.errors()[0]
        demo_lines.append(
            f"Demo 3 (category='refund') -> ValidationError: field={err['loc']}, "
            f"type={err['type']}, msg={err['msg']}"
        )

    return demo_lines


def invoke_chat_api(prompt_value) -> str:
    """Convert LangChain prompt messages to API format, call call_llm(), and capture raw text."""
    global _last_raw_model_text
    lc_messages = prompt_value.to_messages()
    api_messages: list[dict[str, str]] = []
    for msg in lc_messages:
        if isinstance(msg, SystemMessage):
            role = "system"
        elif isinstance(msg, HumanMessage):
            role = "user"
        elif isinstance(msg, AIMessage):
            role = "assistant"
        else:
            role = "user"
        api_messages.append({"role": role, "content": str(msg.content)})

    _last_raw_model_text = call_llm(api_messages, temperature=0.0, max_tokens=300)
    return _last_raw_model_text


def classify_failure_type(raw_text: str) -> str:
    """Categorize a first-attempt extraction failure for reporting."""
    stripped = raw_text.strip()
    if stripped.startswith("I am unable to extract"):
        return "invalid_json_unreadable"
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return "invalid_json_chatty_prose"

    if isinstance(parsed, dict):
        urg = parsed.get("urgency")
        cat = parsed.get("category")
        if isinstance(urg, int) and (urg < 1 or urg > 5):
            return "schema_invalid_urgency_out_of_range"
        if cat not in ("billing", "signal", "plan_change", "cancellation", "other"):
            return "schema_invalid_category"
    return "schema_other"


def main() -> None:
    """Run Pydantic demos, extract all 150 tickets with retry, validate, and save outputs."""
    if not TICKETS_CSV.exists():
        raise FileNotFoundError(f"Missing tickets file: {TICKETS_CSV}")

    demo_lines = run_pydantic_demonstrations()

    tickets_df = pd.read_csv(TICKETS_CSV)
    assert len(tickets_df) == 150, f"Expected 150 tickets, got {len(tickets_df)}"

    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "TICKET EXTRACTOR. Extract structured ticket fields from the customer support ticket.\n"
                "{format_instructions}",
            ),
            ("human", "{ticket_text}"),
            MessagesPlaceholder(variable_name="history", optional=True),
        ]
    ).partial(format_instructions=parser.get_format_instructions())

    chain = prompt | invoke_chat_api | parser

    mock_llm.reset()

    records_out: list[dict] = []
    failure_breakdown: dict[str, int] = {}
    recovered_429s = 0
    first_attempt_valid = 0
    retry_valid = 0
    manual_review_ids: list[str] = []

    for _, row in tickets_df.iterrows():
        ticket_id = str(row["ticket_id"])
        ticket_text = str(row["text"])
        history: list = []
        extracted: TicketRecord | None = None
        attempts_used = 0

        for attempt in range(1, MAX_RETRIES + 2):
            attempts_used = attempt
            try:
                extracted = chain.invoke({"ticket_text": ticket_text, "history": history})
                recovered_429s += int(get_last_metadata()["retries_429"])
                if attempt == 1:
                    first_attempt_valid += 1
                else:
                    retry_valid += 1
                break
            except OutputParserException as exc:
                recovered_429s += int(get_last_metadata()["retries_429"])
                if attempt == 1:
                    ftype = classify_failure_type(_last_raw_model_text)
                    failure_breakdown[ftype] = failure_breakdown.get(ftype, 0) + 1
                if attempt <= MAX_RETRIES:
                    history.append(AIMessage(content=_last_raw_model_text))
                    history.append(HumanMessage(content=f"VALIDATION ERROR: {exc}"))
                else:
                    extracted = None

        if extracted is not None:
            status = "valid"
            record_payload = json.loads(extracted.model_dump_json())
        else:
            status = "manual_review"
            record_payload = None
            manual_review_ids.append(ticket_id)

        records_out.append(
            {
                "ticket_id": ticket_id,
                "status": status,
                "attempts": attempts_used,
                "record": record_payload,
            }
        )

    total_mock_posts = int(mock_llm._state["calls"])
    first_attempt_failures = sum(failure_breakdown.values())
    valid_records = [r["record"] for r in records_out if r["status"] == "valid"]
    wants_refund_true = sum(1 for rec in valid_records if rec["wants_refund"] is True)
    subscriber_id_null = sum(1 for rec in valid_records if rec["subscriber_id"] is None)

    # Validate exact Task 3 reference figures
    assert len(records_out) == 150, f"Expected 150 records, got {len(records_out)}"
    assert first_attempt_valid == 118, f"Expected 118 first-attempt valid, got {first_attempt_valid}"
    assert retry_valid == 28, f"Expected 28 retry valid, got {retry_valid}"
    assert len(manual_review_ids) == 4, f"Expected 4 manual_review, got {len(manual_review_ids)}"
    assert first_attempt_failures == 32, f"Expected 32 first-attempt failures, got {first_attempt_failures}"
    assert failure_breakdown.get("invalid_json_chatty_prose", 0) == 12
    assert failure_breakdown.get("invalid_json_unreadable", 0) == 4
    assert failure_breakdown.get("schema_invalid_urgency_out_of_range", 0) == 6
    assert failure_breakdown.get("schema_invalid_category", 0) == 10
    assert recovered_429s == 23, f"Expected 23 recovered 429s, got {recovered_429s}"
    assert wants_refund_true == 31, f"Expected 31 wants_refund=true, got {wants_refund_true}"
    assert subscriber_id_null == 75, f"Expected 75 subscriber_id=null, got {subscriber_id_null}"

    # Write outputs/ticket_extractions.jsonl (150 lines)
    OUTPUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_JSONL.open("w", encoding="utf-8") as f:
        for obj in records_out:
            f.write(json.dumps(obj) + "\n")

    # Write reports/ticket_extraction_report.txt
    report_lines = [
        "=" * 78,
        "PART D — TASK 3: VALIDATED STRUCTURED EXTRACTION REPORT",
        "=" * 78,
        "1. PYDANTIC VALIDATION DEMONSTRATIONS",
        "-" * 78,
        *demo_lines,
        "",
        "2. EXTRACTION OUTCOME COUNTS (150 TICKETS)",
        "-" * 78,
        f"Total tickets processed    : {len(records_out)}",
        f"Valid on first attempt     : {first_attempt_valid}",
        f"Valid after one retry      : {retry_valid}",
        f"Manual review (exhausted)  : {len(manual_review_ids)}",
        f"First-attempt failures     : {first_attempt_failures}",
        f"Rate limits (429) recovered: {recovered_429s}",
        f"Total mock POST calls      : {total_mock_posts}",
        "",
        "3. FIRST-ATTEMPT FAILURE BREAKDOWN",
        "-" * 78,
        f"Invalid JSON total         : {failure_breakdown['invalid_json_chatty_prose'] + failure_breakdown['invalid_json_unreadable']}",
        f"  - Wrapped in chatty prose: {failure_breakdown['invalid_json_chatty_prose']}",
        f"  - Unreadable ('...')     : {failure_breakdown['invalid_json_unreadable']}",
        f"Schema validation failures : {failure_breakdown['schema_invalid_urgency_out_of_range'] + failure_breakdown['schema_invalid_category']}",
        f"  - urgency=7 (out of 1-5) : {failure_breakdown['schema_invalid_urgency_out_of_range']}",
        f"  - invalid category       : {failure_breakdown['schema_invalid_category']}",
        "",
        "4. VALID RECORD FIELD COUNTS (AMONG 146 VALID RECORDS)",
        "-" * 78,
        f"wants_refund = true        : {wants_refund_true}",
        f"subscriber_id = null       : {subscriber_id_null}",
        "",
        "5. MANUAL REVIEW TICKETS & PRODUCTION PROCEDURE",
        "-" * 78,
        f"Manual review ticket IDs   : {', '.join(manual_review_ids)}",
        "Production procedure       : Route 'manual_review' records to a human support",
        "  triage queue alongside the raw ticket text and validation failure log;",
        "  if the ticket is unreadable ('...' or empty), trigger an automated clarification",
        "  reply to the subscriber while preventing unvalidated data from entering billing",
        "  or CRM automation workflows.",
        "",
        "6. VALIDATION STATUS",
        "-" * 78,
        "All Task 3 assertions PASSED.",
        "=" * 78,
    ]
    report_text = "\n".join(report_lines) + "\n"
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report_text, encoding="utf-8")
    print(report_text)


if __name__ == "__main__":
    main()
