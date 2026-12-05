"""ticket_classifier.py -- Part D, Task 2: Prompt design and few-shot ticket classification.

Uses LangChain ChatPromptTemplate.from_messages(), a plain Python bridge function
invoking call_llm(), and StrOutputParser() via the pipe operator:
    prompt | invoke_chat_api | StrOutputParser()

Compares three independent prompt strategies on the 146 readable tickets in
data/raw/tickets.csv (dropping only the 4 unreadable '...' rows):
- Prompt A: Weak
- Prompt B: Strong Zero-Shot
- Prompt C: Few-Shot (using all 13 examples from data/raw/few_shot_examples.csv)

Outputs:
- outputs/ticket_classification.csv (146 rows: ticket_id, true_category, zero_shot, few_shot)
- reports/ticket_classification_report.txt
"""

from pathlib import Path
import pandas as pd
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
import mock_llm
from llm_client import call_llm, get_last_metadata


TICKETS_CSV = Path("data") / "raw" / "tickets.csv"
FEW_SHOT_CSV = Path("data") / "raw" / "few_shot_examples.csv"
OUTPUT_CSV = Path("outputs") / "ticket_classification.csv"
REPORT_PATH = Path("reports") / "ticket_classification_report.txt"

ALLOWED_LABELS = ("billing", "signal", "plan_change", "cancellation")

WEAK_SYSTEM_PROMPT = "TICKET CLASSIFIER. Classify the ticket."

STRONG_ZERO_SHOT_SYSTEM_PROMPT = (
    "TICKET CLASSIFIER. You are a customer support ticket triage specialist for Tata Play DTH.\n"
    "Classify each customer support ticket into exactly one of these four allowed categories:\n"
    "- billing\n"
    "- signal\n"
    "- plan_change\n"
    "- cancellation\n\n"
    "Rules:\n"
    "- Return only the label, with no explanation, quotes, or extra punctuation.\n"
    "- Never invent new labels outside the four allowed labels above."
)


def invoke_chat_api(prompt_value) -> str:
    """Bridge a LangChain ChatPromptValue to call_llm() using mock API message format."""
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

    return call_llm(api_messages, temperature=0.0, max_tokens=300)


def build_few_shot_system_prompt(examples_df: pd.DataFrame) -> str:
    """Append all 13 provided few-shot examples to the strong zero-shot system prompt."""
    example_blocks = []
    for _, row in examples_df.iterrows():
        text = str(row["text"]).replace("{", "{{").replace("}", "}}")
        label = str(row["label"]).strip()
        example_blocks.append(f"Ticket: {text}\nLabel: {label}")

    return (
        STRONG_ZERO_SHOT_SYSTEM_PROMPT
        + "\n\nExamples:\n"
        + "\n\n".join(example_blocks)
    )


def run_prompt_strategy(
    tickets_df: pd.DataFrame, system_prompt: str, strategy_name: str
) -> tuple[list[str], dict]:
    """Reset mock_llm, run LangChain pipe chain across all 146 tickets, and collect metrics."""
    mock_llm.reset()

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{ticket_text}"),
        ]
    )
    chain = prompt | invoke_chat_api | StrOutputParser()

    predictions: list[str] = []
    recovered_429s = 0

    for text in tickets_df["text"]:
        raw_out = chain.invoke({"ticket_text": str(text)})
        pred = raw_out.strip()
        predictions.append(pred)
        recovered_429s += int(get_last_metadata()["retries_429"])

    actual_post_calls = int(mock_llm._state["calls"])
    valid_count = sum(1 for p in predictions if p in ALLOWED_LABELS)
    correct_count = sum(
        1 for pred, truth in zip(predictions, tickets_df["true_category"]) if pred == truth
    )
    total = len(tickets_df)
    accuracy_pct = round((correct_count / total) * 100, 2)

    stats = {
        "strategy": strategy_name,
        "total_tickets": total,
        "valid_labels": valid_count,
        "correct_predictions": correct_count,
        "accuracy_pct": accuracy_pct,
        "recovered_429s": recovered_429s,
        "actual_mock_post_calls": actual_post_calls,
    }
    return predictions, stats


def main() -> None:
    """Run all three prompt strategies, validate counts/metrics, and save CSV & report."""
    for path in (TICKETS_CSV, FEW_SHOT_CSV):
        if not path.exists():
            raise FileNotFoundError(f"Required input file not found: {path}")

    raw_tickets = pd.read_csv(TICKETS_CSV)
    few_shot_df = pd.read_csv(FEW_SHOT_CSV)

    assert len(raw_tickets) == 150, f"Expected 150 raw tickets, got {len(raw_tickets)}"
    assert len(few_shot_df) == 13, f"Expected 13 few-shot examples, got {len(few_shot_df)}"

    # Drop ONLY the four unreadable ellipsis ('...') entries
    ellipsis_mask = raw_tickets["text"].astype("string").str.strip() == "..."
    dropped_count = int(ellipsis_mask.sum())
    assert dropped_count == 4, f"Expected 4 ellipsis tickets, found {dropped_count}"

    tickets_df = raw_tickets.loc[~ellipsis_mask].copy().reset_index(drop=True)
    assert len(tickets_df) == 146, f"Expected 146 readable tickets, got {len(tickets_df)}"

    # Run Prompt A (Weak), Prompt B (Strong Zero-Shot), and Prompt C (Few-Shot)
    weak_preds, weak_stats = run_prompt_strategy(
        tickets_df, WEAK_SYSTEM_PROMPT, "Prompt A — Weak"
    )
    zero_preds, zero_stats = run_prompt_strategy(
        tickets_df, STRONG_ZERO_SHOT_SYSTEM_PROMPT, "Prompt B — Strong Zero-Shot"
    )
    few_shot_system = build_few_shot_system_prompt(few_shot_df)
    few_preds, few_stats = run_prompt_strategy(
        tickets_df, few_shot_system, "Prompt C — Few-Shot (13 examples)"
    )

    # Validate exact reference expectations
    assert weak_stats["valid_labels"] == 0, f"Weak valid labels: {weak_stats['valid_labels']}"
    assert weak_stats["recovered_429s"] == 18 and weak_stats["actual_mock_post_calls"] == 164

    assert zero_stats["valid_labels"] == 146, f"Zero-shot valid labels: {zero_stats['valid_labels']}"
    assert zero_stats["correct_predictions"] == 123, (
        f"Zero-shot correct: {zero_stats['correct_predictions']}"
    )
    assert zero_stats["accuracy_pct"] == 84.25, f"Zero-shot accuracy: {zero_stats['accuracy_pct']}"
    assert zero_stats["recovered_429s"] == 18 and zero_stats["actual_mock_post_calls"] == 164

    assert few_stats["valid_labels"] == 146, f"Few-shot valid labels: {few_stats['valid_labels']}"
    assert few_stats["correct_predictions"] == 142, (
        f"Few-shot correct: {few_stats['correct_predictions']}"
    )
    assert few_stats["accuracy_pct"] == 97.26, f"Few-shot accuracy: {few_stats['accuracy_pct']}"
    assert few_stats["recovered_429s"] == 18 and few_stats["actual_mock_post_calls"] == 164

    # Save outputs/ticket_classification.csv with exact columns and 146 rows
    out_df = pd.DataFrame(
        {
            "ticket_id": tickets_df["ticket_id"],
            "true_category": tickets_df["true_category"],
            "zero_shot": zero_preds,
            "few_shot": few_preds,
        }
    )
    assert len(out_df) == 146
    assert list(out_df.columns) == ["ticket_id", "true_category", "zero_shot", "few_shot"]
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUTPUT_CSV, index=False)

    # Identify the 4 few-shot misclassified tickets
    misclassified = tickets_df.loc[out_df["true_category"] != out_df["few_shot"]].copy()
    misclassified["zero_shot_pred"] = [zero_preds[i] for i in misclassified.index]
    misclassified["few_shot_pred"] = [few_preds[i] for i in misclassified.index]
    assert len(misclassified) == 4, f"Expected 4 few-shot errors, got {len(misclassified)}"

    # Build detailed report
    lines = [
        "=" * 80,
        "PART D — TASK 2: PROMPT DESIGN & FEW-SHOT TICKET CLASSIFICATION REPORT",
        "=" * 80,
        f"Raw tickets        : {len(raw_tickets)}",
        f"Dropped ('...')    : {dropped_count}",
        f"Classified tickets : {len(tickets_df)}",
        f"Few-shot examples  : {len(few_shot_df)} (from {FEW_SHOT_CSV})",
        f"Output CSV         : {OUTPUT_CSV}",
        "",
        "1. PROMPT STRATEGY COMPARISON",
        "-" * 80,
    ]
    for st in (weak_stats, zero_stats, few_stats):
        lines.append(
            f"{st['strategy']:<34} | Valid: {st['valid_labels']:>3}/146 | "
            f"Correct: {st['correct_predictions']:>3}/146 | Accuracy: {st['accuracy_pct']:>6.2f}% | "
            f"429s recovered: {st['recovered_429s']} | Mock POST calls: {st['actual_mock_post_calls']}"
        )

    lines.extend([
        "",
        "2. SAMPLE WEAK PROMPT OUTPUT (first 3 tickets)",
        "-" * 80,
    ])
    for tid, pred in zip(tickets_df["ticket_id"].head(3), weak_preds[:3]):
        lines.append(f"  {tid}: {pred}")

    lines.extend([
        "",
        "3. ALL FOUR FEW-SHOT MISCLASSIFIED TICKETS",
        "-" * 80,
    ])
    for _, row in misclassified.iterrows():
        lines.append(
            f"  {row['ticket_id']} | True: {row['true_category']} | "
            f"Few-Shot Pred: {row['few_shot_pred']} | Zero-Shot Pred: {row['zero_shot_pred']}"
        )
        lines.append(f"    Text: {row['text']}")

    lines.extend([
        "",
        "Common Intent Explanation:",
        "  All four misclassified tickets (T0041, T0094, T0110, T0136) are mixed-intent",
        "  messages that mention a secondary or negated topic alongside the customer's",
        "  primary request (e.g., mentioning a successful recharge before a plan change,",
        "  citing picture freezing as the reason for cancellation, or stating 'I do not",
        "  want to cancel' before reporting a signal outage). Because the classifier scores",
        "  individual keywords and few-shot token overlaps without parsing clause priority",
        "  or negation, the secondary/negated keywords outweigh the true primary intent.",
        "",
        "4. VALIDATION STATUS",
        "-" * 80,
        "All Task 2 reference metrics, POST call counts, and CSV checks PASSED.",
        "=" * 80,
    ])

    report_text = "\n".join(lines) + "\n"
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report_text, encoding="utf-8")
    print(report_text)


if __name__ == "__main__":
    main()
