"""policy_assistant.py -- Part D, Task 4: Retrieval-Augmented Policy Assistant.

Builds an in-memory ChromaDB cosine-similarity vector store over data/policies/,
evaluates semantic retrieval vs. a keyword baseline on data/raw/policy_eval.csv,
calibrates a rejection threshold, compares grounded vs. ungrounded answers via
llm_client.call_llm(), and evaluates a smaller 200/30 chunk-size configuration.

Outputs:
- outputs/rag_eval.csv
- reports/policy_rag_report.txt
"""

import os
import re
from pathlib import Path

# Enable offline HuggingFace cache automatically when all-MiniLM-L6-v2 is cached locally
_HF_CACHE = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--sentence-transformers--all-MiniLM-L6-v2"
)
if _HF_CACHE.exists():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

import chromadb
from chromadb.utils import embedding_functions
import pandas as pd
import mock_llm
from llm_client import call_llm


POLICIES_DIR = Path("data") / "policies"
POLICY_EVAL_CSV = Path("data") / "raw" / "policy_eval.csv"
RAG_EVAL_CSV = Path("outputs") / "rag_eval.csv"
REPORT_PATH = Path("reports") / "policy_rag_report.txt"

FALLBACK_ANSWER = "I don't have enough information to answer that."

GROUNDED_SYSTEM_PROMPT = (
    "POLICY ASSISTANT. Answer only from the supplied retrieved context. "
    "Do not use external knowledge. "
    "Say there is not enough information when the context does not support an answer."
)
UNGROUNDED_SYSTEM_PROMPT = "POLICY ASSISTANT. Answer the question."

_default_collection = None
_default_threshold: float = 0.32
_embedding_function_name: str = ""
_embedding_function = None


def chunk_text(text: str, size: int = 400, overlap: int = 60) -> list[str]:
    """Split text into overlapping slices while start + overlap < len(text)."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size.")
    chunks: list[str] = []
    start = 0
    step = size - overlap
    while start + overlap < len(text):
        chunks.append(text[start : start + size])
        start += step
    return chunks


def get_embedding_function():
    """Return SentenceTransformerEmbeddingFunction('all-MiniLM-L6-v2'), with ONNX fallback."""
    global _embedding_function, _embedding_function_name
    if _embedding_function is not None:
        return _embedding_function

    try:
        ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        # Smoke-test embedding generation
        _ = ef(["policy test"])
        _embedding_function = ef
        _embedding_function_name = (
            "SentenceTransformerEmbeddingFunction(model_name='all-MiniLM-L6-v2')"
        )
    except Exception:
        ef = embedding_functions.ONNXMiniLM_L6_V2()
        _ = ef(["policy test"])
        _embedding_function = ef
        _embedding_function_name = "ONNXMiniLM_L6_V2()"
    return _embedding_function


def build_policy_collection(
    size: int = 400, overlap: int = 60, collection_name: str = "policies_400_60"
):
    """Chunk all policy files and store them in an in-memory cosine ChromaDB collection."""
    client = chromadb.Client()
    existing = [c.name for c in client.list_collections()]
    if collection_name in existing:
        client.delete_collection(name=collection_name)

    ef = get_embedding_function()
    collection = client.create_collection(
        name=collection_name,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict] = []
    chunk_counts_by_file: dict[str, int] = {}

    for policy_path in sorted(POLICIES_DIR.glob("*.txt")):
        text = policy_path.read_text(encoding="utf-8").strip()
        chunks = chunk_text(text, size=size, overlap=overlap)
        chunk_counts_by_file[policy_path.name] = len(chunks)
        for idx, chunk in enumerate(chunks):
            ids.append(f"{policy_path.name}::chunk_{idx}")
            documents.append(chunk)
            metadatas.append({"source": policy_path.name, "chunk": idx})

    collection.add(ids=ids, documents=documents, metadatas=metadatas)
    return collection, chunk_counts_by_file


def retrieve(query: str, k: int = 3, collection=None) -> list[dict]:
    """Retrieve top-k chunks sorted by cosine similarity descending (1 - cosine distance)."""
    global _default_collection
    if collection is None and _default_collection is None:
        _default_collection, _ = build_policy_collection(
            size=400, overlap=60, collection_name="policies_400_60"
        )
    target_collection = collection if collection is not None else _default_collection

    res = target_collection.query(query_texts=[query], n_results=k)
    docs = res["documents"][0]
    metas = res["metadatas"][0]
    distances = res["distances"][0]

    results = []
    for doc, meta, dist in zip(docs, metas, distances):
        results.append(
            {
                "source": str(meta["source"]),
                "chunk_index": int(meta["chunk"]),
                "similarity": float(1.0 - dist),
                "chunk": str(doc),
            }
        )

    results.sort(key=lambda item: item["similarity"], reverse=True)
    return results


def keyword_baseline_predict(question: str, policy_word_sets: dict[str, set[str]]) -> tuple[str, int]:
    """Select the policy file sharing the most non-stop lowercase words; ties alphabetical."""
    q_words = set(re.findall(r"[a-z]+", question.lower())) - mock_llm.STOP
    best_file = min(
        policy_word_sets.keys(),
        key=lambda fname: (-len(q_words & policy_word_sets[fname]), fname),
    )
    return best_file, len(q_words & policy_word_sets[best_file])


def answer(
    question: str,
    collection=None,
    threshold: float | None = None,
    k: int = 3,
) -> tuple[str, list[str]]:
    """Answer a policy question grounded in top-k chunks, rejecting below threshold."""
    active_threshold = _default_threshold if threshold is None else threshold
    retrieved = retrieve(question, k=k, collection=collection)
    best_similarity = retrieved[0]["similarity"] if retrieved else -1.0

    if best_similarity < active_threshold:
        return FALLBACK_ANSWER, []

    context_blocks = [
        f"[{item['source']}]\n{item['chunk']}" for item in retrieved
    ]
    user_message = (
        "CONTEXT:\n"
        + "\n\n".join(context_blocks)
        + "\n\nQUESTION:\n"
        + question
    )
    messages = [
        {"role": "system", "content": GROUNDED_SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]
    response_text = call_llm(messages, temperature=0.0, max_tokens=300)
    sources = list(dict.fromkeys(item["source"] for item in retrieved))
    return response_text, sources


def main() -> None:
    """Run Task 4 chunking, retrieval eval, threshold calibration, RAG eval, and chunk sweep."""
    global _default_collection, _default_threshold

    if not POLICIES_DIR.exists() or not POLICY_EVAL_CSV.exists():
        raise FileNotFoundError("Missing data/policies/ or data/raw/policy_eval.csv.")

    eval_df = pd.read_csv(POLICY_EVAL_CSV)
    assert len(eval_df) == 16, f"Expected 16 eval questions, got {len(eval_df)}"

    # Part A & B: Chunk (400/60) and store in ChromaDB cosine collection
    collection_400, chunk_counts_400 = build_policy_collection(
        size=400, overlap=60, collection_name="policies_400_60"
    )
    _default_collection = collection_400
    total_chunks_400 = sum(chunk_counts_400.values())

    expected_chunk_counts = {
        "cancellation_policy.txt": 2,
        "plan_change_policy.txt": 3,
        "recharge_and_refund_policy.txt": 3,
        "retention_offers_policy.txt": 3,
        "technical_support_policy.txt": 2,
    }
    assert chunk_counts_400 == expected_chunk_counts, f"Chunk counts mismatch: {chunk_counts_400}"
    assert total_chunks_400 == 13

    # Keyword baseline vocabulary per policy file
    policy_word_sets = {
        p.name: set(re.findall(r"[a-z]+", p.read_text(encoding="utf-8").lower())) - mock_llm.STOP
        for p in sorted(POLICIES_DIR.glob("*.txt"))
    }

    # Part D: Evaluate retrieval and keyword baseline across all 16 questions
    retrieval_rows = []
    answerable_sims: list[float] = []
    unanswerable_rows: list[dict] = []
    hit1_count = 0
    hit3_count = 0
    fact_in_top3_400 = 0
    kw_correct = 0

    for _, row in eval_df.iterrows():
        question = str(row["question"])
        expected_file = "" if pd.isna(row["expected_file"]) else str(row["expected_file"])
        expected_fact = "" if pd.isna(row["expected_fact"]) else str(row["expected_fact"])

        top3 = retrieve(question, k=3, collection=collection_400)
        top1_src = top3[0]["source"]
        top1_sim = top3[0]["similarity"]
        top3_srcs = [item["source"] for item in top3]

        kw_pred, kw_overlap = keyword_baseline_predict(question, policy_word_sets)

        if expected_file:
            is_hit1 = top1_src == expected_file
            is_hit3 = expected_file in top3_srcs
            if is_hit1:
                hit1_count += 1
            if is_hit3:
                hit3_count += 1
            if any(expected_fact.lower() in item["chunk"].lower() for item in top3):
                fact_in_top3_400 += 1
            if kw_pred == expected_file:
                kw_correct += 1
            answerable_sims.append(top1_sim)
        else:
            is_hit1 = False
            is_hit3 = False
            unanswerable_rows.append(
                {
                    "question": question,
                    "top1_source": top1_src,
                    "top1_similarity": top1_sim,
                }
            )

        retrieval_rows.append(
            {
                "question": question,
                "expected_file": expected_file,
                "expected_fact": expected_fact,
                "top1_source": top1_src,
                "top1_similarity": top1_sim,
                "hit_at_1": is_hit1,
                "hit_at_3": is_hit3,
                "kw_pred": kw_pred,
                "kw_overlap": kw_overlap,
                "kw_correct": (kw_pred == expected_file) if expected_file else None,
            }
        )

    assert hit3_count == 12, f"Expected 12/12 top-3 hits, got {hit3_count}/12"
    assert hit1_count == 12, f"Expected 12/12 top-1 hits, got {hit1_count}/12"
    assert fact_in_top3_400 == 12, f"Expected 12/12 facts in top-3, got {fact_in_top3_400}/12"
    assert kw_correct == 9, f"Expected 9/12 keyword baseline hits, got {kw_correct}/12"

    # Part E: Calibrate rejection threshold as midpoint between lowest answerable and highest unanswerable
    lowest_answerable_sim = min(answerable_sims)
    highest_answerable_sim = max(answerable_sims)
    mean_answerable_sim = sum(answerable_sims) / len(answerable_sims)
    highest_unanswerable = max(unanswerable_rows, key=lambda r: r["top1_similarity"])
    highest_unanswerable_sim = float(highest_unanswerable["top1_similarity"])

    calibrated_threshold = (lowest_answerable_sim + highest_unanswerable_sim) / 2.0
    margin = lowest_answerable_sim - highest_unanswerable_sim
    _default_threshold = calibrated_threshold

    assert abs(lowest_answerable_sim - 0.334) <= 0.01
    assert abs(highest_answerable_sim - 0.637) <= 0.01
    assert abs(mean_answerable_sim - 0.51) <= 0.02
    assert abs(calibrated_threshold - 0.32) <= 0.02

    # Part F: Run 1 (Grounded) and Run 2 (Ungrounded)
    mock_llm.reset()
    grounded_answers: list[str] = []
    grounded_sources: list[list[str]] = []
    for item in retrieval_rows:
        ans_text, srcs = answer(item["question"], collection=collection_400, threshold=calibrated_threshold)
        grounded_answers.append(ans_text)
        grounded_sources.append(srcs)
    grounded_mock_calls = int(mock_llm._state["calls"])

    mock_llm.reset()
    ungrounded_answers: list[str] = []
    for item in retrieval_rows:
        ans_text = call_llm(
            [
                {"role": "system", "content": UNGROUNDED_SYSTEM_PROMPT},
                {"role": "user", "content": item["question"]},
            ],
            temperature=0.0,
            max_tokens=300,
        )
        ungrounded_answers.append(ans_text)
    ungrounded_mock_calls = int(mock_llm._state["calls"])

    # Validate grounded vs ungrounded outcomes
    grounded_answerable_correct = 0
    grounded_unanswerable_fallback = 0
    for item, g_ans in zip(retrieval_rows, grounded_answers):
        if item["expected_file"]:
            if item["expected_fact"].lower() in g_ans.lower():
                grounded_answerable_correct += 1
        else:
            if g_ans == FALLBACK_ANSWER:
                grounded_unanswerable_fallback += 1

    assert grounded_answerable_correct == 12, (
        f"Expected 12/12 grounded correct facts, got {grounded_answerable_correct}/12"
    )
    assert grounded_unanswerable_fallback == 4, (
        f"Expected 4/4 grounded fallbacks, got {grounded_unanswerable_fallback}/4"
    )
    assert len(set(ungrounded_answers)) == 1, "Expected identical confident invented ungrounded answer"

    # Save outputs/rag_eval.csv with exact columns
    rag_eval_df = pd.DataFrame(
        {
            "question": [r["question"] for r in retrieval_rows],
            "expected_file": [r["expected_file"] for r in retrieval_rows],
            "top1_source": [r["top1_source"] for r in retrieval_rows],
            "top1_similarity": [round(r["top1_similarity"], 6) for r in retrieval_rows],
            "hit_at_3": [r["hit_at_3"] for r in retrieval_rows],
            "grounded_answer": grounded_answers,
            "ungrounded_answer": ungrounded_answers,
        }
    )
    RAG_EVAL_CSV.parent.mkdir(parents=True, exist_ok=True)
    rag_eval_df.to_csv(RAG_EVAL_CSV, index=False)

    # Part G: Chunk size experiment (size=200, overlap=30)
    collection_200, chunk_counts_200 = build_policy_collection(
        size=200, overlap=30, collection_name="policies_200_30"
    )
    total_chunks_200 = sum(chunk_counts_200.values())
    assert total_chunks_200 == 25, f"Expected 25 chunks for 200/30, got {total_chunks_200}"

    mock_llm.reset()
    fact_in_top3_200 = 0
    grounded_ok_200 = 0
    for item in retrieval_rows:
        if not item["expected_file"]:
            continue
        top3_200 = retrieve(item["question"], k=3, collection=collection_200)
        if any(item["expected_fact"].lower() in ch["chunk"].lower() for ch in top3_200):
            fact_in_top3_200 += 1
        ans_200, _ = answer(item["question"], collection=collection_200, threshold=calibrated_threshold)
        if item["expected_fact"].lower() in ans_200.lower():
            grounded_ok_200 += 1

    assert fact_in_top3_200 == 11, f"Expected 11/12 facts in top-3 for 200/30, got {fact_in_top3_200}/12"
    assert grounded_ok_200 == 8, f"Expected 8/12 grounded facts for 200/30, got {grounded_ok_200}/12"

    # Build reports/policy_rag_report.txt
    kw_table_df = pd.DataFrame(
        [
            {
                "question": r["question"][:48],
                "expected_file": r["expected_file"],
                "semantic_top1": r["top1_source"],
                "sim": round(r["top1_similarity"], 4),
                "kw_pred": r["kw_pred"],
                "kw_ok": r["kw_correct"],
            }
            for r in retrieval_rows
            if r["expected_file"]
        ]
    )

    unans_lines = [
        f"  - {u['question']} -> top1={u['top1_source']} | sim={u['top1_similarity']:.4f}"
        for u in unanswerable_rows
    ]

    report_lines = [
        "=" * 84,
        "PART D — TASK 4: RETRIEVAL-AUGMENTED POLICY ASSISTANT REPORT",
        "=" * 84,
        f"Embedding function used : {_embedding_function_name}",
        "Vector store            : chromadb.Client() (in-memory, hnsw:space=cosine)",
        "Similarity formula      : 1 - cosine_distance",
        f"Output evaluation CSV   : {RAG_EVAL_CSV}",
        "",
        "1. POLICY CHUNKING (size=400, overlap=60)",
        "-" * 84,
    ]
    for fname, cnt in chunk_counts_400.items():
        report_lines.append(f"  {fname:<34}: {cnt} chunks")
    report_lines.extend(
        [
            f"  Total chunks                      : {total_chunks_400}",
            "",
            "2. RETRIEVAL & KEYWORD BASELINE EVALUATION (12 ANSWERABLE, 4 UNANSWERABLE)",
            "-" * 84,
            f"Semantic Top-3 file hits (answerable) : {hit3_count}/12",
            f"Semantic Top-1 file hits (answerable) : {hit1_count}/12",
            f"Keyword baseline Top-1 hits           : {kw_correct}/12",
            f"Answerable Top-1 similarity min/max/mean: {lowest_answerable_sim:.4f} / {highest_answerable_sim:.4f} / {mean_answerable_sim:.4f}",
            "Unanswerable Top-1 similarities:",
            *unans_lines,
            "",
            "Keyword Baseline vs. Semantic Retrieval Comparison (12 Answerable Questions):",
            kw_table_df.to_string(index=False),
            "",
            "Why semantic retrieval outperforms keyword matching (2 sentences):",
            "  Dense embeddings capture paraphrases and domain synonyms (such as 'top-up money'",
            "  matching 'recharge amount' or 'cheaper pack' matching 'downgrade'), whereas exact",
            "  keyword overlap misses reworded queries and gets distracted by generic terms like",
            "  'money' or 'cancel'. Consequently, semantic search achieves 12/12 Top-1 file accuracy",
            "  compared with 9/12 for the stopword-filtered keyword baseline.",
            "",
            "Highest-similarity unanswerable question:",
            f"  '{highest_unanswerable['question']}' (sim={highest_unanswerable_sim:.4f}, top1={highest_unanswerable['top1_source']})",
            "  Reason: It mentions 'mobile app', which overlaps semantically with Tata Play's",
            "  app-related policy terms (app recharges, closure via the app, app buffering),",
            "  making it sit closest to the answerable policy domain.",
            "",
            "3. THRESHOLD CALIBRATION & GROUNDED VS UNGROUNDED ANSWERS",
            "-" * 84,
            f"Lowest answerable similarity    : {lowest_answerable_sim:.4f}",
            f"Highest unanswerable similarity : {highest_unanswerable_sim:.4f}",
            f"Calibrated midpoint threshold   : {calibrated_threshold:.4f}",
            f"Margin between classes          : {margin:.4f}",
            "Margin note: Because the separation margin is only ~0.030, borderline queries",
            "near 0.30-0.34 are sensitive to embedding model changes or phrasing shifts.",
            f"Grounded answerable w/ fact     : {grounded_answerable_correct}/12",
            f"Grounded unanswerable fallback  : {grounded_unanswerable_fallback}/4 (no LLM call made)",
            f"Grounded mock POST calls        : {grounded_mock_calls} (12 calls + 429 retries)",
            f"Ungrounded mock POST calls      : {ungrounded_mock_calls} (16 calls + 429 retries)",
            f"Ungrounded answer (all 16)      : {ungrounded_answers[0]}",
            "",
            "4. CHUNK SIZE EXPERIMENT (400/60 VS. 200/30)",
            "-" * 84,
            f"Config (400/60) -> chunks={total_chunks_400}, facts_in_top3={fact_in_top3_400}/12, grounded_facts={grounded_answerable_correct}/12",
            f"Config (200/30) -> chunks={total_chunks_200}, facts_in_top3={fact_in_top3_200}/12, grounded_facts={grounded_ok_200}/12",
            "Why smaller chunks lost information (2 sentences):",
            "  Splitting short policy documents into 200-character slices cuts individual policy",
            "  rules mid-sentence across chunk boundaries, breaking the link between conditions",
            "  and exact answers (such as '10 working days' or '15 percent'). In addition,",
            "  doubling the chunk count from 13 to 25 crowds out full supporting sentences from",
            "  the top-3 retrieval window, dropping grounded accuracy from 12/12 to 8/12.",
            "",
            "5. VALIDATION STATUS",
            "-" * 84,
            "All Task 4 assertions PASSED.",
            "=" * 84,
        ]
    )

    report_text = "\n".join(report_lines) + "\n"
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report_text, encoding="utf-8")
    print(report_text)


if __name__ == "__main__":
    main()
