"""Generate grounded answers from retrieved chunks and evaluate answer quality.

Pipeline for the final retrieval configuration (hybrid_rerank, top-5):
1. Load frozen queries (Q01..Q50) and match them to hybrid_rerank_results.json.
2. Generate an answer using ONLY the top-k retrieved chunks (temperature=0.0).
3. Compute automated 1-decimal numerical accuracy against the cited/passed chunks.
4. Judge faithfulness (1/0) and abstention (Y/N/NA) with an LLM judge (temperature=0.0).
5. Write JSON checkpoint + CSV report matching the evaluation table schema.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from dotenv import load_dotenv

from .build_ground_truth import (
    _is_content_filter_error,
    _strip_code_fences,
    get_llm_client,
)
from .retrieval_configs import load_frozen_queries

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Matches standalone numbers (optional sign, digits with optional commas, optional decimal),
# allowing standard attached measurement units (e.g., 300ml, 75g) on the right.
_UNIT_LOOKAHEAD = r"(?=(?:ml|mg|mcg|g|kg|cm|mm|km|hr|hrs|h|min|mins|s|lakh|lakhs|crore)?(?![A-Za-z0-9_]))"
_NUMBER_RE = re.compile(
    rf"(?<![A-Za-z0-9_])[-+]?\d{{1,3}}(?:,\d{{3}})*(?:\.\d+)?{_UNIT_LOOKAHEAD}"
    rf"|(?<![A-Za-z0-9_])[-+]?\d+(?:\.\d+)?{_UNIT_LOOKAHEAD}",
    re.IGNORECASE,
)
_CITE_BRACKET_RE = re.compile(r"\[([^\[\]]+)\]")
_BULLET_NUM_RE = re.compile(r"(?m)^\s*\d+[\.\)]\s+")
_IDENTIFIER_NUM_RE = re.compile(
    r"\b(?:COVID-\d+|NFHS-\d+|SDG\s+\d+(?:\.\d+)*|Chapter\s+\d+|Annexure\s+\d+|Box[-\s]?\d+|Table\s+[A-Za-z0-9.]+|Form\s+\d+[a-z]?|Phase\s+\d+)\b",
    re.IGNORECASE,
)


def _strip_non_figure_tokens(text: str) -> str:
    """Remove citations, list bullets, and named identifiers before counting figures."""
    cleaned = _CITE_BRACKET_RE.sub(" ", text)
    cleaned = _BULLET_NUM_RE.sub(" ", cleaned)
    cleaned = _IDENTIFIER_NUM_RE.sub(" ", cleaned)
    return cleaned


def extract_numbers(text: str, strip_citations: bool = True) -> List[float]:
    """Extract numeric values from text as floats."""
    target = _strip_non_figure_tokens(text) if strip_citations else text
    # Separate range hyphens/en-dashes like 2019-21 or 2017–2018 so the second number isn't parsed as negative
    target = re.sub(r"(?<=\d)[-–—](?=\d)", " ", target)
    values: List[float] = []
    for raw in _NUMBER_RE.findall(target):
        norm = raw.replace(",", "")
        try:
            values.append(float(norm))
        except ValueError:
            continue
    return values


def _split_sentences(text: str) -> List[str]:
    """Split answer into rough sentence/line segments for citation-aware matching."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    segments: List[str] = []
    for ln in lines:
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[])", ln)
        segments.extend(p.strip() for p in parts if p.strip())
    return segments


def _resolve_cited_chunks(segment: str, chunks: Sequence[Dict[str, Any]]) -> List[str]:
    """Return chunk texts referenced by chunk_id or 1-based [idx] citations in segment."""
    cited_texts: List[str] = []
    seen: set[str] = set()
    for bracket in _CITE_BRACKET_RE.findall(segment):
        for idx, chunk in enumerate(chunks, 1):
            cid = str(chunk.get("chunk_id", ""))
            ctext = str(chunk.get("chunk_text", ""))
            if cid and cid in bracket and cid not in seen:
                cited_texts.append(ctext)
                seen.add(cid)
            elif re.fullmatch(rf"\s*{idx}\s*", bracket) and cid not in seen:
                cited_texts.append(ctext)
                seen.add(cid)
    return cited_texts


def _round_1dec(val: float) -> Decimal:
    return Decimal(str(val)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)


def _matches_to_one_decimal(ans_val: float, source_vals: Sequence[float]) -> bool:
    """Return True if ans_val matches any source value rounded to 1 decimal place."""
    ans_rounded = _round_1dec(ans_val)
    for src_val in source_vals:
        if _round_1dec(src_val) == ans_rounded:
            return True
    return False


def compute_numerical_accuracy(
    answer: str,
    chunks: Sequence[Dict[str, Any]],
) -> Tuple[int, int, Optional[float], List[float]]:
    """Compute (figures_in_answer, figures_correct, numerical_accuracy, unmatched_figures).

    Numerical accuracy = share of figures in the answer that match the cited source
    chunk(s) (or any passed chunk when a sentence omits an inline citation) to 1 decimal.
    """
    all_source_numbers = [
        val for c in chunks for val in extract_numbers(str(c.get("chunk_text", "")), strip_citations=False)
    ]

    total_figs = 0
    correct_figs = 0
    unmatched: List[float] = []

    for seg in _split_sentences(answer):
        ans_nums = extract_numbers(seg, strip_citations=True)
        if not ans_nums:
            continue
        cited_texts = _resolve_cited_chunks(seg, chunks)
        if cited_texts:
            pool_nums = [
                val
                for ctext in cited_texts
                for val in extract_numbers(ctext, strip_citations=False)
            ]
        else:
            pool_nums = all_source_numbers

        for val in ans_nums:
            total_figs += 1
            if _matches_to_one_decimal(val, pool_nums):
                correct_figs += 1
            else:
                unmatched.append(val)

    accuracy: Optional[float] = (correct_figs / total_figs) if total_figs > 0 else None
    return total_figs, correct_figs, accuracy, unmatched


def format_chunks_for_prompt(chunks: Sequence[Dict[str, Any]]) -> str:
    """Format retrieved chunks with explicit chunk_id and doc_name headers."""
    blocks = []
    for idx, c in enumerate(chunks, 1):
        blocks.append(
            f"[{idx}] chunk_id: {c.get('chunk_id', '')} | source: {c.get('doc_name', '')}\n"
            f"{c.get('chunk_text', '')}"
        )
    return "\n\n".join(blocks)


def generate_grounded_answer(
    llm_client: Any,
    model: str,
    query: str,
    chunks: Sequence[Dict[str, Any]],
) -> str:
    """Generate an answer grounded strictly in the provided chunks."""
    context = format_chunks_for_prompt(chunks)
    system_msg = (
        "You are a precise public-health and maternal healthcare research assistant. "
        "Answer the user's question using ONLY the provided retrieved chunks. "
        "Do NOT use outside knowledge or extrapolate numbers not present in the chunks. "
        "Cite the exact chunk_id in square brackets like [chunk_id] for every claim and figure. "
        "Preserve exact numerical values and units from the chunks. "
        "If the retrieved chunks do not contain the evidence needed to answer (or only partially "
        "answer the question), explicitly abstain on the missing parts and state what is not in the provided chunks."
    )
    user_msg = (
        f"Question: {query}\n\n"
        f"Retrieved chunks:\n{context}\n\n"
        "Write a concise, accurate answer strictly grounded in the retrieved chunks with [chunk_id] citations."
    )
    try:
        resp = llm_client.chat.completions.create(
            model=model,
            temperature=0.0,
            max_tokens=700,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
        )
        choice = resp.choices[0]
        if getattr(choice, "finish_reason", None) == "content_filter":
            return "[CONTENT_FILTER_BLOCKED: unable to generate answer]"
        return (choice.message.content or "").strip()
    except Exception as exc:
        if _is_content_filter_error(exc):
            return "[CONTENT_FILTER_BLOCKED: unable to generate answer]"
        raise


def judge_answer_quality(
    llm_client: Any,
    model: str,
    query: str,
    chunks: Sequence[Dict[str, Any]],
    answer: str,
) -> Dict[str, Any]:
    """Judge faithfulness (1/0) and abstention (Y/N/NA) of the generated answer."""
    context = format_chunks_for_prompt(chunks)
    system_msg = (
        "You are a strict RAG answer faithfulness auditor. "
        "Verify every factual claim and number in the Generated Answer solely against the Retrieved Chunks."
    )
    user_msg = (
        f"Question: {query}\n\n"
        f"Retrieved Chunks:\n{context}\n\n"
        f"Generated Answer:\n{answer}\n\n"
        "Evaluate the Generated Answer and respond ONLY with valid JSON:\n"
        "{\n"
        '  "faithful": 0 or 1,\n'
        '  "abstained": "Y" or "N" or "NA",\n'
        '  "notes": "concise 1-sentence explanation"\n'
        "}\n"
        "Rules:\n"
        "- faithful = 1 ONLY if every substantive claim and number in the answer is directly supported by the retrieved chunks (or is an accurate abstention stating evidence is missing). Set 0 if anything is fabricated, distorted, or unsupported.\n"
        "- abstained = \"Y\" if evidence was missing (fully or partially) and the answer explicitly abstained on the missing part; \"N\" if evidence was missing and the answer guessed/fabricated instead of abstaining; \"NA\" if the retrieved chunks provided sufficient evidence so no abstention was needed."
    )
    try:
        resp = llm_client.chat.completions.create(
            model=model,
            temperature=0.0,
            max_tokens=220,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
        )
        choice = resp.choices[0]
        if getattr(choice, "finish_reason", None) == "content_filter":
            return {
                "faithful": 0,
                "abstained": "NA",
                "notes": "content_filter blocked judge call",
            }
        raw = _strip_code_fences(choice.message.content or "")
        parsed = json.loads(raw)
        faithful = 1 if int(parsed.get("faithful", 0)) >= 1 else 0
        abstained = str(parsed.get("abstained", "NA")).strip().upper()
        if abstained not in {"Y", "N", "NA"}:
            abstained = "NA"
        notes = str(parsed.get("notes", "")).strip()
        return {"faithful": faithful, "abstained": abstained, "notes": notes}
    except Exception as exc:
        if _is_content_filter_error(exc):
            return {
                "faithful": 0,
                "abstained": "NA",
                "notes": "content_filter blocked judge call",
            }
        logger.warning(f"Judge JSON parse/error fallback: {exc}")
        return {
            "faithful": 0,
            "abstained": "NA",
            "notes": f"judge_error: {str(exc)[:120]}",
        }


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def run_answer_evaluation(
    queries_path: Path,
    run_path: Path,
    output_json: Path,
    output_csv: Path,
    top_k: int = 5,
    delay: float = 0.0,
    resume: bool = False,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Generate and evaluate answers for all queries in queries_path."""
    queries = load_frozen_queries(queries_path)
    if limit is not None:
        queries = queries[:limit]

    with open(run_path, "r", encoding="utf-8") as f:
        run_payload = json.load(f)

    run_by_query_text = {
        str(entry.get("query", "")).strip(): entry
        for entry in run_payload.get("results", [])
    }

    llm_client, model_name = get_llm_client()
    logger.info(f"Loaded {len(queries)} queries | run={run_path.name} top-{top_k} | model={model_name}")

    existing_by_qid: Dict[str, Dict[str, Any]] = {}
    if resume and output_json.exists():
        with open(output_json, "r", encoding="utf-8") as f:
            prev = json.load(f)
        for row in prev.get("results", []):
            existing_by_qid[str(row["query_id"])] = row
        logger.info(f"Resuming: {len(existing_by_qid)} queries loaded from {output_json}")

    results: List[Dict[str, Any]] = []
    for idx, q in enumerate(queries, 1):
        qnum = int(q["query_num"])
        qid = f"Q{qnum:02d}"
        if qid in existing_by_qid:
            results.append(existing_by_qid[qid])
            logger.info(f"[{idx}/{len(queries)}] {qid}: loaded from checkpoint")
            continue

        qtext = q["query"].strip()
        run_entry = run_by_query_text.get(qtext)
        if run_entry is None:
            raise RuntimeError(f"Query {qid} not found by text in {run_path}")

        chunks = list((run_entry.get("top_k") or [])[:top_k])
        chunk_ids = [str(c.get("chunk_id", "")) for c in chunks]

        if delay > 0:
            time.sleep(delay)
        answer = generate_grounded_answer(llm_client, model_name, qtext, chunks)

        figs_in_ans, figs_correct, num_acc, unmatched = compute_numerical_accuracy(answer, chunks)

        if delay > 0:
            time.sleep(delay)
        verdict = judge_answer_quality(llm_client, model_name, qtext, chunks, answer)

        notes = verdict["notes"]
        if unmatched:
            unmatched_str = ", ".join(str(x) for x in unmatched[:5])
            notes = f"{notes} | Unmatched figures (1-dec): [{unmatched_str}]".strip(" |")

        row = {
            "query_id": qid,
            "query_num": str(qnum),
            "source_run_query_num": str(run_entry.get("query_num", "")),
            "query": qtext,
            "faithful to retrieved evidence (1/0)": verdict["faithful"],
            "figures in answer": figs_in_ans,
            "figures correct": figs_correct,
            "numerical accuracy (auto)": round(num_acc, 4) if num_acc is not None else "NA",
            "abstained when evidence missing (Y/N/NA)": verdict["abstained"],
            "judged by (human/LLM)": "LLM",
            "Generated Answer": answer,
            "ChunkID's Passed to the model": ", ".join(chunk_ids),
            "notes": notes,
        }
        results.append(row)

        checkpoint = {
            "metadata": {
                "config": run_payload.get("metadata", {}).get("config", "hybrid_rerank"),
                "top_k": top_k,
                "model": model_name,
                "temperature": 0.0,
                "numerical_accuracy_rule": "share of figures in answer matching cited source to 1 decimal",
                "total_queries": len(results),
                "generated_at": datetime.now(timezone.utc).isoformat(),
            },
            "results": results,
        }
        _atomic_write_json(output_json, checkpoint)
        logger.info(
            f"[{idx}/{len(queries)}] {qid}: faithful={verdict['faithful']} "
            f"figs={figs_correct}/{figs_in_ans} abstained={verdict['abstained']}"
        )

    # Summary stats
    n = len(results)
    faithful_rate = sum(int(r["faithful to retrieved evidence (1/0)"]) for r in results) / n if n else 0.0
    total_figs = sum(int(r["figures in answer"]) for r in results)
    total_correct = sum(int(r["figures correct"]) for r in results)
    num_accs = [float(r["numerical accuracy (auto)"]) for r in results if r["numerical accuracy (auto)"] != "NA"]
    macro_num_acc = (sum(num_accs) / len(num_accs)) if num_accs else None
    micro_num_acc = (total_correct / total_figs) if total_figs > 0 else None

    final_payload = {
        "metadata": {
            "config": run_payload.get("metadata", {}).get("config", "hybrid_rerank"),
            "top_k": top_k,
            "model": model_name,
            "temperature": 0.0,
            "numerical_accuracy_rule": "share of figures in answer matching cited source to 1 decimal",
            "total_queries": n,
            "faithful_count": sum(int(r["faithful to retrieved evidence (1/0)"]) for r in results),
            "faithful_rate": round(faithful_rate, 4),
            "total_figures_in_answers": total_figs,
            "total_figures_correct": total_correct,
            "micro_numerical_accuracy": round(micro_num_acc, 4) if micro_num_acc is not None else None,
            "macro_numerical_accuracy": round(macro_num_acc, 4) if macro_num_acc is not None else None,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        },
        "results": results,
    }
    _atomic_write_json(output_json, final_payload)

    fieldnames = [
        "query_id",
        "faithful to retrieved evidence (1/0)",
        "figures in answer",
        "figures correct",
        "numerical accuracy (auto)",
        "abstained when evidence missing (Y/N/NA)",
        "judged by (human/LLM)",
        "Generated Answer",
        "ChunkID's Passed to the model",
        "notes",
    ]
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in fieldnames})

    logger.info(f"Saved JSON -> {output_json}")
    logger.info(f"Saved CSV  -> {output_csv}")
    return final_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and evaluate grounded RAG answers.")
    parser.add_argument("--queries", type=Path, default=Path("evaluation/queries/frozen_queries.json"))
    parser.add_argument("--run-file", type=Path, default=Path("evaluation/runs/hybrid_rerank_results.json"))
    parser.add_argument("--output-json", type=Path, default=Path("evaluation/results/answer_quality_hybrid_rerank_top5.json"))
    parser.add_argument("--output-csv", type=Path, default=Path("evaluation/results/answer_quality_hybrid_rerank_top5.csv"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--delay", type=float, default=0.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    run_answer_evaluation(
        queries_path=args.queries,
        run_path=args.run_file,
        output_json=args.output_json,
        output_csv=args.output_csv,
        top_k=args.top_k,
        delay=args.delay,
        resume=args.resume,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
