"""Build a shared binary ground-truth set R by pooling retrieved chunks across configs.

Modes:
- llm      : Generates an unbiased reference answer (without seeing chunks), then uses
             Azure OpenAI / OpenAI from .env to judge each pooled chunk as 1 (relevant) or 0.
- template : Pools unique chunks across configs with relevant=0 placeholders for manual labeling.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

from .retrieval_configs import ALL_CONFIGS, load_frozen_queries

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def get_llm_client() -> Tuple[Any, str]:
    """Initialize OpenAI or AzureOpenAI client from environment variables."""
    from openai import AzureOpenAI, OpenAI

    azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    azure_key = os.getenv("AZURE_OPENAI_API_KEY")
    api_version = os.getenv("AZURE_API_VERSION_GPT") or os.getenv(
        "OPENAI_API_VERSION", "2024-02-15-preview"
    )
    deployment = os.getenv("AZURE_DEPLOYMENT_NAME", "gpt-4o")

    if azure_endpoint and azure_key:
        clean_endpoint = azure_endpoint.rstrip("/")
        if (
            "services.ai.azure.com" in clean_endpoint
            or clean_endpoint.endswith("/v1")
            or clean_endpoint.endswith("/models")
        ):
            return (
                OpenAI(
                    base_url=clean_endpoint,
                    api_key=azure_key,
                    default_headers={"api-key": azure_key},
                    max_retries=6,
                ),
                deployment,
            )
        return (
            AzureOpenAI(
                api_key=azure_key,
                api_version=api_version,
                azure_endpoint=clean_endpoint,
                max_retries=6,
            ),
            deployment,
        )

    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        return OpenAI(api_key=openai_key, max_retries=6), os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    raise RuntimeError(
        "No LLM credentials found. Set AZURE_OPENAI_ENDPOINT & AZURE_OPENAI_API_KEY "
        "(or OPENAI_API_KEY) in .env, or run with --mode template."
    )


def pool_candidates_for_queries(
    queries: List[Dict[str, Any]],
    runs_dir: Path,
    pool_depth: int,
) -> Dict[str, List[Dict[str, Any]]]:
    """Collect unique chunks across all available config runs for each query_num."""
    pooled: Dict[str, Dict[str, Dict[str, Any]]] = {q["query_num"]: {} for q in queries}

    for cfg in ALL_CONFIGS:
        run_file = runs_dir / f"{cfg}_results.json"
        if not run_file.exists():
            continue
        with open(run_file, "r", encoding="utf-8") as f:
            payload = json.load(f)

        for entry in payload.get("results", []):
            q_num = str(entry.get("query_num"))
            if q_num not in pooled:
                continue
            candidates = entry.get("candidates") or entry.get("top_k") or []
            for item in candidates[:pool_depth]:
                cid = str(item.get("chunk_id", ""))
                if not cid:
                    continue
                if cid not in pooled[q_num]:
                    pooled[q_num][cid] = {
                        "chunk_id": cid,
                        "source_id": str(item.get("source_id") or item.get("doc_name", "")),
                        "doc_name": str(item.get("doc_name", "")),
                        "chunk_text": str(item.get("chunk_text", "")),
                        "found_by": [cfg],
                    }
                elif cfg not in pooled[q_num][cid]["found_by"]:
                    pooled[q_num][cid]["found_by"].append(cfg)

    return {q_num: list(chunks_map.values()) for q_num, chunks_map in pooled.items()}


def _is_content_filter_error(exc: Exception) -> bool:
    """Return True if an OpenAI/Azure error was caused by content filtering."""
    msg = str(exc).lower()
    if "content_filter" in msg or "content management policy" in msg:
        return True
    body = getattr(exc, "body", None)
    if isinstance(body, dict) and "content_filter" in json.dumps(body).lower():
        return True
    return False


def _strip_code_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _save_ground_truth(output_path: Path, payload: Dict[str, Any]) -> None:
    """Atomically write ground-truth JSON so interrupts never corrupt checkpoints."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, output_path)


def _generate_reference_answer(llm_client: Any, model: str, query: str) -> str:
    """Produce a concise reference answer from the query alone to avoid chunk bias."""
    try:
        resp = llm_client.chat.completions.create(
            model=model,
            temperature=0.0,
            max_tokens=250,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Describe concisely what facts, entities, or relationships are needed "
                        "to answer the user's question accurately. Keep language strictly neutral "
                        "and clinical."
                    ),
                },
                {"role": "user", "content": query},
            ],
        )
        choice = resp.choices[0]
        if getattr(choice, "finish_reason", None) == "content_filter":
            logger.warning("Reference hint blocked by content_filter; continuing without hint.")
            return ""
        return (choice.message.content or "").strip()
    except Exception as exc:
        if _is_content_filter_error(exc):
            logger.warning("Reference hint blocked by content_filter; continuing without hint.")
            return ""
        raise


def _judge_chunk_binary(
    llm_client: Any,
    model: str,
    query: str,
    reference_hint: str,
    required_sources: List[str],
    chunk: Dict[str, Any],
) -> Tuple[int, str]:
    """Ask the LLM judge whether a chunk contains relevant evidence (1) or not (0)."""
    req_str = ", ".join(required_sources) if required_sources else "any"
    prompt = (
        f"Question: {query}\n"
        f"Required source types (if specified): {req_str}\n"
        f"Expected evidence summary: {reference_hint}\n\n"
        f"Chunk source_id: {chunk.get('source_id', '')}\n"
        f"Chunk text:\n{chunk.get('chunk_text', '')}\n\n"
        "Respond ONLY with valid JSON: {\"relevant\": 0 or 1, \"reason\": \"short neutral 1-sentence reason\"}.\n"
        "Do NOT quote explicit, sensitive, or anatomical phrases from the chunk in your reason.\n"
        "Mark relevant=1 ONLY if this chunk directly helps answer the question or provides one of "
        "the required linking facts/entities for a multi-hop question."
    )
    try:
        resp = llm_client.chat.completions.create(
            model=model,
            temperature=0.0,
            max_tokens=120,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a strict information retrieval relevance judge for public health "
                        "and maternal healthcare research documents. Use concise, neutral language."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        )
    except Exception as exc:
        if _is_content_filter_error(exc):
            logger.warning(
                f"Content filter blocked chunk {chunk.get('chunk_id')} ({chunk.get('doc_name', '')}); "
                "marking relevant=0 for manual review."
            )
            return 0, "content_filter_blocked: manual_review_recommended"
        raise

    choice = resp.choices[0]
    if getattr(choice, "finish_reason", None) == "content_filter":
        logger.warning(
            f"Content filter blocked response for chunk {chunk.get('chunk_id')} "
            f"({chunk.get('doc_name', '')}); marking relevant=0 for manual review."
        )
        return 0, "content_filter_blocked: manual_review_recommended"

    raw = _strip_code_fences(choice.message.content or "")
    try:
        parsed = json.loads(raw)
        rel = 1 if int(parsed.get("relevant", 0)) >= 1 else 0
        reason = str(parsed.get("reason", ""))
        return rel, reason
    except Exception:
        rel = 1 if '"relevant": 1' in raw or '"relevant":1' in raw else 0
        return rel, raw[:200]


def _judge_chunk_batch(
    llm_client: Any,
    model: str,
    query: str,
    reference_hint: str,
    required_sources: List[str],
    chunks: List[Dict[str, Any]],
    delay: float = 0.0,
) -> List[Tuple[int, str]]:
    """Judge a batch of chunks in one LLM call, falling back to single-chunk on errors."""
    if len(chunks) <= 1:
        if not chunks:
            return []
        if delay > 0:
            time.sleep(delay)
        return [
            _judge_chunk_binary(llm_client, model, query, reference_hint, required_sources, chunks[0])
        ]

    req_str = ", ".join(required_sources) if required_sources else "any"
    chunk_blocks = []
    for idx, chunk in enumerate(chunks):
        chunk_blocks.append(
            f"--- CHUNK {idx} (source_id: {chunk.get('source_id', '')}) ---\n"
            f"{chunk.get('chunk_text', '')}"
        )
    joined_chunks = "\n\n".join(chunk_blocks)

    prompt = (
        f"Question: {query}\n"
        f"Required source types (if specified): {req_str}\n"
        f"Expected evidence summary: {reference_hint}\n\n"
        f"Evaluate ALL {len(chunks)} chunks below independently.\n\n"
        f"{joined_chunks}\n\n"
        f"Respond ONLY with a valid JSON array containing exactly {len(chunks)} objects:\n"
        '[{"id": 0, "relevant": 0 or 1, "reason": "short neutral phrase"}, ...]\n'
        "Do NOT quote explicit, sensitive, or anatomical phrases from any chunk in your reasons.\n"
        "Mark relevant=1 ONLY if that chunk directly helps answer the question or provides one of "
        "the required linking facts/entities for a multi-hop question."
    )

    if delay > 0:
        time.sleep(delay)

    parsed_by_id: Dict[int, Tuple[int, str]] = {}
    try:
        resp = llm_client.chat.completions.create(
            model=model,
            temperature=0.0,
            max_tokens=max(160, 80 * len(chunks)),
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a strict information retrieval relevance judge for public health "
                        "and maternal healthcare research documents. Use concise, neutral language."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        )
        choice = resp.choices[0]
        if getattr(choice, "finish_reason", None) == "content_filter":
            logger.warning(
                f"Batch of {len(chunks)} hit content_filter finish_reason; falling back to single-chunk calls."
            )
        else:
            raw = _strip_code_fences(choice.message.content or "")
            data = json.loads(raw)
            if isinstance(data, dict):
                for key in ("results", "judgments", "items"):
                    if isinstance(data.get(key), list):
                        data = data[key]
                        break
            if isinstance(data, list):
                for item in data:
                    if not isinstance(item, dict) or "id" not in item:
                        continue
                    try:
                        cid_idx = int(item["id"])
                    except Exception:
                        continue
                    if 0 <= cid_idx < len(chunks):
                        rel = 1 if int(item.get("relevant", 0)) >= 1 else 0
                        reason = str(item.get("reason", ""))
                        parsed_by_id[cid_idx] = (rel, reason)
            else:
                logger.warning("Batch response was not a JSON array; falling back to single-chunk calls.")
    except Exception as exc:
        if _is_content_filter_error(exc):
            logger.warning(
                f"Batch of {len(chunks)} hit content_filter; falling back to single-chunk calls "
                "to isolate only the blocked chunk."
            )
        elif isinstance(exc, (json.JSONDecodeError, ValueError, TypeError)):
            logger.warning(
                f"Batch JSON parse failed ({exc}); falling back to single-chunk calls."
            )
        else:
            raise

    results: List[Tuple[int, str]] = []
    for idx, chunk in enumerate(chunks):
        if idx in parsed_by_id:
            results.append(parsed_by_id[idx])
        else:
            if delay > 0:
                time.sleep(delay)
            results.append(
                _judge_chunk_binary(llm_client, model, query, reference_hint, required_sources, chunk)
            )
    return results


def build_ground_truth(
    queries: List[Dict[str, Any]],
    runs_dir: Path,
    output_path: Path,
    pool_depth: int = 20,
    mode: str = "llm",
    batch_size: int = 10,
    delay: float = 0.0,
    resume: bool = False,
) -> Dict[str, Any]:
    """Create evaluation/ground_truth.json from pooled retrieval candidates."""
    pooled = pool_candidates_for_queries(queries, runs_dir, pool_depth)
    llm_client: Optional[Any] = None
    model_name = ""
    if mode == "llm":
        llm_client, model_name = get_llm_client()
        logger.info(
            f"Using LLM judge model: {model_name} (batch_size={batch_size}, delay={delay}s)"
        )

    existing_by_q: Dict[str, Dict[str, Any]] = {}
    if resume and output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            prev = json.load(f)
        if prev.get("pool_depth") != pool_depth or prev.get("mode") != mode:
            raise RuntimeError(
                f"Cannot resume {output_path}: existing file has mode={prev.get('mode')}, "
                f"pool_depth={prev.get('pool_depth')}, but requested mode={mode}, "
                f"pool_depth={pool_depth}."
            )
        for entry in prev.get("queries", []):
            existing_by_q[str(entry.get("query_num"))] = entry
        logger.info(f"Resuming from {output_path}: {len(existing_by_q)} queries already completed.")

    entries: List[Dict[str, Any]] = []
    for idx, q in enumerate(queries, 1):
        q_num = q["query_num"]
        if q_num in existing_by_q:
            entries.append(existing_by_q[q_num])
            logger.info(f"[{idx}/{len(queries)}] Query {q_num}: loaded from checkpoint (skipping)")
            continue

        q_text = q["query"]
        req_sources = q.get("required_sources", [])
        candidates = pooled.get(q_num, [])
        logger.info(f"[{idx}/{len(queries)}] Query {q_num}: {len(candidates)} unique pooled chunks")

        ref_hint = ""
        if mode == "llm" and llm_client is not None and candidates:
            if delay > 0:
                time.sleep(delay)
            ref_hint = _generate_reference_answer(llm_client, model_name, q_text)

        if mode == "llm" and llm_client is not None:
            verdicts: List[Tuple[int, str]] = []
            step = max(1, batch_size)
            for start in range(0, len(candidates), step):
                chunk_slice = candidates[start : start + step]
                verdicts.extend(
                    _judge_chunk_batch(
                        llm_client,
                        model_name,
                        q_text,
                        ref_hint,
                        req_sources,
                        chunk_slice,
                        delay=delay,
                    )
                )
        else:
            verdicts = [(0, "manual_review_pending")] * len(candidates)

        judgments: List[Dict[str, Any]] = []
        relevant_ids: List[str] = []
        relevant_sources = set()

        for cand, (rel, reason) in zip(candidates, verdicts):
            if rel == 1:
                relevant_ids.append(cand["chunk_id"])
                if cand.get("source_id"):
                    relevant_sources.add(cand["source_id"])

            judgments.append({
                "chunk_id": cand["chunk_id"],
                "source_id": cand.get("source_id", ""),
                "doc_name": cand.get("doc_name", ""),
                "relevant": rel,
                "reason": reason,
                "found_by": cand.get("found_by", []),
                "chunk_text_preview": cand.get("chunk_text", "")[:350],
            })

        missing_required = [
            src
            for src in req_sources
            if not any(src.lower() in s.lower() for s in relevant_sources)
        ]
        if mode == "llm" and missing_required:
            logger.warning(
                f"Query {q_num} ({q.get('query_type')}): relevant set missing required sources {missing_required}"
            )

        blocked_count = sum(
            1 for j in judgments if str(j.get("reason", "")).startswith("content_filter_blocked")
        )
        if blocked_count:
            logger.warning(
                f"Query {q_num}: {blocked_count} chunk(s) blocked by content_filter (marked relevant=0)"
            )

        entries.append({
            "query_num": q_num,
            "query": q_text,
            "query_type": q.get("query_type", "general"),
            "required_sources": req_sources,
            "relevant_chunk_ids": relevant_ids,
            "relevant_count": len(relevant_ids),
            "content_filter_blocked_count": blocked_count,
            "missing_required_sources": missing_required if mode == "llm" else req_sources,
            "reference_hint": ref_hint,
            "judgments": judgments,
        })

        checkpoint_payload = {
            "mode": mode,
            "pool_depth": pool_depth,
            "total_queries": len(entries),
            "expected_total_queries": len(queries),
            "queries": entries,
        }
        _save_ground_truth(output_path, checkpoint_payload)
        logger.info(
            f"Checkpoint saved ({len(entries)}/{len(queries)} queries) -> {output_path} "
            f"(relevant={len(relevant_ids)}/{len(candidates)})"
        )

    payload = {
        "mode": mode,
        "pool_depth": pool_depth,
        "total_queries": len(entries),
        "queries": entries,
    }
    _save_ground_truth(output_path, payload)
    logger.info(f"Saved ground truth -> {output_path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build shared binary ground-truth labels across all retrieval configs."
    )
    parser.add_argument(
        "--queries",
        type=Path,
        default=Path("evaluation/queries/frozen_queries.json"),
    )
    parser.add_argument("--runs-dir", type=Path, default=Path("evaluation/runs"))
    parser.add_argument("--output", type=Path, default=Path("evaluation/ground_truth.json"))
    parser.add_argument(
        "--pool-depth",
        type=int,
        default=20,
        help="Max candidates per config to pool into relevance judging.",
    )
    parser.add_argument(
        "--mode",
        choices=("llm", "template"),
        default="llm",
        help="'llm' scores pooled chunks with Azure OpenAI; 'template' creates 0-filled JSON for manual labeling.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Chunks judged per LLM call (falls back to single-chunk on content_filter or parse errors).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Optional seconds to sleep between LLM calls to ease Azure 429 rate limits.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from already-completed queries saved in --output.",
    )
    args = parser.parse_args()

    queries = load_frozen_queries(args.queries)
    build_ground_truth(
        queries=queries,
        runs_dir=args.runs_dir,
        output_path=args.output,
        pool_depth=args.pool_depth,
        mode=args.mode,
        batch_size=args.batch_size,
        delay=args.delay,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
