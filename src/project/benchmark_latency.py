"""Benchmark per-query retrieval and cross-encoder reranking latencies across 50 queries.

Measures read-only search latencies against the configured Milvus collection
(`dense`, `bm25`, `hybrid`) and local CPU `CrossEncoder` reranking (`N=50`),
saving per-query timings and summary statistics (median, mean, p95) to JSON.
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import torch
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

from .retrieval_configs import (
    DEFAULT_CROSS_ENCODER,
    DEFAULT_EMBEDDING_MODEL,
    DENSE_SEARCH_PARAMS,
    OUTPUT_FIELDS,
    SPARSE_SEARCH_PARAMS,
    RetrievalRunner,
    load_frozen_queries,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def _summarize(values_ms: List[float]) -> Dict[str, float]:
    sorted_v = sorted(values_ms)
    n = len(sorted_v)
    p95_idx = min(n - 1, int(0.95 * (n - 1)))
    return {
        "count": n,
        "median_ms": round(statistics.median(sorted_v), 2),
        "mean_ms": round(statistics.mean(sorted_v), 2),
        "min_ms": round(sorted_v[0], 2),
        "max_ms": round(sorted_v[-1], 2),
        "p95_ms": round(sorted_v[p95_idx], 2),
    }


def run_benchmark(
    queries_path: Path,
    output_json: Path,
    candidate_depth: int = 50,
    rrf_k: int = 60,
    warmup: int = 2,
) -> Dict[str, Any]:
    queries = load_frozen_queries(queries_path)
    runner = RetrievalRunner(
        candidate_depth=candidate_depth,
        final_top_k=10,
        rrf_k=rrf_k,
        embedding_model_name=DEFAULT_EMBEDDING_MODEL,
        cross_encoder_name=DEFAULT_CROSS_ENCODER,
        load_reranker=True,
    )

    # Warmup passes (not recorded) so gRPC channel, Milvus cache, and CPU threads settle
    for wq in queries[:warmup]:
        with torch.no_grad():
            wv = runner.embedding_model.encode(
                [wq["query"]],
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )[0]
        _ = runner.search_bm25(wq["query"])
        _ = runner.search_dense(wv)
        hyb = runner.search_hybrid(wq["query"], wv)
        _ = runner.rerank_candidates(wq["query"], hyb)

    encode_ms_list: List[float] = []
    dense_search_ms_list: List[float] = []
    dense_e2e_ms_list: List[float] = []
    bm25_ms_list: List[float] = []
    hybrid_search_ms_list: List[float] = []
    hybrid_e2e_ms_list: List[float] = []
    rerank_hybrid_ms_list: List[float] = []
    per_query: List[Dict[str, Any]] = []

    for idx, q in enumerate(queries, 1):
        qtext = q["query"]

        t0 = time.perf_counter()
        with torch.no_grad():
            vec = runner.embedding_model.encode(
                [qtext],
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )[0]
        encode_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        _ = runner.search_dense(vec)
        dense_search_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        _ = runner.search_bm25(qtext)
        bm25_ms = (time.perf_counter() - t2) * 1000.0

        t3 = time.perf_counter()
        hyb_pool = runner.search_hybrid(qtext, vec)
        hybrid_search_ms = (time.perf_counter() - t3) * 1000.0

        t4 = time.perf_counter()
        _ = runner.rerank_candidates(qtext, hyb_pool)
        rerank_ms = (time.perf_counter() - t4) * 1000.0

        dense_e2e_ms = encode_ms + dense_search_ms
        hybrid_e2e_ms = encode_ms + hybrid_search_ms

        encode_ms_list.append(encode_ms)
        dense_search_ms_list.append(dense_search_ms)
        dense_e2e_ms_list.append(dense_e2e_ms)
        bm25_ms_list.append(bm25_ms)
        hybrid_search_ms_list.append(hybrid_search_ms)
        hybrid_e2e_ms_list.append(hybrid_e2e_ms)
        rerank_hybrid_ms_list.append(rerank_ms)

        per_query.append({
            "query_num": q["query_num"],
            "pool_size_reranked": len(hyb_pool),
            "query_encode_ms": round(encode_ms, 2),
            "dense_search_ms": round(dense_search_ms, 2),
            "dense_e2e_ms": round(dense_e2e_ms, 2),
            "bm25_search_ms": round(bm25_ms, 2),
            "hybrid_search_ms": round(hybrid_search_ms, 2),
            "hybrid_e2e_ms": round(hybrid_e2e_ms, 2),
            "cross_encoder_rerank_ms": round(rerank_ms, 2),
        })
        if idx % 10 == 0 or idx == len(queries):
            logger.info(
                f"[{idx}/{len(queries)}] encode={encode_ms:.1f}ms dense={dense_search_ms:.1f}ms "
                f"bm25={bm25_ms:.1f}ms hybrid={hybrid_search_ms:.1f}ms rerank={rerank_ms:.1f}ms"
            )

    summary = {
        "metadata": {
            "collection": runner._collection_name,
            "candidate_depth": candidate_depth,
            "rrf_k": rrf_k,
            "embedding_model": DEFAULT_EMBEDDING_MODEL,
            "cross_encoder_model": DEFAULT_CROSS_ENCODER,
            "device": "cpu",
            "total_queries": len(queries),
            "warmup_queries": warmup,
            "dense_search_params": DENSE_SEARCH_PARAMS,
            "sparse_search_params": SPARSE_SEARCH_PARAMS,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        },
        "summary": {
            "query_encode": _summarize(encode_ms_list),
            "dense_retrieval_milvus_only": _summarize(dense_search_ms_list),
            "dense_retrieval_end_to_end": _summarize(dense_e2e_ms_list),
            "bm25_retrieval": _summarize(bm25_ms_list),
            "hybrid_fusion_milvus_only": _summarize(hybrid_search_ms_list),
            "hybrid_fusion_end_to_end": _summarize(hybrid_e2e_ms_list),
            "cross_encoder_rerank": _summarize(rerank_hybrid_ms_list),
        },
        "per_query": per_query,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Saved latency benchmark -> {output_json}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark per-query retrieval and rerank latencies.")
    parser.add_argument("--queries", type=Path, default=Path("evaluation/queries/frozen_queries.json"))
    parser.add_argument("--output-json", type=Path, default=Path("evaluation/results/latency_benchmark_50q.json"))
    parser.add_argument("--candidate-depth", type=int, default=50)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args()

    res = run_benchmark(
        queries_path=args.queries,
        output_json=args.output_json,
        candidate_depth=args.candidate_depth,
        rrf_k=args.rrf_k,
        warmup=args.warmup,
    )
    print(json.dumps(res["summary"], indent=2))


if __name__ == "__main__":
    main()
