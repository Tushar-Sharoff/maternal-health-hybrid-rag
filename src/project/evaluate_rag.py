"""Compute P@k, R@k, F1@k, NDCG@k, Hit@k (k in {1,3,5,10}) and MRR across 5 configs.

Metric rules implemented:
- P@k, R@k, F1@k, NDCG@k, Hit@k computed per query for k in {1, 3, 5, 10}, then averaged.
- F1@k is computed per query from that query's P@k and R@k before averaging (never from mean P/R).
- NDCG@k uses binary relevance, IDCG capped at min(|R|, k), returns 0 when nothing relevant is retrieved.
- Queries with |R| = 0 are excluded from averages and the excluded count + IDs are reported.
- MRR is computed at both final cut-off (e.g. MRR@10) and full candidate pool depth (e.g. MRR@50).
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .retrieval_configs import ALL_CONFIGS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

K_VALUES = (1, 3, 5, 10)


def precision_at_k(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    top = retrieved_ids[:k]
    hits = sum(1 for cid in top if cid in relevant_ids)
    return hits / k


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    top = retrieved_ids[:k]
    hits = sum(1 for cid in top if cid in relevant_ids)
    return hits / len(relevant_ids)


def f1_from_pr(precision: float, recall: float) -> float:
    denom = precision + recall
    if denom == 0.0:
        return 0.0
    return (2.0 * precision * recall) / denom


def hit_at_k(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    return 1.0 if any(cid in relevant_ids for cid in retrieved_ids[:k]) else 0.0


def ndcg_at_k(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    """Binary NDCG@k with IDCG capped at min(|R|, k); returns 0 if no relevant retrieved."""
    if not relevant_ids or k <= 0:
        return 0.0

    dcg = 0.0
    for idx, cid in enumerate(retrieved_ids[:k], 1):
        if cid in relevant_ids:
            dcg += 1.0 / math.log2(idx + 1)

    if dcg == 0.0:
        return 0.0

    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def reciprocal_rank(
    retrieved_ids: Sequence[str], relevant_ids: Set[str], depth: Optional[int] = None
) -> Tuple[float, Optional[int]]:
    """Return (1 / first_relevant_rank, first_relevant_rank) within depth, or (0.0, None)."""
    window = retrieved_ids[:depth] if depth is not None else retrieved_ids
    for idx, cid in enumerate(window, 1):
        if cid in relevant_ids:
            return 1.0 / idx, idx
    return 0.0, None


def load_ground_truth(gt_path: Path) -> Dict[str, Set[str]]:
    """Load per-query relevant chunk_id sets from ground_truth.json."""
    with open(gt_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    entries = payload["queries"] if isinstance(payload, dict) and "queries" in payload else payload
    gt_map: Dict[str, Set[str]] = {}
    for entry in entries:
        q_num = str(entry.get("query_num"))
        rel_ids: Set[str] = set()
        if "relevant_chunk_ids" in entry and entry["relevant_chunk_ids"]:
            rel_ids = {str(cid) for cid in entry["relevant_chunk_ids"]}
        elif "judgments" in entry:
            rel_ids = {
                str(j["chunk_id"])
                for j in entry["judgments"]
                if int(j.get("relevant", 0)) >= 1 and j.get("chunk_id")
            }
        gt_map[q_num] = rel_ids
    return gt_map


def score_single_query(
    top_k_ids: Sequence[str],
    pool_ids: Sequence[str],
    relevant_ids: Set[str],
    k_values: Sequence[int] = K_VALUES,
    final_depth: int = 10,
    pool_depth: int = 50,
) -> Dict[str, Any]:
    """Compute all required metrics for one query."""
    metrics: Dict[str, Any] = {"relevant_total": len(relevant_ids)}
    for k in k_values:
        p = precision_at_k(top_k_ids, relevant_ids, k)
        r = recall_at_k(top_k_ids, relevant_ids, k)
        f1 = f1_from_pr(p, r)
        ndcg = ndcg_at_k(top_k_ids, relevant_ids, k)
        hit = hit_at_k(top_k_ids, relevant_ids, k)
        metrics[f"P@{k}"] = p
        metrics[f"R@{k}"] = r
        metrics[f"F1@{k}"] = f1
        metrics[f"NDCG@{k}"] = ndcg
        metrics[f"Hit@{k}"] = hit

    mrr_final, first_rank_final = reciprocal_rank(top_k_ids, relevant_ids, depth=final_depth)
    mrr_pool, first_rank_pool = reciprocal_rank(pool_ids, relevant_ids, depth=pool_depth)
    metrics[f"MRR@{final_depth}"] = mrr_final
    metrics[f"MRR@{pool_depth}"] = mrr_pool
    metrics["first_rel_rank_top_k"] = first_rank_final
    metrics["first_rel_rank_pool"] = first_rank_pool
    return metrics


def _mean_dict(rows: List[Dict[str, Any]], metric_keys: Iterable[str]) -> Dict[str, float]:
    if not rows:
        return {k: 0.0 for k in metric_keys}
    n = len(rows)
    return {k: sum(float(row[k]) for row in rows) / n for k in metric_keys}


def evaluate_config_run(
    run_path: Path,
    ground_truth: Dict[str, Set[str]],
    k_values: Sequence[int] = K_VALUES,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Evaluate one <config>_results.json file against ground truth."""
    with open(run_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    meta = payload.get("metadata", {})
    cfg_name = str(meta.get("config") or run_path.stem.replace("_results", ""))
    candidate_depth = int(meta.get("candidate_depth") or 50)
    final_top_k = int(meta.get("final_top_k") or 10)

    metric_keys = [
        f"{metric}@{k}"
        for k in k_values
        for metric in ("P", "R", "F1", "NDCG", "Hit")
    ] + [f"MRR@{final_top_k}", f"MRR@{candidate_depth}"]

    per_query_rows: List[Dict[str, Any]] = []
    evaluated_rows: List[Dict[str, Any]] = []
    excluded_zero_rel: List[str] = []

    for entry in payload.get("results", []):
        q_num = str(entry.get("query_num"))
        rel_ids = ground_truth.get(q_num, set())

        top_k_items = entry.get("top_k") or []
        pool_items = entry.get("candidates") or top_k_items
        top_k_ids = [str(x.get("chunk_id", "")) for x in top_k_items]
        pool_ids = [str(x.get("chunk_id", "")) for x in pool_items]

        row: Dict[str, Any] = {
            "config": cfg_name,
            "query_num": q_num,
            "query_type": entry.get("query_type", "general"),
            "query": entry.get("query", ""),
            "excluded_zero_relevant": len(rel_ids) == 0,
        }

        if len(rel_ids) == 0:
            excluded_zero_rel.append(q_num)
            row["relevant_total"] = 0
            for mk in metric_keys:
                row[mk] = None
            row["first_rel_rank_top_k"] = None
            row["first_rel_rank_pool"] = None
        else:
            q_metrics = score_single_query(
                top_k_ids=top_k_ids,
                pool_ids=pool_ids,
                relevant_ids=rel_ids,
                k_values=k_values,
                final_depth=final_top_k,
                pool_depth=candidate_depth,
            )
            row.update(q_metrics)
            evaluated_rows.append(row)

        per_query_rows.append(row)

    by_type: Dict[str, Dict[str, Any]] = {}
    query_types = sorted({r["query_type"] for r in evaluated_rows})
    for q_type in query_types:
        subset = [r for r in evaluated_rows if r["query_type"] == q_type]
        by_type[q_type] = {
            "evaluated_queries": len(subset),
            "metrics": _mean_dict(subset, metric_keys),
        }

    summary = {
        "config": cfg_name,
        "candidate_depth": candidate_depth,
        "final_top_k": final_top_k,
        "total_queries_in_run": len(per_query_rows),
        "evaluated_queries": len(evaluated_rows),
        "excluded_zero_relevant_count": len(excluded_zero_rel),
        "excluded_zero_relevant_queries": excluded_zero_rel,
        "metrics": _mean_dict(evaluated_rows, metric_keys),
        "by_query_type": by_type,
    }
    return summary, per_query_rows


def evaluate_all(
    runs_dir: Path,
    ground_truth_path: Path,
    output_dir: Path,
    configs: Sequence[str] = ALL_CONFIGS,
) -> Dict[str, Any]:
    """Evaluate all available config runs and write summary JSON + CSV tables."""
    ground_truth = load_ground_truth(ground_truth_path)

    summaries: List[Dict[str, Any]] = []
    all_per_query: List[Dict[str, Any]] = []

    for cfg in configs:
        run_path = runs_dir / f"{cfg}_results.json"
        if not run_path.exists():
            logger.warning(f"Skipping missing run file: {run_path}")
            continue
        summary, rows = evaluate_config_run(run_path, ground_truth)
        summaries.append(summary)
        all_per_query.extend(rows)

    if not summaries:
        raise RuntimeError(f"No matching *_results.json files found in {runs_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Save comparison_table.csv
    metric_cols = list(summaries[0]["metrics"].keys())
    comp_fields = [
        "config",
        "candidate_depth",
        "final_top_k",
        "evaluated_queries",
        "excluded_zero_relevant_count",
        *metric_cols,
    ]
    comp_csv = output_dir / "comparison_table.csv"
    with open(comp_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=comp_fields)
        writer.writeheader()
        for s in summaries:
            row = {
                "config": s["config"],
                "candidate_depth": s["candidate_depth"],
                "final_top_k": s["final_top_k"],
                "evaluated_queries": s["evaluated_queries"],
                "excluded_zero_relevant_count": s["excluded_zero_relevant_count"],
            }
            for mc in metric_cols:
                row[mc] = round(s["metrics"][mc], 4)
            writer.writerow(row)

    # Save per_query_metrics.csv
    pq_fields = [
        "config",
        "query_num",
        "query_type",
        "relevant_total",
        "excluded_zero_relevant",
        "first_rel_rank_top_k",
        "first_rel_rank_pool",
        *metric_cols,
        "query",
    ]
    pq_csv = output_dir / "per_query_metrics.csv"
    with open(pq_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=pq_fields)
        writer.writeheader()
        for r in all_per_query:
            formatted = dict(r)
            for mc in metric_cols:
                if formatted[mc] is not None:
                    formatted[mc] = round(float(formatted[mc]), 4)
            writer.writerow(formatted)

    # Save evaluation_summary.json
    summary_json = output_dir / "evaluation_summary.json"
    full_summary = {
        "k_values": list(K_VALUES),
        "configs": summaries,
    }
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2, ensure_ascii=False)

    _print_summary_table(summaries)
    logger.info(f"Saved comparison table -> {comp_csv}")
    logger.info(f"Saved per-query metrics -> {pq_csv}")
    logger.info(f"Saved evaluation summary -> {summary_json}")
    return full_summary


def _print_summary_table(summaries: List[Dict[str, Any]]) -> None:
    if not summaries:
        return
    mrr_cols = [c for c in summaries[0]["metrics"].keys() if c.startswith("MRR@")]
    display_cols = [
        "P@1", "P@3", "P@5", "P@10",
        "R@1", "R@3", "R@5", "R@10",
        "F1@1", "F1@3", "F1@5", "F1@10",
        "NDCG@1", "NDCG@3", "NDCG@5", "NDCG@10",
        "Hit@1", "Hit@3", "Hit@5", "Hit@10",
        *mrr_cols,
    ]
    header = f"{'Config':<16} {'Eval':>4} {'Excl(|R|=0)':>11} " + " ".join(
        f"{c:>8}" for c in display_cols
    )
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for s in summaries:
        vals = " ".join(f"{s['metrics'][c]:8.4f}" for c in display_cols)
        print(
            f"{s['config']:<16} {s['evaluated_queries']:>4} "
            f"{s['excluded_zero_relevant_count']:>11} {vals}"
        )
    print("=" * len(header) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute P@k, R@k, F1@k, NDCG@k, Hit@k (k=1,3,5,10) and MRR across configs."
    )
    parser.add_argument("--runs-dir", type=Path, default=Path("evaluation/runs"))
    parser.add_argument("--ground-truth", type=Path, default=Path("evaluation/ground_truth.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("evaluation/results"))
    parser.add_argument("--configs", nargs="+", choices=ALL_CONFIGS, default=list(ALL_CONFIGS))
    args = parser.parse_args()

    evaluate_all(
        runs_dir=args.runs_dir,
        ground_truth_path=args.ground_truth,
        output_dir=args.output_dir,
        configs=args.configs,
    )


if __name__ == "__main__":
    main()
