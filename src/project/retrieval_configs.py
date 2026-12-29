"""Run all 5 retrieval configurations at equal first-stage candidate depth.

Configurations:
1. bm25           - Milvus sparse BM25 search
2. dense          - Milvus dense cosine vector search
3. hybrid         - Milvus hybrid_search (BM25 + Dense + RRFRanker)
4. dense_rerank   - Dense candidates reranked by Cross-Encoder
5. hybrid_rerank  - Hybrid candidates reranked by Cross-Encoder

Every configuration uses the exact same first-stage candidate depth (default 50)
and the exact same final cut-off (default 10) for fair ablation analysis.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from pymilvus import AnnSearchRequest, RRFRanker
from sentence_transformers import CrossEncoder, SentenceTransformer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

ALL_CONFIGS = ("bm25", "dense", "hybrid", "dense_rerank", "hybrid_rerank")
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
DEFAULT_CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
OUTPUT_FIELDS = ["chunk_id", "doc_id", "doc_name", "source_id", "chunk_text"]

SPARSE_SEARCH_PARAMS = {
    "metric_type": "BM25",
    "params": {
        "inverted_index_algo": "DAAT_MAXSCORE",
        "bm25_k1": 1.2,
        "bm25_b": 0.75,
    },
}

DENSE_SEARCH_PARAMS = {
    "metric_type": "COSINE",
    "params": {"ef": 300},
}


def _extract_hit_fields(hit: Any, rank: int) -> Dict[str, Any]:
    """Normalize a PyMilvus search or hybrid_search hit into a plain dict."""
    if isinstance(hit, dict):
        entity = hit.get("entity") or {}
        score = hit.get("distance", hit.get("score", 0.0))
        hit_id = hit.get("id", "")
    else:
        entity = getattr(hit, "entity", None) or {}
        score = getattr(hit, "score", getattr(hit, "distance", 0.0))
        hit_id = getattr(hit, "id", "")

    chunk_id = entity.get("chunk_id") or hit_id or ""
    return {
        "rank": rank,
        "initial_rank": rank,
        "chunk_id": str(chunk_id),
        "doc_id": str(entity.get("doc_id", "")),
        "doc_name": str(entity.get("doc_name", "")),
        "source_id": str(entity.get("source_id") or entity.get("doc_name", "")),
        "chunk_text": str(entity.get("chunk_text", "")),
        "score": float(score) if score is not None else 0.0,
        "cross_encoder_score": None,
    }


def _format_hit_list(raw_results: Sequence[Sequence[Any]]) -> List[Dict[str, Any]]:
    """Convert raw Milvus batch response (single query) into ranked candidate dicts."""
    if not raw_results or not raw_results[0]:
        return []
    return [_extract_hit_fields(hit, idx) for idx, hit in enumerate(raw_results[0], 1)]


def load_frozen_queries(queries_path: Path) -> List[Dict[str, Any]]:
    """Load frozen queries JSON supporting both list and dict{'queries': [...]} formats."""
    with open(queries_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    items = payload["queries"] if isinstance(payload, dict) and "queries" in payload else payload
    normalized: List[Dict[str, Any]] = []
    for idx, item in enumerate(items, 1):
        query_num = str(item.get("query_num") or item.get("id") or idx)
        query_text = str(item.get("query") or item.get("query_text") or "").strip()
        if not query_text:
            continue
        normalized.append({
            "query_num": query_num,
            "query": query_text,
            "query_type": str(item.get("query_type", "general")),
            "required_sources": list(item.get("required_sources", [])),
        })
    return normalized


class RetrievalRunner:
    """Executes all 5 retrieval configurations with controlled candidate depth."""

    def __init__(
        self,
        candidate_depth: int = 50,
        final_top_k: int = 10,
        rrf_k: int = 60,
        embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
        cross_encoder_name: str = DEFAULT_CROSS_ENCODER,
        load_reranker: bool = True,
    ) -> None:
        if final_top_k > candidate_depth:
            raise ValueError(
                f"final_top_k ({final_top_k}) cannot exceed candidate_depth ({candidate_depth})"
            )
        self.candidate_depth = candidate_depth
        self.final_top_k = final_top_k
        self.rrf_k = rrf_k
        self.embedding_model_name = embedding_model_name
        self.cross_encoder_name = cross_encoder_name

        from .config import COLLECTION_NAME, client

        self._client = client
        self._collection_name = COLLECTION_NAME

        if not self._client.has_collection(self._collection_name):
            raise RuntimeError(f"Milvus collection '{self._collection_name}' not found!")
        self._client.load_collection(self._collection_name)
        logger.info(f"Loaded Milvus collection '{self._collection_name}'")

        logger.info(f"Loading embedding model: {embedding_model_name}")
        self.embedding_model = SentenceTransformer(embedding_model_name, device="cpu")
        self.embedding_model.eval()

        self.cross_encoder: Optional[CrossEncoder] = None
        if load_reranker:
            logger.info(f"Loading cross-encoder: {cross_encoder_name}")
            self.cross_encoder = CrossEncoder(cross_encoder_name, device="cpu")

    def encode_queries(self, queries: List[Dict[str, Any]]) -> np.ndarray:
        """Encode all query strings once so Dense and Hybrid share identical query vectors."""
        texts = [q["query"] for q in queries]
        with torch.no_grad():
            vectors = self.embedding_model.encode(
                texts,
                batch_size=min(max(len(texts), 1), 32),
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
        return vectors

    def search_bm25(self, query_text: str) -> List[Dict[str, Any]]:
        """First-stage BM25 sparse search up to candidate_depth."""
        raw = self._client.search(
            collection_name=self._collection_name,
            data=[query_text],
            anns_field="sparse_vector",
            search_params=SPARSE_SEARCH_PARAMS,
            limit=self.candidate_depth,
            output_fields=OUTPUT_FIELDS,
        )
        return _format_hit_list(raw)

    def search_dense(self, dense_vec: np.ndarray) -> List[Dict[str, Any]]:
        """First-stage dense cosine search up to candidate_depth."""
        raw = self._client.search(
            collection_name=self._collection_name,
            data=[dense_vec.tolist()],
            anns_field="dense_vector",
            search_params=DENSE_SEARCH_PARAMS,
            limit=self.candidate_depth,
            output_fields=OUTPUT_FIELDS,
        )
        return _format_hit_list(raw)

    def search_hybrid(self, query_text: str, dense_vec: np.ndarray) -> List[Dict[str, Any]]:
        """First-stage hybrid search (BM25 + Dense + RRF) up to candidate_depth."""
        sparse_req = AnnSearchRequest(
            data=[query_text],
            anns_field="sparse_vector",
            param=SPARSE_SEARCH_PARAMS,
            limit=self.candidate_depth,
        )
        dense_req = AnnSearchRequest(
            data=[dense_vec.tolist()],
            anns_field="dense_vector",
            param=DENSE_SEARCH_PARAMS,
            limit=self.candidate_depth,
        )
        raw = self._client.hybrid_search(
            collection_name=self._collection_name,
            reqs=[sparse_req, dense_req],
            ranker=RRFRanker(k=self.rrf_k),
            limit=self.candidate_depth,
            output_fields=OUTPUT_FIELDS,
        )
        return _format_hit_list(raw)

    def rerank_candidates(
        self,
        query_text: str,
        candidates: List[Dict[str, Any]],
        batch_size: int = 32,
    ) -> List[Dict[str, Any]]:
        """Rerank a first-stage candidate pool with CrossEncoder without altering the pool size."""
        if not candidates:
            return []
        if self.cross_encoder is None:
            raise RuntimeError("Cross-encoder was not loaded")

        pairs = [[query_text, c["chunk_text"]] for c in candidates]
        with torch.no_grad():
            scores = self.cross_encoder.predict(
                pairs,
                batch_size=batch_size,
                show_progress_bar=False,
            )

        reranked = []
        for cand, ce_score in zip(candidates, scores):
            item = dict(cand)
            item["cross_encoder_score"] = float(ce_score)
            reranked.append(item)

        reranked.sort(key=lambda x: x["cross_encoder_score"], reverse=True)
        for new_rank, item in enumerate(reranked, 1):
            item["rank"] = new_rank
        return reranked

    def run_all(
        self,
        queries: List[Dict[str, Any]],
        selected_configs: Sequence[str] = ALL_CONFIGS,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Run selected configurations for all queries, reusing Stage-1 pools for rerankers."""
        config_set = set(selected_configs)
        need_dense = bool(config_set & {"dense", "dense_rerank", "hybrid", "hybrid_rerank"})
        dense_vectors = self.encode_queries(queries) if need_dense else None

        outputs: Dict[str, List[Dict[str, Any]]] = {cfg: [] for cfg in selected_configs}

        for idx, q in enumerate(queries):
            q_num = q["query_num"]
            q_text = q["query"]
            logger.info(f"[{idx + 1}/{len(queries)}] Query {q_num}: {q_text}")

            dense_vec = dense_vectors[idx] if dense_vectors is not None else None

            if "bm25" in config_set:
                bm25_pool = self.search_bm25(q_text)
                outputs["bm25"].append(self._package_query_result(q, bm25_pool))

            dense_pool: Optional[List[Dict[str, Any]]] = None
            if config_set & {"dense", "dense_rerank"}:
                assert dense_vec is not None
                dense_pool = self.search_dense(dense_vec)
                if "dense" in config_set:
                    outputs["dense"].append(self._package_query_result(q, dense_pool))
                if "dense_rerank" in config_set:
                    dense_reranked = self.rerank_candidates(q_text, dense_pool)
                    outputs["dense_rerank"].append(self._package_query_result(q, dense_reranked))

            hybrid_pool: Optional[List[Dict[str, Any]]] = None
            if config_set & {"hybrid", "hybrid_rerank"}:
                assert dense_vec is not None
                hybrid_pool = self.search_hybrid(q_text, dense_vec)
                if "hybrid" in config_set:
                    outputs["hybrid"].append(self._package_query_result(q, hybrid_pool))
                if "hybrid_rerank" in config_set:
                    hybrid_reranked = self.rerank_candidates(q_text, hybrid_pool)
                    outputs["hybrid_rerank"].append(self._package_query_result(q, hybrid_reranked))

        return outputs

    def _package_query_result(
        self,
        query_meta: Dict[str, Any],
        candidates: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        return {
            "query_num": query_meta["query_num"],
            "query": query_meta["query"],
            "query_type": query_meta["query_type"],
            "required_sources": query_meta["required_sources"],
            "top_k": candidates[: self.final_top_k],
            "candidates": candidates,
        }


def save_run_outputs(
    outputs: Dict[str, List[Dict[str, Any]]],
    output_dir: Path,
    candidate_depth: int,
    final_top_k: int,
    rrf_k: int,
    embedding_model: str,
    cross_encoder_model: str,
    collection_name: str = "",
) -> None:
    """Save one JSON file per retrieval configuration."""
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).isoformat()

    for cfg_name, results in outputs.items():
        payload = {
            "metadata": {
                "config": cfg_name,
                "collection": collection_name,
                "candidate_depth": candidate_depth,
                "final_top_k": final_top_k,
                "rrf_k": rrf_k if "hybrid" in cfg_name else None,
                "embedding_model": embedding_model if cfg_name != "bm25" else None,
                "cross_encoder_model": cross_encoder_model if "rerank" in cfg_name else None,
                "total_queries": len(results),
                "generated_at": timestamp,
            },
            "results": results,
        }
        out_path = output_dir / f"{cfg_name}_results.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        logger.info(f"Saved {cfg_name} results -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run BM25, Dense, Hybrid, Dense+ReRank, and Hybrid+ReRank at equal depth."
    )
    parser.add_argument(
        "--queries",
        type=Path,
        default=Path("evaluation/queries/frozen_queries.json"),
        help="Path to frozen queries JSON file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evaluation/runs"),
        help="Directory to write <config>_results.json files.",
    )
    parser.add_argument(
        "--candidate-depth",
        type=int,
        default=50,
        help="Shared first-stage candidate depth for all configurations.",
    )
    parser.add_argument(
        "--final-top-k",
        type=int,
        default=10,
        help="Shared final cut-off depth (must be >= 10 for @1, @3, @5, @10).",
    )
    parser.add_argument(
        "--rrf-k",
        type=int,
        default=60,
        help="RRFRanker k parameter for hybrid configurations.",
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        choices=ALL_CONFIGS,
        default=list(ALL_CONFIGS),
        help="Subset of configurations to run (defaults to all 5).",
    )
    args = parser.parse_args()

    queries = load_frozen_queries(args.queries)
    if not queries:
        raise RuntimeError(f"No queries found in {args.queries}")

    need_reranker = any("rerank" in c for c in args.configs)
    runner = RetrievalRunner(
        candidate_depth=args.candidate_depth,
        final_top_k=args.final_top_k,
        rrf_k=args.rrf_k,
        load_reranker=need_reranker,
    )
    outputs = runner.run_all(queries, selected_configs=args.configs)
    save_run_outputs(
        outputs=outputs,
        output_dir=args.output_dir,
        candidate_depth=args.candidate_depth,
        final_top_k=args.final_top_k,
        rrf_k=args.rrf_k,
        embedding_model=runner.embedding_model_name,
        cross_encoder_model=runner.cross_encoder_name,
        collection_name=runner._collection_name,
    )


if __name__ == "__main__":
    main()
