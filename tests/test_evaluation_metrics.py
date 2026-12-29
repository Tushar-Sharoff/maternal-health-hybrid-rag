import json
import math
import tempfile
import unittest
from pathlib import Path

from project.evaluate_rag import (
    K_VALUES,
    evaluate_all,
    evaluate_config_run,
    f1_from_pr,
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


class TestEvaluationMetrics(unittest.TestCase):
    def test_precision_recall_hit_for_all_k(self):
        retrieved = ["c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8", "c9", "c10"]
        relevant = {"c1", "c4"}

        self.assertAlmostEqual(precision_at_k(retrieved, relevant, 1), 1.0)
        self.assertAlmostEqual(precision_at_k(retrieved, relevant, 3), 1 / 3)
        self.assertAlmostEqual(precision_at_k(retrieved, relevant, 5), 2 / 5)
        self.assertAlmostEqual(precision_at_k(retrieved, relevant, 10), 2 / 10)

        self.assertAlmostEqual(recall_at_k(retrieved, relevant, 1), 0.5)
        self.assertAlmostEqual(recall_at_k(retrieved, relevant, 3), 0.5)
        self.assertAlmostEqual(recall_at_k(retrieved, relevant, 5), 1.0)
        self.assertAlmostEqual(recall_at_k(retrieved, relevant, 10), 1.0)

        for k in K_VALUES:
            self.assertEqual(hit_at_k(retrieved, relevant, k), 1.0)
        self.assertEqual(hit_at_k(["x1", "x2", "c4"], relevant, 2), 0.0)

    def test_ndcg_binary_capped_and_zero_when_no_hits(self):
        retrieved = ["c1", "x1", "x2", "c2", "x3"]
        relevant = {"c1", "c2", "c3", "c4"}

        expected_dcg_5 = (1.0 / math.log2(2)) + (1.0 / math.log2(5))
        expected_idcg_5 = sum(1.0 / math.log2(i + 1) for i in range(1, 5))
        self.assertAlmostEqual(ndcg_at_k(retrieved, relevant, 5), expected_dcg_5 / expected_idcg_5)

        # At k=3 with |R|=4, IDCG must be capped at k=3
        expected_dcg_3 = 1.0 / math.log2(2)
        expected_idcg_3 = sum(1.0 / math.log2(i + 1) for i in range(1, 4))
        self.assertAlmostEqual(ndcg_at_k(retrieved, relevant, 3), expected_dcg_3 / expected_idcg_3)

        # Nothing relevant retrieved -> 0.0
        self.assertEqual(ndcg_at_k(["x1", "x2", "x3"], relevant, 3), 0.0)

    def test_mrr_depths(self):
        pool = [f"x{i}" for i in range(1, 25)] + ["rel_1"]
        rr_10, rank_10 = reciprocal_rank(pool, {"rel_1"}, depth=10)
        rr_50, rank_50 = reciprocal_rank(pool, {"rel_1"}, depth=50)
        self.assertEqual(rr_10, 0.0)
        self.assertIsNone(rank_10)
        self.assertAlmostEqual(rr_50, 1 / 25)
        self.assertEqual(rank_50, 25)

    def test_f1_averaged_per_query_and_excludes_zero_relevant(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            runs_dir = tmp_path / "runs"
            out_dir = tmp_path / "results"
            runs_dir.mkdir()

            gt_path = tmp_path / "ground_truth.json"
            gt_path.write_text(
                json.dumps(
                    {
                        "queries": [
                            {"query_num": "1", "relevant_chunk_ids": ["a1", "a2"]},
                            {"query_num": "2", "relevant_chunk_ids": ["b1"]},
                            {"query_num": "3", "relevant_chunk_ids": []},
                        ]
                    }
                ),
                encoding="utf-8",
            )

            # Q1: hits a1 at rank 1, a2 at rank 2 -> P@1=1, R@1=0.5, F1@1=2/3
            # Q2: misses at top-10, hits b1 at rank 20 -> P@1=0, R@1=0, F1@1=0
            # Q3: |R|=0 -> must be excluded from averages and counted
            run_payload = {
                "metadata": {"config": "bm25", "candidate_depth": 50, "final_top_k": 10},
                "results": [
                    {
                        "query_num": "1",
                        "query": "q1",
                        "query_type": "single",
                        "top_k": [{"chunk_id": "a1"}, {"chunk_id": "a2"}]
                        + [{"chunk_id": f"x{i}"} for i in range(8)],
                        "candidates": [{"chunk_id": "a1"}, {"chunk_id": "a2"}]
                        + [{"chunk_id": f"x{i}"} for i in range(48)],
                    },
                    {
                        "query_num": "2",
                        "query": "q2",
                        "query_type": "cross_type",
                        "top_k": [{"chunk_id": f"y{i}"} for i in range(10)],
                        "candidates": [{"chunk_id": f"y{i}"} for i in range(19)]
                        + [{"chunk_id": "b1"}]
                        + [{"chunk_id": f"y{i}"} for i in range(20, 50)],
                    },
                    {
                        "query_num": "3",
                        "query": "q3",
                        "query_type": "single",
                        "top_k": [{"chunk_id": "z1"}],
                        "candidates": [{"chunk_id": "z1"}],
                    },
                ],
            }
            (runs_dir / "bm25_results.json").write_text(json.dumps(run_payload), encoding="utf-8")

            summary = evaluate_all(
                runs_dir=runs_dir,
                ground_truth_path=gt_path,
                output_dir=out_dir,
                configs=("bm25",),
            )
            bm25_summary = summary["configs"][0]
            self.assertEqual(bm25_summary["evaluated_queries"], 2)
            self.assertEqual(bm25_summary["excluded_zero_relevant_count"], 1)
            self.assertEqual(bm25_summary["excluded_zero_relevant_queries"], ["3"])

            # Verify F1@1 is mean([2/3, 0]) = 1/3, NOT f1(mean_P=0.5, mean_R=0.25) = 1/3 (check @5 instead where they differ!)
            # At k=5: Q1 P@5=0.4, R@5=1.0 -> F1@5 = 0.57142857; Q2 P@5=0, R@5=0 -> mean F1@5 = 0.285714
            # Wait: at k=10: Q1 P@10=0.2, R@10=1.0 -> F1@10 = 1/3; Q2=0 -> mean F1@10 = 1/6
            # Whereas f1(mean_P=0.1, mean_R=0.5) = 0.1 / 0.6 = 1/6! Let's check with non-zero Q2 in separate test:
            expected_f1_1 = (f1_from_pr(1.0, 0.5) + 0.0) / 2.0
            self.assertAlmostEqual(bm25_summary["metrics"]["F1@1"], expected_f1_1)
            self.assertAlmostEqual(bm25_summary["metrics"]["MRR@10"], 0.5)
            self.assertAlmostEqual(bm25_summary["metrics"]["MRR@50"], (1.0 + 1 / 20) / 2.0)

            self.assertTrue((out_dir / "comparison_table.csv").exists())
            self.assertTrue((out_dir / "per_query_metrics.csv").exists())
            self.assertTrue((out_dir / "evaluation_summary.json").exists())

    def test_f1_macro_differs_from_f1_of_means(self):
        # Q1: P@5=0.8, R@5=0.5 -> F1=0.6153846; Q2: P@5=0.2, R@5=1.0 -> F1=0.3333333
        # True macro F1 = 0.474359, whereas f1(mean P=0.5, mean R=0.75) = 0.600
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            run_path = tmp_path / "dense_results.json"
            run_path.write_text(
                json.dumps(
                    {
                        "metadata": {"config": "dense", "candidate_depth": 50, "final_top_k": 10},
                        "results": [
                            {
                                "query_num": "1",
                                "query": "q1",
                                "top_k": [{"chunk_id": f"r{i}"} for i in range(4)]
                                + [{"chunk_id": "x0"}],
                                "candidates": [{"chunk_id": f"r{i}"} for i in range(4)]
                                + [{"chunk_id": "x0"}],
                            },
                            {
                                "query_num": "2",
                                "query": "q2",
                                "top_k": [{"chunk_id": "s0"}]
                                + [{"chunk_id": f"y{i}"} for i in range(4)],
                                "candidates": [{"chunk_id": "s0"}]
                                + [{"chunk_id": f"y{i}"} for i in range(4)],
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            gt = {
                "1": {f"r{i}" for i in range(8)},  # |R|=8, 4 in top-5 -> P@5=0.8, R@5=0.5
                "2": {"s0"},  # |R|=1, 1 in top-5 -> P@5=0.2, R@5=1.0
            }
            summary, _ = evaluate_config_run(run_path, gt)
            expected_macro_f1 = (f1_from_pr(0.8, 0.5) + f1_from_pr(0.2, 1.0)) / 2.0
            self.assertAlmostEqual(summary["metrics"]["F1@5"], expected_macro_f1)
            self.assertNotAlmostEqual(summary["metrics"]["F1@5"], f1_from_pr(0.5, 0.75))


if __name__ == "__main__":
    unittest.main()
