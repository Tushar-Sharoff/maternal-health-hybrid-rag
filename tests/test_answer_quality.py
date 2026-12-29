import unittest

from project.evaluate_answer_quality import compute_numerical_accuracy, extract_numbers


class TestAnswerQuality(unittest.TestCase):
    def test_extract_numbers_skips_citations_bullets_and_identifiers(self):
        text = (
            "1. Under COVID-19 guidelines and NFHS-5, coverage was 58.1% in 2019-21 "
            "[4d1f662f-67f1-449c-9650-5f2470bb7d62_chunk_64].\n"
            "2. Oxygen saturation threshold is 94% [Dataset-4_chunk_12]."
        )
        nums = extract_numbers(text, strip_citations=True)
        self.assertEqual(nums, [58.1, 2019.0, 21.0, 94.0])

    def test_numerical_accuracy_to_one_decimal(self):
        chunks = [
            {
                "chunk_id": "doc_chunk_1",
                "chunk_text": "Institutional delivery was 78.94% and MMR was 97 per 100,000 live births.",
            },
            {
                "chunk_id": "doc_chunk_2",
                "chunk_text": "Residual value was -0.44 in rural districts.",
            },
        ]
        answer = (
            "Institutional delivery reached 78.9% and MMR was 97 [doc_chunk_1]. "
            "The residual was -0.4 [doc_chunk_2]."
        )
        total, correct, acc, unmatched = compute_numerical_accuracy(answer, chunks)
        self.assertEqual(total, 3)
        self.assertEqual(correct, 3)
        self.assertAlmostEqual(acc, 1.0)
        self.assertEqual(unmatched, [])

    def test_numerical_accuracy_flags_mismatch(self):
        chunks = [{"chunk_id": "doc_chunk_1", "chunk_text": "Coverage was 62.4%."}]
        answer = "Coverage was 65.1% [doc_chunk_1]."
        total, correct, acc, unmatched = compute_numerical_accuracy(answer, chunks)
        self.assertEqual(total, 1)
        self.assertEqual(correct, 0)
        self.assertAlmostEqual(acc, 0.0)
        self.assertEqual(unmatched, [65.1])

    def test_unit_attached_source_and_index_citation(self):
        chunks = [
            {"chunk_id": "doc_chunk_1", "chunk_text": "Dissolve 75g glucose in 300ml water."},
            {"chunk_id": "doc_chunk_2", "chunk_text": "Other value 99."},
        ]
        answer = "Give 75 g glucose in 300 ml water [1]."
        total, correct, acc, unmatched = compute_numerical_accuracy(answer, chunks)
        self.assertEqual((total, correct, acc, unmatched), (2, 2, 1.0, []))


if __name__ == "__main__":
    unittest.main()
