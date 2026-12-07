import json
from pathlib import Path
import tempfile
import unittest

from run_cladder import build_input, load_data, metrics, read_predictions

ROW = {"background": "scenario", "given_info": "facts", "question": "question?",
       "mapping_details": "X=a; Y=b", "answer": "SECRET_LABEL", "reasoning": "SECRET_REASONING",
       "gold_graph": "SECRET_GRAPH", "meta": {"rung": 2, "value": "SECRET_META"}}


class BaselineTests(unittest.TestCase):
    def test_dataset_has_900_unique_questions(self):
        rows = load_data(Path(__file__).resolve().parents[1] / "data/cladder_900.json")
        self.assertEqual(len(rows), 900)
        self.assertEqual(len({r["question_id"] for r in rows}), 900)
        self.assertEqual({rung: sum(r["meta"]["rung"] == rung for r in rows)
                          for rung in (1, 2, 3)}, {1: 300, 2: 300, 3: 300})

    def test_input_does_not_include_reference_fields(self):
        for condition in ("explicit", "implicit"):
            text = build_input(ROW, condition)
            self.assertIn("scenario facts question?", text)
            self.assertIn("X=a; Y=b", text)
            self.assertIn("### Mapping Rulebook", text)
            self.assertNotIn("SECRET", text)

    def test_explicit_gives_rung_and_implicit_removes_step_2(self):
        explicit, implicit = build_input(ROW, "explicit"), build_input(ROW, "implicit")
        self.assertTrue(explicit.startswith("Answer the following question"))
        self.assertIn("Step 2) Apply the provided rung information: This is a Intervention", explicit)
        self.assertNotIn("Step 2)", implicit)
        self.assertNotIn("Rung 2", implicit)
        self.assertIn("Step 6)", implicit)

    def test_resume_keeps_complete_records_and_removes_partial_line(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            saved = [{"question_id": 23}, {"question_id": 24}]
            content = "".join(json.dumps(r) + "\n" for r in saved)
            path.write_text(content + '{"question_id":', encoding="utf-8")
            self.assertEqual(read_predictions(path), saved)
            self.assertEqual(path.read_text(), content)

    def test_resume_rejects_duplicate_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            path.write_text('{"question_id":23}\n' * 2)
            with self.assertRaises(ValueError):
                read_predictions(path)

    def test_metrics(self):
        rows = [{"correct": True, "probabilities": {"yes": 0.9}},
                {"correct": False, "probabilities": {"yes": 0.3}}]
        self.assertEqual(metrics(rows)["accuracy"], 0.5)
        self.assertAlmostEqual(metrics(rows)["mean_p_yes"], 0.6)


if __name__ == "__main__":
    unittest.main()
