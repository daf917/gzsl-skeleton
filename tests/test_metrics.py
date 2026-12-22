import io
import json
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import torch

from scripts import test as evaluation
from utils.metrics import GZSLEvaluator


class EvaluationTests(unittest.TestCase):
    def test_scores_are_not_adjusted_using_test_labels(self):
        model = Mock()
        scores = torch.tensor([[0.85, 0.15], [0.52, 0.48]])
        model.predict.return_value = scores
        batch = torch.ones(2, 3)
        anchors = torch.eye(2)
        evaluator = GZSLEvaluator([0], [1])
        with redirect_stdout(io.StringIO()):
            result = evaluation.test(
                model, [(batch, torch.tensor([0, 1]))], evaluator, "cpu", anchors
            )
        model.predict.assert_called_once_with(batch, anchors, None)
        self.assertEqual(result, {"Acc_s": 100.0, "Acc_u": 0.0, "HM": 0.0})
        self.assertFalse(hasattr(evaluator, "find_optimal_gamma"))

    def test_cli_excludes_test_label_sweep(self):
        options = subprocess.check_output(
            [sys.executable, "-B", evaluation.__file__, "--help"], text=True
        )
        self.assertNotIn("--diagnostic-gamma-sweep", options)

    def test_three_split_report(self):
        splits = [
            {"split_index": i, "Acc_s": seen, "Acc_u": unseen}
            for i, (seen, unseen) in enumerate([(70, 30), (80, 40), (90, 50)], 1)
        ]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "splits.json"
            path.write_text(json.dumps({
                "dataset": "ntu60", "protocol": "random", "splits": splits
            }), encoding="utf-8")
            output = subprocess.check_output(
                [sys.executable, "-B", evaluation.__file__, "--aggregate-split-results", path],
                text=True,
            )
        self.assertIn("Acc_s: 80.0%", output)
        self.assertIn("Acc_u: 40.0%", output)
        self.assertIn("HM: 53.3%", output)
