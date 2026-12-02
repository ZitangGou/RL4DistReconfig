import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from Eval import eval_xml_lora as evaluation
from RL.verl.verl_reward import compute_score_full_xml_uniform
from utils import metrics_utils as metrics


PROMPT = "Busses=3 Lines=[(1,2),(2,3),(1,3)] Open Lines=[(1,3)]"
LOSS = "<system_loss>0.02</system_loss>"
ANSWER = (
    "<answer><open_lines>[(1,2)]</open_lines>"
    "<node_voltages>[1,1,1]</node_voltages>" + LOSS + "</answer>"
)
INVALID_EDGE = ANSWER.replace("(1,2)", "(1,4)")
MISSING_LOSS = ANSWER.replace(LOSS, "")


class TestEI2Smoke(unittest.TestCase):
    def test_full_xml_and_graph_inputs(self):
        self.assertIs(evaluation.parse_available_lines, metrics.parse_available_lines)
        self.assertEqual(metrics.parse_open_lines(PROMPT), [(1, 3)])
        predicted = metrics.parse_open_lines_full_xml(INVALID_EDGE)
        self.assertEqual(predicted, [(1, 4)])
        penalties = metrics.graph_penalties_from_open_lines(PROMPT, predicted)
        self.assertGreater(penalties["invalid_edges"], 0)
        self.assertEqual(metrics.parse_open_lines_full_xml(MISSING_LOSS), [])

    def test_uniform_reward(self):
        extra = {"raw_prompt": PROMPT}
        with patch.dict(os.environ, {"REWARD_NORMALIZE_PENALTIES": "false"}):
            raw_score = compute_score_full_xml_uniform("", INVALID_EDGE, ANSWER, extra)
        with patch.dict(os.environ, {"REWARD_NORMALIZE_PENALTIES": "true"}):
            norm_score = compute_score_full_xml_uniform("", INVALID_EDGE, ANSWER, extra)
        self.assertLess(raw_score, 0)
        self.assertLess(norm_score, 0)
        self.assertGreater(norm_score, raw_score)
        self.assertGreater(compute_score_full_xml_uniform("", ANSWER, ANSWER, extra), 0)

    def test_evaluation_counts(self):
        samples = [{"prompt": PROMPT, "output": ANSWER} for _ in range(2)]
        backend = Mock()
        backend.LLM.return_value.generate.return_value = [
            SimpleNamespace(outputs=[SimpleNamespace(text=text)]) for text in (ANSWER, MISSING_LOSS)
        ]
        modules = {"vllm": backend, "vllm.lora": Mock(), "vllm.lora.request": Mock()}
        with tempfile.TemporaryDirectory() as directory:
            argv = ["eval", "--base_model", "stub", "--data_path", "stub.csv",
                    "--output_dir", directory, "--output_xml_format", "full_xml"]
            with patch.dict(sys.modules, modules), patch.object(sys, "argv", argv), patch.object(
                evaluation, "prepare_train_data", return_value=([], [], samples)
            ):
                self.assertEqual(evaluation.main(), 0)
            report = (Path(directory) / "adapter_metrics.txt").read_text()
        fields = dict(line.strip().split(": ", 1) for line in report.splitlines() if ": " in line)
        self.assertEqual(fields["Total samples"], "2")
        self.assertEqual(fields["Proper XML"], "1")
        self.assertEqual(fields["Improper (XML parse failed)"], "1")
        self.assertEqual(fields["Valid"], "1  (100.0% of proper)")
        self.assertEqual(fields["Exact match (all proper)"], "1 / 1  (100.0%)")
        self.assertEqual(fields["Mean IoU (all proper)"], "1.0000")
