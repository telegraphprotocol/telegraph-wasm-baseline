"""Participant regressions: context/rank bounds and real PEFT-to-package conversion."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file, load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from float_runtime.train_adapter import TrainError, build_argparser, resolve_hyperparams


class ParticipantWorkflow(unittest.TestCase):
    def test_training_refuses_unsupported_context_and_rank(self):
        for flag, value in (("--max-length", "513"), ("--max-length", "0"), ("--lora-rank", "17")):
            args = build_argparser().parse_args(["--intent", "CODE_REVIEW", "--data", "unused.jsonl", flag, value])
            with self.assertRaises(TrainError):
                resolve_hyperparams(args)

    def test_export_round_trip_and_unsupported_trained_weights(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            manifest = ROOT / "float_runtime/testdata/tiny_foundation.json"
            (d / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 2, "lora_alpha": 4}))
            tensors = {}
            for layer in range(24):
                prefix = f"base_model.model.deberta.encoder.layer.{layer}.attention.self.query_proj"
                tensors[prefix + ".lora_A.weight"] = np.arange(2048, dtype=np.float32).reshape(2, 1024) / 1000
                tensors[prefix + ".lora_B.weight"] = np.zeros((1024, 2), dtype=np.float32)
            tensors["base_model.model.classifier.modules_to_save.default.weight"] = np.ones((2, 1024), dtype=np.float32)
            tensors["base_model.model.classifier.modules_to_save.default.bias"] = np.zeros(2, dtype=np.float32)
            save_file(tensors, str(d / "adapter_model.safetensors"))
            out = d / "CODE_REVIEW.safetensors"
            command = [sys.executable, str(ROOT / "tools/minicheck/export_adapter.py"), "--peft", td,
                       "--manifest", str(manifest), "--class", "judgment", "--intent", "CODE_REVIEW", "--out", str(out)]
            subprocess.run(command, check=True, capture_output=True)
            result = load_file(str(out))
            np.testing.assert_array_equal(result["lora.0.attn.query.A"], tensors["base_model.model.deberta.encoder.layer.0.attention.self.query_proj.lora_A.weight"].T)
            self.assertEqual(result["head.weight"].shape, (1024, 2))
            second = subprocess.run(command + ["--max-tokens", "513"], capture_output=True, text=True)
            self.assertNotEqual(second.returncode, 0)
            self.assertIn("512", second.stderr)
            tensors["base_model.model.pooler.dense.weight"] = np.ones((1, 1), dtype=np.float32)
            save_file(tensors, str(d / "adapter_model.safetensors"))
            invalid = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(invalid.returncode, 0)
            self.assertIn("cannot be carried", invalid.stderr)


if __name__ == "__main__":
    unittest.main()
