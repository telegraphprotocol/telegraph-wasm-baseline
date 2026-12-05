"""The trainer shows the judge what the node shows it: the question, the reference answer and the answer."""
import contextlib
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from float_runtime import train_adapter as ta  # noqa: E402


def write_jsonl(rows):
    f = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8")
    for r in rows:
        f.write(json.dumps(r) + "\n")
    f.close()
    return f.name


class RenderMatchesTheNode(unittest.TestCase):
    """float_runtime/testdata/render_vectors.json was produced by running the node's own
    RenderForJudgmentWithRef (Telegraph pkg/wasm/tokenizer/render.go) on these inputs."""

    def test_every_node_vector(self):
        vectors = json.loads((ROOT / "float_runtime/testdata/render_vectors.json").read_text(encoding="utf-8"))["cases"]
        self.assertGreaterEqual(len(vectors), 15)
        for v in vectors:
            with self.subTest(v["name"]):
                self.assertEqual(ta.render_with_ref(v["prompt"], v["reference"], v["answer"]), v["expected"])

    def test_two_part_input_is_unchanged(self):
        self.assertEqual(ta.render("Q", "A"), "### Task:\nQ\n\n### Answer:\nA")


class ReadingRows(unittest.TestCase):
    ROWS = [
        {"prompt": "p1", "truth": "the reference", "chosen": "good", "rejected": "bad"},
        {"prompt": "p2", "reference": "the alias works", "chosen": "good", "rejected": "bad"},
        {"prompt": "p3", "chosen": "good", "rejected": "bad"},
        {"prompt": "p4", "truth": "   ", "chosen": "good", "rejected": "bad"},
        {"prompt": "p5", "truth": "x", "chosen": "good", "rejected": "bad", "label_kind": "ground_truth"},
    ]

    def test_rows_without_a_truth_are_skipped_and_counted(self):
        path = write_jsonl(self.ROWS)
        with self.assertLogs("train_adapter", level="WARNING") as logs:
            pairs = ta.read_pairs_jsonl(path)
        self.assertEqual([p["prompt"] for p in pairs], ["p1", "p2"])
        self.assertEqual(pairs[0]["reference"], "the reference")
        self.assertEqual(pairs[1]["reference"], "the alias works")
        text = "\n".join(logs.output)
        self.assertIn("skipped 2 rows (missing truth", text)
        self.assertIn("every row now needs a reference answer", text)

    def test_allow_no_reference_keeps_them_with_an_empty_reference(self):
        path = write_jsonl(self.ROWS)
        pairs = ta.read_pairs_jsonl(path, allow_no_reference=True)
        self.assertEqual([p["prompt"] for p in pairs], ["p1", "p2", "p3", "p4"])
        self.assertEqual(pairs[2]["reference"], "")
        self.assertEqual(pairs[3]["reference"], "")

    def test_no_usable_row_is_a_clear_error(self):
        path = write_jsonl([{"prompt": "p", "chosen": "good", "rejected": "bad"}])
        err = io.StringIO()
        with self.assertLogs("train_adapter", level="ERROR") as logs, contextlib.redirect_stdout(err):
            code = ta.main(["--intent", "CODE_REVIEW", "--data", path, "--check-data"])
        self.assertEqual(code, 2)
        self.assertIn("without a `truth`", "\n".join(logs.output))

    def test_flags_exist(self):
        args = ta.build_argparser().parse_args(["--intent", "X", "--data", "d.jsonl",
                                                "--allow-no-reference", "--reference-col", "gold"])
        self.assertTrue(args.allow_no_reference)
        self.assertEqual(args.reference_col, "gold")


class TheCollatorUsesTheReference(unittest.TestCase):
    def test_chosen_and_rejected_share_one_reference(self):
        import torch

        seen = []

        def fake_tok(texts, **kw):
            seen.append(list(texts))
            ids = torch.ones((len(texts), 3), dtype=torch.long)
            return {"input_ids": ids, "attention_mask": ids}

        batch = [{"prompt": "Q", "reference": "REF", "chosen": "good", "rejected": "bad", "margin": 0.0},
                 {"prompt": "Q2", "reference": "", "chosen": "g2", "rejected": "b2", "margin": 0.0}]
        ta.PairCollator(fake_tok, 512)(batch)
        chosen, rejected = seen
        self.assertEqual(chosen[0], "### Task:\nQ\n\n### Reference:\nREF\n\n### Answer:\ngood")
        self.assertEqual(rejected[0], "### Task:\nQ\n\n### Reference:\nREF\n\n### Answer:\nbad")
        self.assertEqual(chosen[1], "### Task:\nQ2\n\n### Answer:\ng2")   # no reference: the two-part input


class TruncationReport(unittest.TestCase):
    def test_counts_inputs_longer_than_max_length(self):
        # a fake tokenizer: one token per character
        def tok(texts, **kw):
            return {"input_ids": [[0] * len(t) for t in texts]}
        pairs = [{"prompt": "Q", "reference": "R" * 50, "chosen": "a" * 10, "rejected": "b" * 400}]
        with self.assertLogs("train_adapter", level="WARNING"):
            share = ta.report_truncation(tok, pairs, 300)
        self.assertEqual(share, 0.5)   # the rejected input is cut, the chosen one is not
        self.assertEqual(ta.report_truncation(tok, pairs, 1000), 0.0)


class DatasetGateWarnings(unittest.TestCase):
    def rows(self, copy):
        out = []
        for i in range(60):
            ref = f"topic{i} alpha beta gamma delta epsilon the reference states fact{i}"
            out.append({"prompt": f"question {i}", "reference": ref,
                        "chosen": ref if copy else f"a different wording about topic{i} and fact{i}",
                        "rejected": f"unrelated stuff number {i} zzz{i} qqq{i}", "margin": 0.0})
        return out

    def test_a_copyable_reference_warns_but_does_not_fail(self):
        hp = ta.Hyperparams()
        rep = ta.gate_dataset(self.rows(copy=True), hp)
        text = " ".join(rep["warnings"])
        self.assertIn("identical to the reference", text)
        self.assertIn("word-overlap rule", text)
        self.assertEqual(rep["metrics"]["reference_equals_chosen"], 1.0)
        self.assertEqual(rep["metrics"]["reference_share"], 1.0)
        self.assertNotIn("reference", " ".join(rep["failures"]))   # a warning never becomes a failure
        self.assertIn("  ! ", ta.format_gate(rep))

    def test_pairs_with_no_reference_are_reported(self):
        rows = self.rows(copy=False)
        for r in rows[:10]:
            r["reference"] = ""
        rep = ta.gate_dataset(rows, ta.Hyperparams())
        self.assertEqual(rep["metrics"]["reference_share"], round(50 / 60, 4))
        self.assertIn("10/60 pairs have no reference", " ".join(rep["warnings"]))


class DownloadScript(unittest.TestCase):
    def test_points_at_the_fine_tuned_release_with_its_head_file(self):
        text = (ROOT / "scripts/download-foundation.sh").read_text(encoding="utf-8")
        self.assertIn("TAG=minicheck-deberta-v3-large-512-with-ref-v1-with-training-base\n", text)
        self.assertNotIn("512-v1\n", text)
        self.assertIn("head.safetensors", text)
        self.assertIn("ec915083f2861de46875bfafee1a9c93070d81d71a91cb22689a4adb4705b726", text)
        self.assertFalse(re.search(r"675c4647", text))


class TrainingBase(unittest.TestCase):
    """The trainer starts from the foundation's own weights and refuses anything else."""

    def test_a_missing_base_points_at_the_download(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ta.TrainError) as cm:
                ta.verify_training_base(d)
        self.assertIn("--training-base", str(cm.exception))

    def test_a_different_model_is_refused_by_hash(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ta.TRAINING_BASE_SHA256:
                (Path(d) / name).write_bytes(b"the original MiniCheck, not the foundation")
            with self.assertRaises(ta.TrainError) as cm:
                ta.verify_training_base(d)
        self.assertIn("not the foundation's training base", str(cm.exception))
        self.assertIn("original MiniCheck", str(cm.exception))

    def test_the_pinned_hashes_match_the_download_script(self):
        text = (ROOT / "scripts/download-foundation.sh").read_text(encoding="utf-8")
        for want in ta.TRAINING_BASE_SHA256.values():
            self.assertIn(want, text)

    def test_the_default_base_is_the_downloaded_folder(self):
        args = ta.build_argparser().parse_args(["--intent", "X", "--data", "d.jsonl"])
        self.assertEqual(args.base_model, ta.TRAINING_BASE_DIR)


if __name__ == "__main__":
    unittest.main()
