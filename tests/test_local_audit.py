import json
import shutil
import tempfile
import unittest
from pathlib import Path

from local_audit import ROOT, build_report


class AuditTests(unittest.TestCase):
    def test_repository_checks(self):
        report = build_report()
        self.assertTrue(all(report["checks"].values()), report["checks"])
        self.assertEqual(report["metrics"]["pairs"], len(report["pairs"]))
        self.assertEqual(sum(report["by_type"].values()), len(report["pairs"]))

    def test_short_response_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("instruction_dataset.jsonl", "train_dataset.jsonl", "eval_dataset.jsonl",
                         "instruction_dataset_annotated.json", "corpus_stats.json"):
                shutil.copy(ROOT / name, root / name)
            shutil.copytree(ROOT / "domain_corpus", root / "domain_corpus")
            path = root / "instruction_dataset.jsonl"
            lines = path.read_text(encoding="utf-8").splitlines()
            row = json.loads(lines[0])
            row["response"] = "Too short."
            lines[0] = json.dumps(row)
            path.write_text("\n".join(lines), encoding="utf-8")
            checks = build_report(root)["checks"]
            self.assertFalse(checks["Responses at least 30 words"])
            self.assertFalse(checks["Train/eval partition matches dataset"])


if __name__ == "__main__":
    unittest.main()
