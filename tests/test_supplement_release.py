"""Integrity and statistical checks for the fixed-120 follow-up package."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "supplement" / "terminal_refinement_v13_20261004"


class SupplementReleaseTests(unittest.TestCase):
    def test_recorded_scores_reproduce_saved_statistics(self):
        result = subprocess.run(
            [sys.executable, str(PACKAGE / "recompute_statistics.py")],
            cwd=ROOT,
            text=True,
            capture_output=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["status"], "passed")
        self.assertEqual(
            {name: item["cells_checked"] for name, item in report["datasets"].items()},
            {"shared_assets_v1": 56, "ocr_sensitivity_v2": 32,
             "terminal_refinement_v13": 56},
        )


if __name__ == "__main__":
    unittest.main()
