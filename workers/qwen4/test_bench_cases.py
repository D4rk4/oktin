"""The long-code release check consumes only sandbox results."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import bench_cases


class CodeQuality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [[task, i, answer] for task, i, _, answer in bench_cases.cases()]

    def test_quality_floor(self):
        self.assertEqual(len(self.rows), 400)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "results.jsonl"
            for correct in (319, 320, 400):
                lines = [json.dumps(row if i < correct else row[:2]) for i, row in enumerate(self.rows)]
                path.write_text("\n".join(lines), encoding="utf-8")
                result = subprocess.run([sys.executable, bench_cases.__file__, "--score", str(path)],
                                        check=False, capture_output=True, text=True)
                self.assertEqual(result.returncode, int(correct < 320), result.stderr)
                summary = json.loads(result.stdout)
                self.assertEqual(summary["total"], correct)
                self.assertEqual(summary["passed"], correct >= 320)

    def test_one_result_per_case_in_order(self):
        for rows in (self.rows[:-1], self.rows + self.rows[:1], self.rows[:1] * 400):
            with self.assertRaises(ValueError):
                bench_cases.score(map(json.dumps, rows))

    def test_null_is_a_value_and_bools_are_not_numbers(self):
        rows = self.rows.copy()
        self.assertIsNone(rows[102][2])
        rows[102] = rows[102][:2]
        rows[300] = [*rows[300][:2], list(map(int, rows[300][2]))]
        self.assertEqual(bench_cases.score(map(json.dumps, rows)),
                         {"paint": 100, "deps": 99, "log": 100, "limit": 99})
