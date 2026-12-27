"""Keep the adaptive-measurement paper in sync with its simulation records."""
import csv
from importlib.util import find_spec
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

PAPER = Path(__file__).resolve().parents[1] / "paper_adaptive_measurement"


@unittest.skipUnless(find_spec("scipy"), "paper diagnostics need the research extra")
class TestAdaptivePaper(unittest.TestCase):
    def test_selection_and_allocation_bounds(self):
        subprocess.run([sys.executable, "check_bounds.py"], cwd=PAPER, check=True)

    def test_paper_tables(self):
        # The record job includes SciPy. Figure rendering is optional and font-dependent.
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run(
                [sys.executable, "analyze.py", "--tables-only", "--output", directory],
                cwd=PAPER, check=True,
            )
            outputs = Path(directory)
            expected = PAPER / "results"
            self.assertEqual(
                {p.name for p in outputs.iterdir()},
                {p.name for p in expected.iterdir() if p.suffix in {".csv", ".tex"}},
            )
            for path in outputs.iterdir():
                reference = expected / path.name
                with self.subTest(file=path.name):
                    if path.suffix == ".tex":
                        self.assertEqual(path.read_text(), reference.read_text())
                        continue
                    with path.open(newline="") as new, reference.open(newline="") as old:
                        for a, b in zip(csv.reader(new), csv.reader(old), strict=True):
                            for actual, target in zip(a, b, strict=True):
                                if actual != target:
                                    self.assertAlmostEqual(float(actual), float(target), places=10)
