"""Exercise wrapper messages and failure propagation without loading a model."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/run_reproduction_410m.sh"

class ReproductionWrapperTests(unittest.TestCase):
    def run_wrapper(self, status):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            benchmark = root / "benchmarks/story_comprehension_410m"
            benchmark.mkdir(parents=True)
            (benchmark / "run.py").touch()
            binary = root / "python3"
            binary.write_text('#!/bin/bash\nif [ "$1" = "-c" ]; then exit 0; fi\nexit ' + str(status) + '\n')
            binary.chmod(0o755)
            return subprocess.run(["bash", str(SCRIPT)], cwd=root,
                env={**os.environ, "PATH": str(root) + os.pathsep + os.environ["PATH"]},
                text=True, capture_output=True)

    def test_completion_is_not_an_improvement_claim(self):
        result = self.run_wrapper(0)
        self.assertEqual(result.returncode, 0)
        self.assertIn("results/v1_final/comparison.json", result.stdout)
        self.assertIn("Process completion does not validate", result.stdout)
        self.assertNotIn("successfully reproduced", result.stdout)

    def test_failure_does_not_report_completion(self):
        result = self.run_wrapper(7)
        self.assertEqual(result.returncode, 7)
        self.assertNotIn("Benchmark process completed", result.stdout)
