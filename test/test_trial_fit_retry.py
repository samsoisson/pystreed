"""Retry known reconstruction failures without changing the experiment."""

import argparse
import importlib.util
from pathlib import Path
import pickle
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np


path = Path(__file__).resolve().parents[1] / "examples/binary_classification_trials.py"
spec = importlib.util.spec_from_file_location("classification_trials", path)
trials = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trials)

RECONSTRUCTION_ERROR = "RuntimeError: Tree reconstruction could not match child solutions: feature=119"


class FitRetryTest(unittest.TestCase):
    def exercise(self, error=RECONSTRUCTION_ERROR, cache=False, retry_success=True,
                 objective="mcc", first_code=1):
        with tempfile.TemporaryDirectory() as temporary:
            args = argparse.Namespace(objective=objective, max_depth=4, time_limit=600,
                                      isolate_fits=True, output_dir=Path(temporary))
            if cache:
                args._dataset_cache_override = True
            requests = []
            predictions = np.array([0, 1])

            def worker(command, stdout, stderr):
                with Path(command[-2]).open("rb") as stream:
                    requests.append(pickle.load(stream))
                if len(requests) == 1 or not retry_success:
                    stdout.write(error + "\n")
                    return subprocess.CompletedProcess(command, first_code)
                with Path(command[-1]).open("wb") as stream:
                    pickle.dump((predictions, True, 0.2, 0.01), stream)
                return subprocess.CompletedProcess(command, 0)

            with patch.object(trials.subprocess, "run", side_effect=worker):
                if retry_success and not cache and (error == RECONSTRUCTION_ERROR or objective == "f1"):
                    result = trials.fit_and_predict(args, 13, 10, predictions, predictions,
                                                   predictions, "failed_fold")
                    np.testing.assert_array_equal(result[0], predictions)
                    self.assertEqual(args._last_fit_execution["fit_attempts"], 2)
                    self.assertTrue(args._last_fit_execution["use_dataset_caching"])
                    self.assertEqual(len(requests), 2)
                    original, retried = requests
                    self.assertEqual(retried[0].pop("_dataset_cache_override"), True)
                    self.assertEqual(original[0], retried[0])
                    self.assertEqual(original[1:3], retried[1:3])
                    for first, second in zip(original[3:], retried[3:]):
                        np.testing.assert_array_equal(first, second)
                    log = Path(temporary) / f"fit_logs_{objective}/failed_fold.log"
                    self.assertIn(error, log.read_text())
                else:
                    with self.assertRaisesRegex(RuntimeError, "Native fit worker failed"):
                        trials.fit_and_predict(args, 13, 10, predictions, predictions,
                                               predictions, "failed_fold")
            return len(requests)

    def test_reconstruction_retry_preserves_fit_inputs_and_original_log(self):
        self.assertEqual(self.exercise(), 2)

    def test_unrelated_errors_are_not_retried(self):
        self.assertEqual(self.exercise(error="ValueError: invalid labels"), 1)

    def test_enabled_cache_is_not_retried(self):
        self.assertEqual(self.exercise(cache=True), 1)

    def test_retry_failure_is_reported_after_two_attempts(self):
        self.assertEqual(self.exercise(retry_success=False), 2)

    def test_existing_f1_access_violation_retry(self):
        self.assertEqual(self.exercise(objective="f1", first_code=-1073741819), 2)


if __name__ == "__main__":
    unittest.main()
