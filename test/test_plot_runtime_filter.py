"""Regression checks for plotting experiments while another depth is running."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd


path = Path(__file__).resolve().parents[1] / "examples/plot_binary_classification_results.py"
spec = importlib.util.spec_from_file_location("classification_plots", path)
plots = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plots)


def summary(depth, valid):
    return {
        "objective": "mcc", "max_depth": depth, "dataset": "yeast", "valid": valid,
        **{f"{metric}_mean": 0.5 if valid else float("nan") for metric in plots.METRICS},
    }


class RunningExperimentPlotTest(unittest.TestCase):
    def test_available_plots_completed_depth_and_keeps_unfinished_coverage(self):
        frame = pd.DataFrame([summary(3, True), summary(4, False)])
        aggregate, coverage = plots.aggregate_results(frame, "available")
        self.assertEqual(aggregate.max_depth.tolist(), [3])
        self.assertEqual(aggregate.n_datasets.tolist(), [1])
        self.assertEqual(aggregate.mcc_mean.tolist(), [0.5])
        unfinished = coverage[coverage.max_depth == 4]
        self.assertEqual(len(unfinished), 1)
        self.assertFalse(unfinished.included.any())
        self.assertEqual(unfinished.reason.tolist(), ["incomplete/invalid result"])

    def test_common_still_requires_results_shared_by_every_configuration(self):
        frame = pd.DataFrame([summary(3, True), summary(4, False)])
        with self.assertRaisesRegex(ValueError, "No complete datasets are shared"):
            plots.aggregate_results(frame, "common")

    def test_available_with_only_unfinished_results_reports_no_complete_results(self):
        with self.assertRaisesRegex(ValueError, "No complete results"):
            plots.aggregate_results(pd.DataFrame([summary(4, False)]), "available")

    def test_empty_selection_reports_no_results(self):
        frame = pd.DataFrame([summary(3, True)]).iloc[:0]
        with self.assertRaisesRegex(ValueError, "No results for the selected configurations"):
            plots.aggregate_results(frame, "available")


class RuntimeFilterTest(unittest.TestCase):
    def test_excludes_only_runtime_and_keeps_equal_dataset_weights(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            trial_rows, fold_rows, summaries = [], [], []
            for dataset, runtime in [("yeast", 20.0), ("vote", 100.0)]:
                rows = []
                for seed in range(11, 16):
                    interruption = 120 if dataset == "yeast" and seed == 11 else 0
                    row = {"dataset": dataset, "seed": seed, "status": "ok",
                           **{metric: 0.5 for metric in plots.METRICS},
                           "training_runtime_s": runtime + interruption,
                           "refit_runtime_s": 2, "solver_refit_runtime_s": 1}
                    rows.append(row)
                    fold_rows.append({"dataset": dataset, "seed": seed, "status": "ok",
                                      "fit_runtime_s": runtime - 3 + interruption,
                                      "solver_fit_runtime_s": runtime - 5})
                trial_rows.extend(rows)
                record = summary(3, True)
                record.update(dataset=dataset, training_runtime_s_mean=np.mean(
                    [row["training_runtime_s"] for row in rows]),
                    source=str(root / "summary_mcc.csv"))
                summaries.append(record)
            trial_path = root / "trials_mcc.csv"
            cv_path = root / "cv_results_mcc.csv"
            pd.DataFrame(trial_rows).to_csv(trial_path, index=False)
            pd.DataFrame(fold_rows).to_csv(cv_path, index=False)
            original_bytes = [trial_path.read_bytes(), cv_path.read_bytes()]
            frame = pd.DataFrame(summaries)
            aggregate, coverage = plots.aggregate_results(frame, "available")
            original, original_seeds, _ = plots.add_seed_statistics(aggregate, coverage, frame)
            filtered, seeds, audit = plots.add_seed_statistics(aggregate, coverage, frame, 60)
            self.assertEqual(filtered.training_runtime_s_mean.iloc[0], 60)
            self.assertEqual(original.training_runtime_s_mean.iloc[0], 72)
            self.assertEqual(filtered.n_runtime_trials.iloc[0], 9)
            self.assertEqual(filtered.n_runtime_datasets.iloc[0], 2)
            self.assertEqual(seeds.n_runtime_datasets.tolist(), [1, 2, 2, 2, 2])
            excluded = audit[~audit.runtime_included]
            self.assertEqual(excluded[["dataset", "seed"]].values.tolist(), [["yeast", 11]])
            for metric in ("accuracy", "f1", "mcc"):
                for suffix in ("mean", "seed_std", "dataset_std"):
                    column = f"{metric}_{suffix}"
                    pd.testing.assert_series_equal(original[column], filtered[column])
                pd.testing.assert_series_equal(original_seeds[metric], seeds[metric])
            self.assertEqual(original_bytes, [trial_path.read_bytes(), cv_path.read_bytes()])

    def test_detects_refit_and_between_fit_interruptions(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "trials_mcc.csv"
            trials = pd.DataFrame([
                {"dataset": "yeast", "seed": 11, "training_runtime_s": 200,
                 "refit_runtime_s": 150, "solver_refit_runtime_s": 1},
                {"dataset": "yeast", "seed": 12, "training_runtime_s": 200,
                 "refit_runtime_s": 2, "solver_refit_runtime_s": 1},
            ])
            pd.DataFrame([{"dataset": "yeast", "seed": seed, "status": "ok",
                           "fit_runtime_s": 10, "solver_fit_runtime_s": 8}
                          for seed in (11, 12)]).to_csv(source.with_name("cv_results_mcc.csv"), index=False)
            audit = plots.audit_trial_runtimes(trials, source, 60)
            self.assertFalse(audit.runtime_included.any())
            self.assertIn("refit_overhead_s", audit.reason.iloc[0])
            self.assertIn("outside_fits_s", audit.reason.iloc[1])

    def test_legacy_timings_remain_included_without_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "trials_mcc.csv"
            trials = pd.DataFrame([{"dataset": "yeast", "seed": 11, "training_runtime_s": 1000}])
            audit = plots.audit_trial_runtimes(trials, source, 60)
            self.assertTrue(audit.runtime_included.all())
            self.assertEqual(audit.reason.iloc[0], "insufficient timing evidence")

    def test_plot_with_no_retained_runtime_does_not_hide_prediction_graphs(self):
        row = {"objective": "mcc", "max_depth": 3}
        for metric in plots.METRICS:
            row[f"{metric}_mean"] = np.nan if metric == "training_runtime_s" else 0.5
            row[f"{metric}_seed_std"] = np.nan if metric == "training_runtime_s" else 0.1
        with tempfile.TemporaryDirectory() as temporary:
            plots.plot_results(pd.DataFrame([row]), Path(temporary), runtime_filtered=True)
            for metric in plots.METRICS:
                self.assertTrue((Path(temporary) / f"{metric}.png").exists())


if __name__ == "__main__":
    unittest.main()
