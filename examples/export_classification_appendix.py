r"""Export the plotted configurations' dataset summaries and final trials to LaTeX.

python examples/export_classification_appendix.py
The output is an appendix fragment for \input, not a standalone document.
Raw experiment CSVs are never modified. Runtime exclusions follow the saved audit.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


METRICS = ("accuracy", "f1", "mcc", "training_runtime_s")
NAMES = {"accuracy": "Accuracy", "f1": "F1", "mcc": "MCC"}
SEEDS = {11, 12, 13, 14, 15}


def escape(value):
    replacements = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%",
                    "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
                    "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(replacements.get(char, char) for char in str(value))


def number(value, digits=4):
    return f"{value:.{digits}f}" if pd.notna(value) and np.isfinite(value) else r"\textemdash"


def mean_std(mean, std, digits=4):
    if pd.isna(mean):
        return r"\textemdash"
    if pd.isna(std):
        return f"${number(mean, digits)}$"
    return f"${number(mean, digits)} \\pm {number(std, digits)}$"


def longtable(headers, rows, alignment, caption, label):
    header = " & ".join(headers) + r" \\"
    count = len(headers)
    lines = [r"\begin{longtable}{@{}" + alignment + r"@{}}",
             r"\caption{" + caption + r"}\label{" + label + r"}\\",
             r"\toprule", header, r"\midrule", r"\endfirsthead",
             rf"\multicolumn{{{count}}}{{c}}{{\tablename~\thetable\ (continued)}} \\",
             r"\toprule", header, r"\midrule", r"\endhead", r"\midrule",
             rf"\multicolumn{{{count}}}{{r}}{{Continued on next page}} \\",
             r"\endfoot", r"\bottomrule", r"\endlastfoot"]
    lines.extend(" & ".join(row) + r" \\" for row in rows)
    lines.append(r"\end{longtable}")
    return "\n".join(lines)


def load_results(root, graphs):
    aggregate = pd.read_csv(graphs / "configuration_averages.csv")
    metadata = json.loads((graphs / "plot_config.json").read_text(encoding="utf-8"))
    cohort = set(metadata["dataset_cohort"])
    audit = pd.read_csv(graphs / "runtime_audit.csv")
    audit["runtime_included"] = audit.runtime_included.astype(str).str.lower().eq("true")
    keys = ["objective", "max_depth", "dataset", "seed"]
    if audit.duplicated(keys).any() or aggregate.duplicated(["objective", "max_depth"]).any():
        raise ValueError("Duplicate configurations or runtime audit entries")
    summaries, trial_frames, configurations, sources = [], [], [], []
    for config in aggregate.itertuples(index=False):
        objective, depth = config.objective, int(config.max_depth)
        directory = root / f"depth{depth}"
        source = directory / f"trials_{objective}.csv"
        summary_path = directory / f"summary_{objective}.csv"
        trials = pd.read_csv(source)
        trials = trials[trials.dataset.isin(cohort)].copy()
        summary = pd.read_csv(summary_path).set_index("dataset")
        if set(trials.dataset) != cohort or trials.duplicated(["dataset", "seed"]).any():
            raise ValueError(f"Missing datasets or duplicate trials in {source}")
        for dataset, group in trials.groupby("dataset"):
            if len(group) != 5 or set(group.seed) != SEEDS or not group.status.eq("ok").all():
                raise ValueError(f"Need five successful seeds for {dataset} in {source}")
            for metric in METRICS:
                if not np.isfinite(group[metric]).all():
                    raise ValueError(f"Invalid {metric} in {source}")
                np.testing.assert_allclose(group[metric].mean(), summary.loc[dataset, f"{metric}_mean"],
                                           rtol=1e-9, atol=1e-10)
                np.testing.assert_allclose(group[metric].std(ddof=1), summary.loc[dataset, f"{metric}_std"],
                                           rtol=1e-9, atol=1e-10)
        trials["objective"], trials["max_depth"] = objective, depth
        flags = audit[(audit.objective == objective) & (audit.max_depth == depth)]
        trials = trials.merge(flags[keys + ["runtime_included", "reason"]], on=keys,
                              how="left", validate="one_to_one")
        if trials.runtime_included.isna().any():
            raise ValueError(f"Missing runtime audit entries for {source}")
        trials["reported_runtime_s"] = trials.training_runtime_s.where(trials.runtime_included)
        for dataset, group in trials.groupby("dataset", sort=True):
            row = {"dataset": dataset, "objective": objective, "max_depth": depth,
                   "n_runtime": int(group.reported_runtime_s.count())}
            for metric in METRICS:
                values = group.reported_runtime_s if metric == "training_runtime_s" else group[metric]
                row[f"{metric}_mean"] = values.mean()
                row[f"{metric}_std"] = values.std(ddof=1)
            summaries.append(row)
        for metric in METRICS:
            values = trials.reported_runtime_s if metric == "training_runtime_s" else trials[metric]
            expected_mean = values.groupby(trials.dataset).mean().mean()
            expected_std = values.groupby(trials.seed).mean().std(ddof=1)
            np.testing.assert_allclose(expected_mean, getattr(config, f"{metric}_mean"), rtol=1e-9, atol=1e-10)
            np.testing.assert_allclose(expected_std, getattr(config, f"{metric}_seed_std"), rtol=1e-9, atol=1e-10)
        trial_frames.append(trials)
        configurations.append(json.loads((directory / f"config_{objective}.json").read_text(encoding="utf-8")))
        sources.extend([source.relative_to(root).as_posix(), summary_path.relative_to(root).as_posix()])
    return aggregate, pd.DataFrame(summaries), pd.concat(trial_frames, ignore_index=True), metadata, configurations, sources


def render(root, graphs):
    aggregate, summaries, trials, metadata, configurations, sources = load_results(root, graphs)
    excluded = trials[~trials.runtime_included].copy()
    threshold = metadata["runtime_filter"]["max_overhead_seconds"]
    if threshold is None:
        raise ValueError("The selected plot export must have an explicit runtime filter")
    lines = [r"% Generated by examples/export_classification_appendix.py; raw CSVs are unchanged.",
             r"% Add to the main document preamble: \usepackage{booktabs,longtable,pdflscape}",
             r"% Include after \appendix with \input{classification_appendix.tex}.",
             "% Sources relative to results/binary_classification:"]
    lines.extend("% " + source for source in sources)
    lines.extend([r"\section{Detailed classification results}\label{app:classification-results}",
                  rf"This appendix reports {len(summaries)} dataset--configuration summaries and "
                  rf"{len(trials)} final trials for {len(metadata['dataset_cohort'])} datasets and "
                  rf"{len(aggregate)} configurations. The seeds are $11,12,13,14,15$.",
                  r"F1 is the binary positive-class F1 score (label $1$), rather than macro-F1.",
                  r"Accuracy and F1 objectives are reported at their tested depths; the accuracy "
                  r"objective uses cost-complexity regularization. Each trial uses a stratified "
                  r"80/20 training/test split, with five-fold training-set cross-validation for "
                  r"tuning. All three objectives select tuning settings by validation MCC.",
                  rf"Training runtime includes tuning and final refitting. A trial runtime is excluded "
                  rf"when its saved audit detects more than {threshold:g} seconds of unaccounted "
                  r"fit/refit overhead or time outside recorded fits. "
                  rf"There are {len(excluded)} excluded trial runtimes; all predictive scores remain included. "
                  r"An em dash with $\dagger$ marks an excluded runtime. Large overhead is evidence "
                  r"of a possible interruption, not proof; interruptions included in both fit and "
                  r"solver timers cannot be reliably identified."])
    version_fields = [("python", "Python"), ("numpy", "NumPy"), ("pandas", "pandas"), ("sklearn", "scikit-learn")]
    versions = []
    for field, label in version_fields:
        values = sorted({str(config[field]) for config in configurations})
        versions.append(escape(label + " " + "/".join(values)))
    lines.extend(["The recorded software versions are " + "; ".join(versions) + ".",
                  r"\subsection{Configuration averages}",
                  r"Each predictive mean gives equal weight to the 14 dataset means. "
                  r"Runtime means give equal weight to dataset means of retained trial runtimes. "
                  r"The reported standard deviations are sample standard deviations across "
                  r"the five seed-level dataset averages; runtime coverage can differ by seed.",
                  r"\begin{landscape}", r"\begingroup\scriptsize",
                  r"\setlength{\tabcolsep}{3pt}", r"\renewcommand{\arraystretch}{1.1}"])
    overall_rows = []
    for row in aggregate.itertuples(index=False):
        overall_rows.append([NAMES[row.objective], str(int(row.max_depth))] + [
            mean_std(getattr(row, f"{metric}_mean"), getattr(row, f"{metric}_seed_std"),
                     2 if metric == "training_runtime_s" else 4) for metric in METRICS] +
            [str(int(row.n_runtime_trials))])
    lines.append(longtable(["Objective", "Depth", "Accuracy", "Binary F1", "MCC", "Training time (s)", r"$n_t$"],
                           overall_rows, "lrccccr", "Configuration averages; $n_t$ is the number of retained trial runtimes.",
                           "tab:appendix-configurations"))
    lines.extend([r"\endgroup\end{landscape}", r"\subsection{Per-dataset results}",
                  r"Predictive entries are means $\pm$ sample standard deviations across the "
                  r"five seeds. Runtime entries use only retained trial timings; $n_t$ gives "
                  r"their count. Predictive metrics always use all five trials.",
                  r"\begin{landscape}\begingroup\scriptsize", r"\setlength{\tabcolsep}{3pt}"])
    rows = []
    for row in summaries.sort_values(["dataset", "objective", "max_depth"]).itertuples(index=False):
        rows.append([escape(row.dataset), NAMES[row.objective], str(row.max_depth)] + [
            mean_std(getattr(row, f"{metric}_mean"), getattr(row, f"{metric}_std"),
                     2 if metric == "training_runtime_s" else 4) for metric in METRICS] + [str(row.n_runtime)])
    lines.append(longtable(["Dataset", "Objective", "Depth", "Accuracy", "Binary F1", "MCC", "Training time (s)", r"$n_t$"],
                           rows, "llrccccr", "Per-dataset performance and filtered training runtimes.", "tab:appendix-datasets"))
    lines.extend([r"\endgroup\end{landscape}", r"\subsection{Individual final trials}",
                  r"Each row reports the final test evaluation for one dataset and seed. "
                  r"$N_{\mathrm{train}}$ and $N_{\mathrm{test}}$ are the split sizes. "
                  r"The tuning column reports the selected cost-complexity penalty $\lambda$ "
                  r"for accuracy, or the selected branching-node cap $B$ for F1 and MCC. "
                  r"These are tuning limits, rather than measured tree sizes. The optimality "
                  r"column records the solver's final-fit status; it is not a guarantee of "
                  r"test-set optimality."])
    for (objective, depth), group in trials.groupby(["objective", "max_depth"], sort=True):
        tuning = r"$\lambda$" if objective == "accuracy" else "$B$"
        rows = []
        for row in group.sort_values(["dataset", "seed"]).itertuples(index=False):
            selected = row.best_cost_complexity if objective == "accuracy" else row.best_max_num_nodes
            setting = f"${selected:g}$" if objective == "accuracy" else str(int(selected))
            runtime = number(row.reported_runtime_s, 2) if row.runtime_included else r"\textemdash$^{\dagger}$"
            optimal = "Yes" if str(row.is_optimal).lower() == "true" else "No"
            rows.append([escape(row.dataset), str(int(row.seed)), str(int(row.n_train)), str(int(row.n_test)),
                         setting, number(row.accuracy), number(row.f1), number(row.mcc), runtime, optimal])
        lines.extend([r"\begin{landscape}\begingroup\scriptsize", r"\setlength{\tabcolsep}{4pt}",
                      longtable(["Dataset", "Seed", r"$N_{\mathrm{train}}$", r"$N_{\mathrm{test}}$", tuning,
                                 "Accuracy", "Binary F1", "MCC", "Training time (s)", "Optimal"],
                                rows, "lrrrrrrrrc", f"Final trials for {NAMES[objective]} optimization at maximum depth {depth}.",
                                f"tab:appendix-trials-{objective}-d{depth}"), r"\endgroup\end{landscape}"])
    lines.extend([r"\subsection{Excluded runtime measurements}",
                  r"The following raw timings are shown for audit only and are excluded "
                  r"from every runtime summary above. Their predictive scores remain included.",
                  r"\begin{landscape}\begingroup\scriptsize", r"\setlength{\tabcolsep}{4pt}"])
    rows = [[escape(row.dataset), NAMES[row.objective], str(row.max_depth), str(int(row.seed)),
             number(row.training_runtime_s, 2)]
            for row in excluded.sort_values(["dataset", "objective", "max_depth", "seed"]).itertuples(index=False)]
    lines.append(longtable(["Dataset", "Objective", "Depth", "Seed", "Excluded raw training time (s)"],
                           rows, "llrrr", "Trial runtimes excluded by the recorded overhead filter.", "tab:appendix-runtime-exclusions"))
    lines.append(r"\endgroup\end{landscape}")
    return "\n\n".join(lines) + "\n", len(summaries), len(trials), len(excluded)


def main():
    root = Path(__file__).resolve().parents[1] / "results/binary_classification"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=root)
    parser.add_argument("--graphs-dir", type=Path, help="Default: <results-dir>/graphs_runtime_filtered")
    parser.add_argument("--output", type=Path, help="Default: <results-dir>/classification_appendix.tex")
    args = parser.parse_args()
    graphs = args.graphs_dir or args.results_dir / "graphs_runtime_filtered"
    output = args.output or args.results_dir / "classification_appendix.tex"
    content, datasets, trials, excluded = render(args.results_dir, graphs)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(content, encoding="utf-8")
    print(f"Saved {datasets} dataset summaries, {trials} final trials, and {excluded} excluded runtime entries to {output}")


if __name__ == "__main__":
    main()
