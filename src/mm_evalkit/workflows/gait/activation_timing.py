"""Muscle on/off timing of policies against human EMG, per muscle.

The rationale, computation, parameters, and references are in
:mod:`mm_evalkit.stats.activation_timing`. Each unit is the subject-mean
profile of one subject, matched between policy and human. A population-only
dataset scores the policy population profile against every human subject.

Values written to ``activation_timing_metrics.csv``:

* ``duty_cycle_human`` and ``duty_cycle_policy``: percent of the cycle active.
* ``jaccard``: overlap of the policy and the human active phases of the same
  subject (population scope: against every human subject).
* ``jaccard_human_human``: mean overlap of one human subject with every other
  human subject, the between-subject reference band. Pairs in which both
  patterns are inactive throughout are excluded from the mean.

Subject-matched analyses also write ``activation_timing_tests.csv``: a paired
Wilcoxon signed-rank test per muscle of the policy against the human duty
cycle, and of the policy-human against the human-human Jaccard index, with Holm
correction over all tests of one policy.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from mm_evalkit.stats.activation_timing import (
    activation_patterns,
    duty_cycle,
    jaccard,
    pairwise_jaccard,
)
from mm_evalkit.stats.wilcoxon import holm_correction, paired_wilcoxon

from .numerics import finite_mean
from .state import GaitAnalysis, PolicyRun

METRICS_FILE = "activation_timing_metrics.csv"
TESTS_FILE = "activation_timing_tests.csv"
METRIC_FIELDS = ("policy_id", "label", "scope", "metric", "channel", "unit_id", "value")
TEST_FIELDS = (
    "policy_id",
    "label",
    "metric",
    "channel",
    "comparison",
    "n",
    "n_nonzero",
    "median_policy",
    "median_reference",
    "median_diff",
    "W",
    "p",
    "p_holm",
    "effect_size",
    "note",
)


def _row(run: PolicyRun | None, scope: str, metric: str, channel: str, unit_id, value) -> dict:
    return {
        "policy_id": "" if run is None else run.policy.id,
        "label": "Human" if run is None else run.label,
        "scope": scope,
        "metric": metric,
        "channel": channel,
        "unit_id": str(unit_id),
        "value": float(value),
    }


def _policy_profiles(analysis: GaitAnalysis, run: PolicyRun) -> tuple[str, dict]:
    """Subject-mean profiles keyed by subject, or the population profile."""
    per_subject = run.profiles.per_subject_muscle
    if analysis.subject_based and per_subject:
        selected = set(analysis.human.subjects)
        return "subject_matched", {int(s): p for s, p in per_subject.items() if int(s) in selected}
    return "population", {"population": run.profiles.avg_muscle_gaits}


def compute_activation_timing_rows(analysis: GaitAnalysis) -> list[dict]:
    """Duty cycles and Jaccard overlaps of the current selection."""
    muscles = tuple(analysis.channels.muscle_names)
    human = analysis.human
    subjects = [int(s) for s in human.subjects]
    human_patterns = {s: activation_patterns(human.muscle_data[i]) for i, s in enumerate(subjects)}

    rows = []
    for s in subjects:
        for m, muscle in enumerate(muscles):
            rows.append(_row(None, "human", "duty_cycle_human", muscle, s, duty_cycle(human_patterns[s][m])))
    for m, muscle in enumerate(muscles):
        matrix = pairwise_jaccard(np.stack([human_patterns[s][m] for s in subjects]))
        np.fill_diagonal(matrix, np.nan)
        for i, s in enumerate(subjects):
            value = finite_mean(matrix[i])
            rows.append(_row(None, "human_human", "jaccard_human_human", muscle, s, value))

    for run in analysis.policies:
        scope, profiles = _policy_profiles(analysis, run)
        for unit_id, profile in profiles.items():
            patterns = activation_patterns(profile)
            targets = [unit_id] if scope == "subject_matched" else subjects
            for m, muscle in enumerate(muscles):
                rows.append(_row(run, scope, "duty_cycle_policy", muscle, unit_id, duty_cycle(patterns[m])))
                for subject in targets:
                    value = jaccard(patterns[m], human_patterns[subject][m]) if subject in human_patterns else np.nan
                    rows.append(_row(run, scope, "jaccard", muscle, subject, value))
    return rows


def _values(rows, policy_id: str, scope: str, metric: str, channel: str) -> dict[str, float]:
    return {
        row["unit_id"]: row["value"]
        for row in rows
        if row["policy_id"] == policy_id
        and row["scope"] == scope
        and row["metric"] == metric
        and row["channel"] == channel
    }


def compute_activation_timing_tests(analysis: GaitAnalysis, rows: list[dict]) -> list[dict]:
    """Paired Wilcoxon tests per policy and muscle, Holm-corrected per policy."""
    if not analysis.subject_based:
        return []
    comparisons = (
        ("duty_cycle", "duty_cycle_policy", "duty_cycle_human", "human", "policy vs human"),
        ("jaccard", "jaccard", "jaccard_human_human", "human_human", "policy-human vs human-human"),
    )
    tests = []
    for run in analysis.policies:
        if _policy_profiles(analysis, run)[0] != "subject_matched":
            continue
        run_tests = []
        for metric, policy_metric, reference_metric, reference_scope, comparison in comparisons:
            for muscle in analysis.channels.muscle_names:
                policy = _values(rows, run.policy.id, "subject_matched", policy_metric, muscle)
                reference = _values(rows, "", reference_scope, reference_metric, muscle)
                units = sorted(set(policy) & set(reference))
                result = paired_wilcoxon([policy[u] for u in units], [reference[u] for u in units])
                run_tests.append(
                    {
                        "policy_id": run.policy.id,
                        "label": run.label,
                        "metric": metric,
                        "channel": muscle,
                        "comparison": comparison,
                        "n": result["n"],
                        "n_nonzero": result["n_nonzero"],
                        "median_policy": result["median_a"],
                        "median_reference": result["median_b"],
                        "median_diff": result["median_diff"],
                        "W": result["W"],
                        "p": result["p"],
                        "p_holm": float("nan"),
                        "effect_size": result["effect_size"],
                        "note": result["note"],
                    }
                )
        for test, corrected in zip(run_tests, holm_correction([t["p"] for t in run_tests]), strict=True):
            test["p_holm"] = float(corrected)
        tests += run_tests
    return tests


def _write(path: Path, fields, rows) -> Path:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _print_summary(analysis: GaitAnalysis, rows: list[dict]) -> None:
    print("\n  Activation timing (mean over muscles and units; human reference in brackets):")
    for run in analysis.policies:
        scope = _policy_profiles(analysis, run)[0]
        duty = finite_mean(
            [r["value"] for r in rows if r["policy_id"] == run.policy.id and r["metric"] == "duty_cycle_policy"]
        )
        overlap = finite_mean(
            [r["value"] for r in rows if r["policy_id"] == run.policy.id and r["metric"] == "jaccard"]
        )
        human_duty = finite_mean([r["value"] for r in rows if r["metric"] == "duty_cycle_human"])
        human_overlap = finite_mean([r["value"] for r in rows if r["metric"] == "jaccard_human_human"])
        name = run.label.replace(chr(10), " ")
        print(
            f"    {name} ({scope}): duty cycle {duty:5.1f} % [{human_duty:5.1f}], Jaccard {overlap:.2f} [{human_overlap:.2f}]"
        )


def write_activation_timing(analysis: GaitAnalysis) -> tuple[Path, Path | None] | None:
    """Compute, print, and write the timing metrics and paired tests.

    Returns the metrics path and the tests path (``None`` without paired
    tests), or ``None`` when there are no policies or muscles.
    """
    if not analysis.policies or not analysis.channels.muscle_names or len(analysis.human.subjects) == 0:
        return None
    rows = compute_activation_timing_rows(analysis)
    _print_summary(analysis, rows)
    metrics_path = _write(Path(analysis.plots_dir) / METRICS_FILE, METRIC_FIELDS, rows)
    tests = compute_activation_timing_tests(analysis, rows)
    tests_path = _write(Path(analysis.plots_dir) / TESTS_FILE, TEST_FIELDS, tests) if tests else None
    return metrics_path, tests_path
