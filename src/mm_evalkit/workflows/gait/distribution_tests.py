"""Energy-distance tests of policy against human spread across subjects.

The rationale, computation, and references are in
:mod:`mm_evalkit.stats.distribution_tests`. Only subject-matched runs apply,
because a population profile has no between-subject spread.

For each policy and signal, ``X`` holds the per-subject policy profiles and ``Y``
the human profiles of the same subjects, each flattened to ``channels * 100``
values. Joint angles stay in degrees. Muscle curves of both sides are
peak-normalized per channel. A subject with any non-finite value in either
profile after normalization, for example a silent muscle, is dropped. A signal
with fewer than ``MIN_SUBJECTS`` remaining subjects is skipped.

``distribution_tests.csv`` has one row per policy and signal. ``p_holm`` is
corrected over the signals of one policy.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from mm_evalkit.stats.distribution_tests import dispersion_ratio, energy_test
from mm_evalkit.stats.wilcoxon import holm_correction

from .curve_tests import SIGNALS, policy_curves, prepare_curve
from .state import GaitAnalysis, PolicyRun

MIN_SUBJECTS = 5
FILE = "distribution_tests.csv"
FIELDS = ("policy_id", "label", "signal", "n_subjects", "energy_stat", "p", "p_holm", "dispersion_ratio")


def matched_samples(analysis: GaitAnalysis, run: PolicyRun, signal: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Flattened policy and human profiles of the usable matched subjects, or ``None``."""
    scope, curves = policy_curves(analysis, run, signal)
    if scope != "subject_matched":
        return None
    human_data = analysis.human.joint_data if signal == "joint" else analysis.human.muscle_data
    policy_rows, human_rows = [], []
    for position, subject in enumerate(analysis.human.subjects):
        policy = curves.get(int(subject))
        if policy is None:
            continue
        policy_flat = prepare_curve(policy, signal).ravel()
        human_flat = prepare_curve(human_data[position], signal).ravel()
        if np.isfinite(policy_flat).all() and np.isfinite(human_flat).all():
            policy_rows.append(policy_flat)
            human_rows.append(human_flat)
    if len(policy_rows) < MIN_SUBJECTS:
        return None
    return np.stack(policy_rows), np.stack(human_rows)


def compute_distribution_rows(analysis: GaitAnalysis, reps: int | None = None) -> list[dict]:
    """One row per policy and signal with the energy test and the dispersion ratio."""
    options = {} if reps is None else {"reps": reps}
    rows = []
    for run in analysis.policies:
        policy_rows = []
        for signal in SIGNALS:
            samples = matched_samples(analysis, run, signal)
            if samples is None:
                continue
            result = energy_test(*samples, **options)
            policy_rows.append(
                {
                    "policy_id": run.policy.id,
                    "label": run.label,
                    "signal": signal,
                    "n_subjects": len(samples[0]),
                    "energy_stat": result.statistic,
                    "p": result.p,
                    "p_holm": float("nan"),
                    "dispersion_ratio": dispersion_ratio(*samples),
                }
            )
        for row, corrected in zip(policy_rows, holm_correction([r["p"] for r in policy_rows]), strict=True):
            row["p_holm"] = float(corrected)
        rows += policy_rows
    return rows


def _write(path: Path, fields, rows) -> Path:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _print_summary(rows: list[dict]) -> None:
    print("\n  Spread across subjects (dispersion ratio < 1: policy compresses human variability):")
    for row in rows:
        label = row["label"].replace(chr(10), " ")
        print(
            f"    {label} {row['signal']:6s} n={row['n_subjects']:3d} "
            f"ratio={row['dispersion_ratio']:6.3f} energy p_holm={row['p_holm']:.3f}"
        )


def write_distribution_tests(analysis: GaitAnalysis) -> Path | None:
    """Compute, print, and write the distribution tests; ``None`` if no run applies."""
    rows = compute_distribution_rows(analysis)
    if not rows:
        return None
    _print_summary(rows)
    return _write(Path(analysis.plots_dir) / FILE, FIELDS, rows)
