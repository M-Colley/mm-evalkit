"""Noise ceiling and bootstrap intervals for the muscle RSA of the gait workflow.

The muscle RSA of a policy is a Spearman correlation between muscle RSMs. A value of
0.6 means little without the best score any model could reach on this human cohort,
and without the sampling uncertainty over subjects. This stage adds both. The
rationale, computation, parameters, and references are in
:mod:`mm_evalkit.stats.rsa_inference`.

``rsa_inference.csv`` has one row per quantity:

* ``noise_ceiling_lower`` and ``noise_ceiling_upper``: Nili et al. (2014) bounds over
  the human subject RDMs of the current selection, without intervals.
* ``population_rsa``: the policy population RSM against every human RDM, with a
  bootstrap interval over subjects. ``population_rsa_relative_to_lower_ceiling``
  divides the estimate by the lower ceiling and has no interval.
* ``subject_matched_rsa``: the mean per-subject RSA of subject-matched runs, with a
  scipy percentile bootstrap interval over subjects.

Human subjects whose RSM has non-finite or constant off-diagonal entries are excluded
from the ceiling and from the population scores. The count is printed and recorded in
the ``method`` column of the human rows. Fewer than three valid subjects give no
output. The ceiling bounds the population scores, because both use the same subject
RDMs. Subject-matched scores pair a policy subject with one human, so they relate to
the ceiling only as a rough guide.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from mm_evalkit.stats.rsa_inference import (
    N_BOOTSTRAP,
    Interval,
    bootstrap_mean_ci,
    model_interval,
    noise_ceiling,
    rsm_to_rdm_vector,
    valid_rdm_mask,
)

from .state import GaitAnalysis, PolicyRun

RSA_INFERENCE_FILE = "rsa_inference.csv"
FIELDS = (
    "policy_id",
    "label",
    "quantity",
    "method",
    "estimate",
    "ci_low",
    "ci_high",
    "n_subjects",
    "n_bootstrap",
)
MIN_HUMAN_RSMS = 3
CEILING_METHOD = "rsatoolbox boot_noise_ceiling spearman; no interval"
POPULATION_METHOD = "rsatoolbox ModelFixed compare spearman; scipy bootstrap percentile over subjects"
SUBJECT_METHOD = "mean per-subject spearman RSA; scipy bootstrap percentile"


def _row(run: PolicyRun | None, quantity: str, method: str, interval: Interval, n_subjects: int, n_bootstrap) -> dict:
    return {
        "policy_id": "" if run is None else run.policy.id,
        "label": "" if run is None else run.label.replace("\n", " "),
        "quantity": quantity,
        "method": method,
        "estimate": interval.estimate,
        "ci_low": interval.ci_low,
        "ci_high": interval.ci_high,
        "n_subjects": n_subjects,
        "n_bootstrap": n_bootstrap,
    }


def _human_vectors(analysis: GaitAnalysis) -> tuple[np.ndarray, int]:
    """Valid subject RDM vectors of the selection and the number of excluded subjects."""
    rsms = analysis.human.muscle_rsms
    vectors = np.array([rsm_to_rdm_vector(rsms[i]) for i in range(analysis.human.n_subjects) if i in rsms])
    if vectors.size == 0:
        return np.empty((0, 0)), analysis.human.n_subjects
    valid = valid_rdm_mask(vectors)
    return vectors[valid], int(vectors.shape[0] - valid.sum())


def _policy_rows(analysis: GaitAnalysis, run: PolicyRun, vectors: np.ndarray, lower: float, n_bootstrap: int) -> list:
    n = vectors.shape[0]
    interval = model_interval(rsm_to_rdm_vector(run.profiles.population_muscle_rsm), vectors, n_bootstrap=n_bootstrap)
    relative = Interval(interval.estimate / lower if lower > 0 else float("nan"), float("nan"), float("nan"))
    rows = [
        _row(run, "population_rsa", POPULATION_METHOD, interval, n, n_bootstrap),
        _row(run, "population_rsa_relative_to_lower_ceiling", "population_rsa / noise_ceiling_lower", relative, n, ""),
    ]
    per_subject = run.per_subject
    if analysis.subject_based and per_subject is not None and per_subject.rsa:
        values = np.asarray(per_subject.rsa, dtype=float)
        finite = int(np.isfinite(values).sum())
        rows.append(
            _row(
                run,
                "subject_matched_rsa",
                SUBJECT_METHOD,
                bootstrap_mean_ci(values, n_bootstrap=n_bootstrap),
                finite,
                n_bootstrap,
            )
        )
    return rows


def compute_rsa_inference(analysis: GaitAnalysis, n_bootstrap: int = N_BOOTSTRAP) -> tuple[list[dict], int] | None:
    """Rows of ``rsa_inference.csv`` and the number of excluded subjects, or ``None``."""
    vectors, excluded = _human_vectors(analysis)
    if vectors.shape[0] < MIN_HUMAN_RSMS:
        return None
    lower, upper = (Interval(value, float("nan"), float("nan")) for value in noise_ceiling(vectors))
    method = f"{CEILING_METHOD}; excluded_subjects={excluded}"
    n = vectors.shape[0]
    rows = [
        _row(None, "noise_ceiling_lower", method, lower, n, ""),
        _row(None, "noise_ceiling_upper", method, upper, n, ""),
    ]
    for run in analysis.policies:
        rows += _policy_rows(analysis, run, vectors, lower.estimate, n_bootstrap)
    return rows, excluded


def _print_summary(rows: list[dict], excluded: int) -> None:
    print(f"\n  RSA inference (Spearman; 95% bootstrap CI over subjects; {excluded} human subject(s) excluded):")
    for row in rows:
        if row["quantity"] == "population_rsa_relative_to_lower_ceiling":
            text = f"{row['estimate']:6.2f} x lower ceiling"
        elif np.isnan(row["ci_low"]):
            text = f"{row['estimate']:6.3f}"
        else:
            text = f"{row['estimate']:6.3f} [{row['ci_low']:6.3f}, {row['ci_high']:6.3f}]"
        who = row["label"] or "Human"
        print(f"    {who:24s} {row['quantity']:42s} {text}  n={row['n_subjects']}")


def write_rsa_inference(analysis: GaitAnalysis, n_bootstrap: int = N_BOOTSTRAP) -> Path | None:
    """Compute, print, and write the RSA noise ceiling and intervals; ``None`` if too few subjects."""
    computed = compute_rsa_inference(analysis, n_bootstrap)
    if computed is None:
        return None
    rows, excluded = computed
    _print_summary(rows, excluded)
    path = Path(analysis.plots_dir) / RSA_INFERENCE_FILE
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path
