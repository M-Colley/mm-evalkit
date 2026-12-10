"""The RSA inference stage on synthetic muscle RSMs."""

import csv
from dataclasses import replace

import numpy as np

from mm_evalkit.stats.rsa import compute_rsm
from mm_evalkit.workflows.gait import rsa_inference
from mm_evalkit.workflows.gait.state import PerSubjectMetrics

from .conftest import empty_profiles, make_analysis, make_channels, make_cohort, make_run

MUSCLES = ["m1", "m2", "m3", "m4", "m5", "m6"]
SUBJECTS = [51, 52, 53, 54, 55, 56]
N_BOOT = 20


def _analysis(tmp_path, *, subject_based=True, n_valid=6):
    rng = np.random.default_rng(0)
    shared = rng.normal(size=(len(MUSCLES), 60))
    cohort = make_cohort(SUBJECTS, muscles=MUSCLES)
    cohort.muscle_rsms = {i: compute_rsm(shared + rng.normal(size=shared.shape)) for i in range(len(SUBJECTS))}
    for i in range(n_valid, len(SUBJECTS)):
        cohort.muscle_rsms[i][1, 0] = cohort.muscle_rsms[i][0, 1] = np.nan
    run = make_run("policy")
    run.profiles = replace(empty_profiles(muscles=MUSCLES), population_muscle_rsm=compute_rsm(shared))
    run.per_subject = PerSubjectMetrics(
        joint_rmse={},
        joint_corr={},
        muscle_corr={},
        rsa_matrix=np.empty(0),
        rsa_matrix_pearson=np.empty(0),
        rsa=[0.5, 0.6, 0.7, np.nan, 0.8, 0.9],
        subjects_with_rsa_data=SUBJECTS,
    )
    analysis = make_analysis(policies=[run], cohort=cohort, plots_dir=tmp_path, channels=make_channels(muscles=MUSCLES))
    if not subject_based:
        analysis.config = replace(analysis.config, subject_based=False)
    return analysis


def _read(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_rows_cover_ceiling_population_and_subject_matched_rsa(tmp_path):
    path = rsa_inference.write_rsa_inference(_analysis(tmp_path), n_bootstrap=N_BOOT)
    rows = _read(path)
    assert tuple(rows[0]) == rsa_inference.FIELDS
    by_quantity = {row["quantity"]: row for row in rows}
    assert set(by_quantity) == {
        "noise_ceiling_lower",
        "noise_ceiling_upper",
        "population_rsa",
        "population_rsa_relative_to_lower_ceiling",
        "subject_matched_rsa",
    }
    lower, upper = by_quantity["noise_ceiling_lower"], by_quantity["noise_ceiling_upper"]
    assert lower["policy_id"] == "" and lower["label"] == ""
    assert float(lower["estimate"]) <= float(upper["estimate"])
    assert "excluded_subjects=0" in lower["method"]
    assert lower["ci_low"] == "nan" and lower["n_bootstrap"] == ""
    assert by_quantity["population_rsa"]["policy_id"] == "policy"
    assert by_quantity["population_rsa_relative_to_lower_ceiling"]["ci_low"] == "nan"
    assert by_quantity["subject_matched_rsa"]["n_subjects"] == "5"
    assert np.isclose(float(by_quantity["subject_matched_rsa"]["estimate"]), np.mean([0.5, 0.6, 0.7, 0.8, 0.9]))


def test_subjects_with_non_finite_rsms_are_excluded_and_counted(tmp_path):
    rows = _read(rsa_inference.write_rsa_inference(_analysis(tmp_path, n_valid=4), n_bootstrap=N_BOOT))
    lower = next(row for row in rows if row["quantity"] == "noise_ceiling_lower")
    assert lower["n_subjects"] == "4"
    assert "excluded_subjects=2" in lower["method"]


def test_fewer_than_three_valid_subjects_write_nothing(tmp_path):
    assert rsa_inference.write_rsa_inference(_analysis(tmp_path, n_valid=2), n_bootstrap=N_BOOT) is None
    assert not (tmp_path / rsa_inference.RSA_INFERENCE_FILE).exists()


def test_population_only_analyses_have_no_subject_matched_row(tmp_path):
    rows = _read(rsa_inference.write_rsa_inference(_analysis(tmp_path, subject_based=False), n_bootstrap=N_BOOT))
    assert "subject_matched_rsa" not in {row["quantity"] for row in rows}
