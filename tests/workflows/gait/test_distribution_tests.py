"""The gait distribution-test stage on synthetic per-subject profiles."""

import csv
from dataclasses import replace

import numpy as np
import pytest

from mm_evalkit.workflows.gait import distribution_tests

from .conftest import empty_profiles, make_analysis, make_channels, make_cohort, make_config, make_run

JOINTS = ["hip", "knee"]
MUSCLES = ["m1", "m2"]
SUBJECTS = list(range(51, 63))
PHASE = np.linspace(0.0, 1.0, 100)

pytestmark = pytest.mark.filterwarnings("ignore:The number of replications is low")


def _analysis(tmp_path, *, spread=1.0, shift=0.0, subjects=SUBJECTS, subject_based=True):
    """Policy profiles keep the human mean and scale each subject's deviation by ``spread``."""
    rng = np.random.default_rng(0)
    n = len(subjects)
    cohort = make_cohort(subjects, joints=JOINTS, muscles=MUSCLES)
    base = np.stack([20 * np.sin(2 * np.pi * PHASE), 30 * np.cos(2 * np.pi * PHASE)])
    cohort.joint_data = base + rng.normal(scale=5.0, size=(n, 2, 100))
    burst = np.stack([np.exp(-(((PHASE - c) / 0.1) ** 2)) for c in (0.3, 0.7)])
    cohort.muscle_data = burst + rng.normal(scale=0.1, size=(n, 2, 100))

    def policy(data):
        center = data.mean(axis=0)
        return center + spread * (data - center) + shift

    joint = policy(cohort.joint_data)
    muscle = 4.0 * policy(cohort.muscle_data).clip(min=0)
    run = make_run("policy")
    run.profiles = replace(
        empty_profiles(joints=JOINTS, muscles=MUSCLES),
        per_subject_joint={s: joint[i] for i, s in enumerate(subjects)},
        per_subject_muscle={s: muscle[i] for i, s in enumerate(subjects)},
    )
    return make_analysis(
        policies=[run],
        cohort=cohort,
        config=make_config(subject_based=subject_based),
        plots_dir=tmp_path,
        channels=make_channels(JOINTS, MUSCLES),
    )


def _by_signal(rows):
    return {r["signal"]: r for r in rows}


def test_matching_spread_is_not_flagged(tmp_path):
    rows = _by_signal(distribution_tests.compute_distribution_rows(_analysis(tmp_path), reps=199))
    assert abs(rows["joint"]["dispersion_ratio"] - 1.0) < 1e-9
    assert rows["joint"]["p"] > 0.05
    assert rows["joint"]["n_subjects"] == len(SUBJECTS)


def test_compressed_spread_is_reported_by_the_ratio(tmp_path):
    rows = _by_signal(distribution_tests.compute_distribution_rows(_analysis(tmp_path, spread=0.3), reps=199))
    assert rows["joint"]["dispersion_ratio"] < 0.35
    assert rows["joint"]["p"] <= 0.01


def test_location_shift_is_detected_in_joints_and_amplitude_is_normalized_in_muscles(tmp_path):
    rows = _by_signal(distribution_tests.compute_distribution_rows(_analysis(tmp_path, shift=0.0), reps=199))
    # Muscle curves are 4x the human scale and still match after peak normalization.
    assert rows["muscle"]["p"] > 0.05
    shifted = _by_signal(distribution_tests.compute_distribution_rows(_analysis(tmp_path, shift=8.0), reps=199))
    assert shifted["joint"]["p"] <= 0.01


def test_holm_is_over_the_signals_of_a_policy(tmp_path):
    rows = distribution_tests.compute_distribution_rows(_analysis(tmp_path, spread=0.3), reps=199)
    assert len(rows) == 2
    ordered = sorted(r["p"] for r in rows)
    assert min(r["p_holm"] for r in rows) == min(1.0, 2 * ordered[0])
    assert max(r["p_holm"] for r in rows) >= max(r["p"] for r in rows)


def test_silent_muscle_subject_is_dropped_for_the_muscle_signal_only(tmp_path):
    analysis = _analysis(tmp_path)
    analysis.human.muscle_data[0, 0, :] = 0.0
    rows = _by_signal(distribution_tests.compute_distribution_rows(analysis, reps=199))
    assert rows["muscle"]["n_subjects"] == len(SUBJECTS) - 1
    assert rows["joint"]["n_subjects"] == len(SUBJECTS)


def test_population_mode_and_small_cohorts_are_skipped(tmp_path):
    assert distribution_tests.write_distribution_tests(_analysis(tmp_path, subject_based=False)) is None
    assert distribution_tests.write_distribution_tests(_analysis(tmp_path, subjects=SUBJECTS[:4])) is None
    assert not list(tmp_path.iterdir())


def test_csv_has_the_documented_columns(tmp_path):
    path = distribution_tests.write_distribution_tests(_analysis(tmp_path, spread=0.3))
    assert path == tmp_path / distribution_tests.FILE
    with path.open(encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        assert tuple(reader.fieldnames) == distribution_tests.FIELDS
    assert {r["signal"] for r in rows} == {"joint", "muscle"}
    assert all(float(r["p_holm"]) >= float(r["p"]) for r in rows)
