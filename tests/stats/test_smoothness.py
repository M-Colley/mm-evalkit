import numpy as np
import pytest

from mm_evalkit.stats.smoothness import (
    joint_space_smoothness,
    log_dimensionless_jerk,
    spectral_arc_length,
)

FS = 100.0


def _minimum_jerk(n=101):
    tau = np.linspace(0.0, 1.0, n)
    return 10 * tau**3 - 15 * tau**4 + 6 * tau**5


def _two_joint(position):
    return np.column_stack([position, 0.5 * position])


def test_monalysa_reproduces_the_published_gaussian_values():
    t = np.arange(-1, 1, 0.01)
    speed = np.exp(-5 * t**2)
    assert spectral_arc_length(speed, FS) == pytest.approx(-1.41403, abs=1e-5)
    assert log_dimensionless_jerk(speed, FS) == pytest.approx(-5.81636, abs=1e-5)


def test_tremor_lowers_both_scores():
    smooth = _minimum_jerk()
    tremor = smooth + 0.01 * np.sin(2 * np.pi * 8.0 * np.linspace(0.0, 1.0, smooth.size))
    clean = joint_space_smoothness(_two_joint(smooth), FS)
    noisy = joint_space_smoothness(_two_joint(tremor), FS)
    assert noisy.sparc < clean.sparc - 0.3
    assert noisy.ldlj < clean.ldlj - 3.0


def test_scores_ignore_amplitude_and_angle_unit():
    trajectory = _two_joint(_minimum_jerk())
    reference = joint_space_smoothness(trajectory, FS)
    assert joint_space_smoothness(np.rad2deg(trajectory), FS) == pytest.approx(reference)
    assert joint_space_smoothness(7.0 * trajectory, FS) == pytest.approx(reference)


def test_ldlj_ignores_duration():
    trajectory = _two_joint(_minimum_jerk())
    assert joint_space_smoothness(trajectory, 50.0).ldlj == pytest.approx(joint_space_smoothness(trajectory, FS).ldlj)


def test_a_still_trajectory_has_no_defined_smoothness():
    scores = joint_space_smoothness(np.ones((50, 3)), FS)
    assert np.isnan(scores.sparc) and np.isnan(scores.ldlj)


@pytest.mark.parametrize(
    ("angles", "fs", "message"),
    [
        (np.ones((2, 1)), FS, "at least 3 samples"),
        (np.array([0.0, np.nan, 1.0]), FS, "finite"),
        (np.ones((5, 1)), 0.0, "fs must be"),
    ],
)
def test_invalid_trajectories_are_rejected(angles, fs, message):
    with pytest.raises(ValueError, match=message):
        joint_space_smoothness(angles, fs)


def test_sparc_rejects_negative_speed():
    with pytest.raises(ValueError, match="non-negative"):
        spectral_arc_length(np.array([0.0, -1.0, 1.0]), FS)
