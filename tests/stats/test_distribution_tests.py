"""Energy-distance test and dispersion ratio on synthetic samples."""

import numpy as np
import pytest

from mm_evalkit.stats.distribution_tests import dispersion_ratio, energy_test

REPS = 199

pytestmark = pytest.mark.filterwarnings("ignore:The number of replications is low")


def _sample(n=12, p=30, shift=0.0, scale=1.0, seed=0):
    return np.random.default_rng(seed).normal(size=(n, p)) * scale + shift


def test_shifted_distribution_is_detected():
    result = energy_test(_sample(seed=0), _sample(shift=1.0, seed=1), reps=REPS)
    assert result.p <= 0.01
    assert result.statistic > 0


def test_same_distribution_is_not_flagged():
    assert energy_test(_sample(seed=0), _sample(seed=1), reps=REPS).p > 0.05


def test_permutation_test_is_forced_and_seeded():
    # 25 observations per sample exceed hyppo's chi-square switch at 20.
    x, y = _sample(n=25, seed=0), _sample(n=25, shift=0.3, seed=1)
    first = energy_test(x, y, reps=REPS, seed=3)
    assert first == energy_test(x, y, reps=REPS, seed=3)
    assert (first.p * (REPS + 1)) == pytest.approx(round(first.p * (REPS + 1)))


def test_dispersion_ratio_flags_compressed_and_inflated_spread():
    reference = _sample(seed=0)
    center = reference.mean(axis=0)
    assert dispersion_ratio(center + 0.5 * (reference - center), reference) == pytest.approx(0.5)
    assert dispersion_ratio(reference, reference) == pytest.approx(1.0)
    assert dispersion_ratio(center + 2.0 * (reference - center), reference) == pytest.approx(2.0)


def test_degenerate_inputs():
    reference = _sample(seed=0)
    assert np.isnan(dispersion_ratio(reference, np.ones((5, 30))))
    assert np.isnan(dispersion_ratio(reference[:1], reference))
    bad = reference.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        energy_test(bad, reference)
    with pytest.raises(ValueError, match="shapes"):
        energy_test(reference, reference[:, :5])
