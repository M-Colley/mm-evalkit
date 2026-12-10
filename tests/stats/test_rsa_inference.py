"""RSA noise ceiling and bootstrap intervals against the repository's own RSA."""

import numpy as np
import pytest

from mm_evalkit.stats import rsa_inference as ri
from mm_evalkit.stats.rsa import compute_rsm, rsa

N_BOOT = 30


def _rsms(n_subjects=8, n_muscles=6, seed=0):
    rng = np.random.default_rng(seed)
    shared = rng.normal(size=(n_muscles, 50))
    return [compute_rsm(shared + rng.normal(size=shared.shape)) for _ in range(n_subjects)], shared


def _vectors(rsms):
    return np.array([ri.rsm_to_rdm_vector(r) for r in rsms])


def test_point_evaluation_equals_mean_repo_spearman():
    rsms, shared = _rsms()
    model = compute_rsm(shared + 0.3 * np.random.default_rng(1).normal(size=shared.shape))
    scores = ri.model_scores(ri.rsm_to_rdm_vector(model), _vectors(rsms))
    expected = [rsa(model, rsm)[0] for rsm in rsms]
    np.testing.assert_allclose(scores, expected, atol=1e-10)
    interval = ri.model_interval(ri.rsm_to_rdm_vector(model), _vectors(rsms), n_bootstrap=N_BOOT)
    assert interval.estimate == pytest.approx(np.mean(expected))
    assert interval.ci_low <= interval.ci_high


def test_noise_ceiling_is_ordered():
    rsms, _ = _rsms()
    lower, upper = ri.noise_ceiling(_vectors(rsms))
    assert 0.0 < lower <= upper <= 1.0


def test_model_interval_is_reproducible_and_leaves_the_global_rng_alone():
    rsms, shared = _rsms()
    model = ri.rsm_to_rdm_vector(compute_rsm(shared))
    np.random.seed(123)
    state = np.random.get_state()
    first = ri.model_interval(model, _vectors(rsms), n_bootstrap=N_BOOT)
    after = np.random.get_state()
    assert after[0] == state[0]
    np.testing.assert_array_equal(after[1], state[1])
    assert first == ri.model_interval(model, _vectors(rsms), n_bootstrap=N_BOOT)


def test_non_finite_model_pairs_are_dropped_from_every_subject():
    rsms, shared = _rsms(n_muscles=6)
    model = compute_rsm(shared)
    model[3, 1] = np.nan
    scores = ri.model_scores(ri.rsm_to_rdm_vector(model), _vectors(rsms))
    expected = [rsa(model, rsm)[0] for rsm in rsms]
    np.testing.assert_allclose(scores, expected, atol=1e-10)


def test_constant_or_all_nan_models_are_unscorable():
    rsms, _ = _rsms()
    vectors = _vectors(rsms)
    assert ri.model_scores(np.full(vectors.shape[1], 0.5), vectors) is None
    assert ri.model_interval(np.full(vectors.shape[1], np.nan), vectors) == ri.NAN_INTERVAL


def test_invalid_subject_rdms_are_flagged():
    rsms, _ = _rsms()
    rsms[0][2, 1] = np.nan
    rsms[1] = np.eye(6)
    mask = ri.valid_rdm_mask(_vectors(rsms))
    assert not mask[0]
    assert not mask[1]
    assert mask[2:].all()


def test_bootstrap_mean_ci_matches_the_mean_and_handles_small_samples():
    values = [0.2, 0.4, 0.5, np.nan, 0.7, 0.9]
    interval = ri.bootstrap_mean_ci(values, n_bootstrap=200)
    assert interval.estimate == pytest.approx(0.54)
    assert 0.2 <= interval.ci_low <= interval.estimate <= interval.ci_high <= 0.9
    assert interval == ri.bootstrap_mean_ci(values, n_bootstrap=200)
    assert np.isnan(ri.bootstrap_mean_ci([0.5, np.nan]).ci_low)
    assert np.isnan(ri.bootstrap_mean_ci([]).estimate)


def test_rsm_to_rdm_vector_rejects_non_square_input():
    with pytest.raises(ValueError, match="square"):
        ri.rsm_to_rdm_vector(np.zeros((3, 4)))
