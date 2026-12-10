import numpy as np
import pytest

from mm_evalkit.stats.muscle_coordination import (
    cocontraction_index,
    extract_synergies,
    peak_normalize,
    synergies_for_vaf,
    synergy_similarity,
    vaf_curve,
    variance_accounted_for,
)

T = np.linspace(0.0, 1.0, 100)


def _burst(center, width=0.08):
    return np.exp(-(((T - center) / width) ** 2))


def _planted(seed=0, n_muscles=8):
    """Patterns built from three known synergies."""
    weights = np.random.default_rng(seed).random((n_muscles, 3))
    activations = np.stack([_burst(0.15), _burst(0.5), _burst(0.85)])
    return weights, weights @ activations


def test_cci_is_100_for_identical_and_near_0_for_disjoint_profiles():
    assert cocontraction_index(_burst(0.2), _burst(0.2)) == pytest.approx(100.0)
    assert cocontraction_index(_burst(0.1, 0.03), _burst(0.9, 0.03)) == pytest.approx(0.0, abs=1e-6)


def test_cci_matches_the_shared_area_formula():
    agonist = np.array([1.0, 1.0, 0.0, 0.0])
    antagonist = np.array([0.0, 1.0, 1.0, 0.0])
    # shared area 1, total area 4 -> 2 * 1 / 4
    assert cocontraction_index(agonist, antagonist) == pytest.approx(50.0)


def test_cci_is_symmetric_and_amplitude_free_when_normalized():
    a, b = _burst(0.3), 0.2 * _burst(0.4)
    assert cocontraction_index(a, b) == pytest.approx(cocontraction_index(b, a))
    assert cocontraction_index(5 * a, b) == pytest.approx(cocontraction_index(a, b))
    assert cocontraction_index(a, b, normalize=False) < cocontraction_index(a, b)


def test_cci_of_a_silent_profile_is_undefined():
    assert np.isnan(cocontraction_index(np.zeros(100), _burst(0.5)))


def test_peak_normalize_clips_negatives_and_marks_silent_channels():
    normalized = peak_normalize(np.array([[-0.2, 1.0, 2.0], [0.0, 0.0, 0.0]]))
    np.testing.assert_allclose(normalized[0], [0.0, 0.5, 1.0])
    assert np.isnan(normalized[1]).all()


def test_planted_synergies_are_recovered():
    weights, patterns = _planted()
    curve = vaf_curve(patterns, 5)
    assert curve[2] > 0.999
    assert np.all(np.diff(curve) > -1e-6)
    assert synergies_for_vaf(curve, 0.999) == 3
    recovered = extract_synergies(patterns, 3)
    assert synergy_similarity(recovered.weights, weights) > 0.99
    np.testing.assert_allclose(recovered.weights @ recovered.activations, patterns, atol=1e-3)


def test_similarity_ignores_synergy_order_and_scale():
    weights, _ = _planted()
    assert synergy_similarity(weights, 3.0 * weights[:, ::-1]) == pytest.approx(1.0)


def test_vaf_uses_the_uncentered_total_sum_of_squares():
    data = np.array([[1.0, 1.0], [1.0, 1.0]])
    assert variance_accounted_for(data, np.zeros_like(data)) == pytest.approx(0.0)
    assert variance_accounted_for(data, data) == pytest.approx(1.0)
    assert variance_accounted_for(data, 0.5 * data) == pytest.approx(0.75)


def test_an_unreached_threshold_has_no_count():
    assert synergies_for_vaf([0.5, 0.7], 0.9) is None


def test_synergy_extraction_rejects_invalid_patterns():
    with pytest.raises(ValueError, match="non-negative"):
        extract_synergies(np.array([[1.0, -1.0], [1.0, 1.0]]), 1)
    with pytest.raises(ValueError, match="between 1 and"):
        extract_synergies(np.ones((2, 5)), 3)
