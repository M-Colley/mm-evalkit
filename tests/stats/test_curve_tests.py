"""Cluster permutation tests on synthetic difference curves."""

import numpy as np
import pytest

from mm_evalkit.stats.curve_tests import cluster_test, covered_fraction

N_PERMUTATIONS = 200


def _noise(n=10, points=100, seed=0):
    return np.random.default_rng(seed).normal(size=(n, points))


def test_planted_cluster_is_located():
    data = _noise()
    data[:, 30:50] += 2.0
    clusters = cluster_test(data, n_permutations=N_PERMUTATIONS)
    best = min(clusters, key=lambda c: c.p)
    assert best.p < 0.05
    assert 28 <= best.start <= 32
    assert 48 <= best.end <= 51
    assert best.t_mass > 0


def test_negative_cluster_has_negative_mass():
    data = _noise()
    data[:, 60:80] -= 2.0
    best = min(cluster_test(data, n_permutations=N_PERMUTATIONS), key=lambda c: c.p)
    assert best.p < 0.05
    assert best.t_mass < 0


def test_null_data_has_no_significant_cluster():
    clusters = cluster_test(_noise(seed=1), n_permutations=N_PERMUTATIONS)
    assert all(cluster.p >= 0.05 for cluster in clusters)


def test_result_is_reproducible():
    data = _noise()
    data[:, 10:20] += 1.5
    assert cluster_test(data, n_permutations=N_PERMUTATIONS) == cluster_test(data, n_permutations=N_PERMUTATIONS)


def test_a_deviation_across_the_cycle_boundary_gives_two_clusters():
    data = _noise()
    data[:, :10] += 3.0
    data[:, 90:] += 3.0
    clusters = cluster_test(data, n_permutations=N_PERMUTATIONS)
    significant = [c for c in clusters if c.p < 0.05]
    assert [(c.start, c.end) for c in significant] == [(0, 9), (90, 99)]


def test_edge_cases_give_no_clusters_or_errors():
    assert cluster_test(_noise(n=2), n_permutations=N_PERMUTATIONS) == []
    assert cluster_test(np.ones((6, 100)), n_permutations=N_PERMUTATIONS) == []
    bad = _noise()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        cluster_test(bad)
    with pytest.raises(ValueError, match="shape"):
        cluster_test(np.zeros(5))


def test_no_threshold_crossing_returns_empty_list():
    data = _noise(seed=3) * 0.0 + np.linspace(-1, 1, 10)[:, None] * np.ones(100)
    assert cluster_test(data, n_permutations=N_PERMUTATIONS) == []


def test_covered_fraction_merges_overlapping_spans():
    assert covered_fraction([(0, 9), (5, 19)], 100) == pytest.approx(0.2)
    assert covered_fraction([], 100) == 0.0
