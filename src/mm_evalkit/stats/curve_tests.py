"""Cluster-based permutation tests for phase-normalized gait curves.

RMSE and waveform correlation reduce a gait cycle to one number. They cannot
show where in the cycle a policy departs from human gait. A pointwise test at
each of the 100 cycle points answers that question but needs a correction for
100 correlated tests. The cluster-based permutation test of Maris and
Oostenveld (2007) controls the family-wise error rate over all cycle points and
returns contiguous phase ranges. Pataky (2010) and Pataky, Vanrenterghem and
Robinson (2015) apply the same one-dimensional field logic to biomechanical
trajectories.

Computation
-----------
The input is an array of per-subject difference curves ``d_s(t)`` with shape
``(n_subjects, n_points)``. The test is a one-sample test of the mean difference
against zero at every point, computed with
:func:`mne.stats.permutation_cluster_1samp_test`:

1. A two-sided one-sample t statistic is computed at each point.
2. Points with ``|t|`` above the cluster-forming threshold form clusters of
   adjacent points. The threshold is the two-sided ``alpha = 0.05`` critical value
   of the t distribution with ``n - 1`` degrees of freedom, computed with
   :func:`scipy.stats.t.ppf` and passed to MNE explicitly.
3. The cluster statistic is the sum of t over the cluster (``t_mass``).
4. The null distribution of the largest absolute cluster statistic comes from
   random sign flips of whole subject curves. The cluster p value is the share of
   null maxima, including the observed one, that are at least as large as the
   cluster statistic.

MNE runs the exact test over all ``2 ** (n - 1)`` sign patterns when
``2 ** (n - 1) - 1 < n_permutations``. For 1000 permutations this is the case
for 10 subjects or fewer. For 11 or more subjects MNE draws 1000 distinct sign
patterns from a generator seeded with ``seed``, so results are reproducible.

Parameters
----------
* ``n_permutations = 1000``, ``alpha = 0.05``, ``seed = 0``, ``tail = 0``. The
  smallest attainable p is about 0.001 for 11 or more subjects. Holm-corrected
  clusters then stay testable at alpha 0.05 for up to 50 clusters per policy and
  signal. The exact test for 10 or fewer subjects has ``2 ** (n - 1)`` sign
  patterns, so its smallest p is ``2 ** -(n - 1)``. At 10000 permutations a
  channel took 2.5 to 4 s for 14 or more subjects, which multiplies over channels,
  policies, and gait selections.
* Channels with fewer than ``MIN_SUBJECTS = 6`` subjects are not tested. With 5
  subjects the exact test has 16 sign patterns, so no cluster can reach p < 0.05.
  A channel with a zero-variance point is not tested either, because the t
  statistic is undefined there.

Limitations
-----------
* The cluster-level inference supports the statement that a difference exists
  somewhere in a cluster. It does not localise the exact onset and offset of the
  cluster.
* The gait cycle is circular, but points 0 % and 100 % are not adjacent for the
  test. A deviation that spans the cycle boundary therefore appears as two
  clusters, one at the start and one at the end of the cycle.
* The t statistic assumes independent subjects. In population mode every
  difference curve contains the same policy curve, so the test compares one
  policy curve with the human distribution and ignores policy-side variability.
* Cluster extent depends on the cluster-forming threshold.

References
----------
Maris, E., & Oostenveld, R. (2007). Nonparametric statistical testing of EEG-
    and MEG-data. Journal of Neuroscience Methods, 164(1), 177-190.
    https://doi.org/10.1016/j.jneumeth.2007.03.024
Pataky, T. C. (2010). Generalized n-dimensional biomechanical field analysis
    using statistical parametric mapping. Journal of Biomechanics, 43(10),
    1976-1982. https://doi.org/10.1016/j.jbiomech.2010.03.008
Pataky, T. C., Vanrenterghem, J., & Robinson, M. A. (2015). Zero- vs.
    one-dimensional, parametric vs. non-parametric, and confidence interval vs.
    hypothesis testing procedures in one-dimensional biomechanical trajectory
    analysis. Journal of Biomechanics, 48(7), 1277-1285.
    https://doi.org/10.1016/j.jbiomech.2015.02.051
Gramfort, A., et al. (2013). MEG and EEG data analysis with MNE-Python.
    Frontiers in Neuroscience, 7, 267. https://doi.org/10.3389/fnins.2013.00267
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from mne.stats import permutation_cluster_1samp_test
from scipy.stats import t as t_distribution

N_PERMUTATIONS = 1000
ALPHA = 0.05
SEED = 0
MIN_SUBJECTS = 6


@dataclass(frozen=True)
class Cluster:
    """One supra-threshold run of cycle points; ``start`` and ``end`` are inclusive indices."""

    start: int
    end: int
    t_mass: float
    p: float


def cluster_test(
    differences,
    *,
    n_permutations: int = N_PERMUTATIONS,
    alpha: float = ALPHA,
    seed: int = SEED,
) -> list[Cluster]:
    """Clusters of a one-sample cluster permutation test on ``(n_subjects, n_points)`` differences.

    Returns an empty list when fewer than :data:`MIN_SUBJECTS` subjects are
    given, when a point has zero variance, or when no point passes the
    cluster-forming threshold. Clusters are ordered by position.
    """
    data = np.asarray(differences, dtype=float)
    if data.ndim != 2:
        raise ValueError(f"Differences must have shape (subjects, points), got {data.shape}.")
    if not np.isfinite(data).all():
        raise ValueError("Differences must be finite.")
    n = data.shape[0]
    if n < MIN_SUBJECTS or not (np.var(data, axis=0, ddof=1) > 0).all():
        return []
    threshold = float(t_distribution.ppf(1.0 - alpha / 2.0, n - 1))
    with warnings.catch_warnings():
        # MNE warns when no cluster forms; an empty result is the answer.
        warnings.filterwarnings("ignore", message="No clusters found")
        t_obs, clusters, p_values, _ = permutation_cluster_1samp_test(
            data,
            threshold=threshold,
            n_permutations=n_permutations,
            tail=0,
            out_type="mask",
            rng=seed,
            verbose=False,
        )
    result = []
    for mask, p in zip(clusters, p_values, strict=True):
        points = np.arange(data.shape[1])[mask[0] if isinstance(mask, tuple) else mask]
        result.append(Cluster(int(points[0]), int(points[-1]), float(np.sum(t_obs[points])), float(p)))
    return sorted(result, key=lambda cluster: cluster.start)


def covered_fraction(spans, n_points: int) -> float:
    """Share of ``n_points`` inside the union of inclusive ``(start, end)`` index spans."""
    covered = np.zeros(n_points, dtype=bool)
    for start, end in spans:
        covered[start : end + 1] = True
    return float(covered.mean())
