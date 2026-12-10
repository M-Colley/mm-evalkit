"""Two-sample distribution tests for the spread of gait across individuals.

Averaged-profile metrics cannot show whether a policy reproduces the spread of
human gait. A subject-matched policy can match each subject's mean profile and
still compress inter-individual differences, for example when every simulated
subject converges to a similar gait. Two quantities address this:

* **Energy distance test.** The energy statistic is a distance between the
  multivariate distributions of two samples (Szekely and Rizzo, 2013). Each
  subject is one observation: the profile ``(channels, 100)`` flattened to one
  vector. The p value comes from :class:`hyppo.ksample.Energy` with Euclidean
  distance and a permutation null of ``reps`` label shuffles. ``auto=False``
  forces the permutation test, because hyppo otherwise switches to a chi-square
  approximation above 20 observations. A fixed ``random_state`` makes the null
  reproducible. hyppo reports the unbiased statistic, which can be negative when
  the distributions are similar. The permutation p value is the same for the
  biased and unbiased forms.
* **Dispersion ratio.** The mean pairwise Euclidean distance between the
  policy subjects divided by the same quantity for the human subjects
  (:func:`scipy.spatial.distance.pdist`). A value below 1 means the policy
  compresses between-subject variability.

Limitations
-----------
* The energy test is sensitive to differences in location and in spread. A
  significant result does not say which of the two causes it. The dispersion
  ratio gives the spread part.
* Subject-matched samples are paired, but the permutation test treats the two
  samples as independent and ignores the pairing.
* Flattened profiles weight every channel and phase point by its unit. Joint
  angles are in degrees and muscle curves are peak-normalized, so each signal
  is tested separately.
* The test has little power with few subjects. Callers should require at least
  five.

References
----------
Szekely, G. J., & Rizzo, M. L. (2013). Energy statistics: A class of statistics
    based on distances. Journal of Statistical Planning and Inference, 143(8),
    1249-1272. https://doi.org/10.1016/j.jspi.2013.03.018
Panda, S., et al. (2019). hyppo: A multivariate hypothesis testing Python
    package. arXiv:1907.02088.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from hyppo.ksample import Energy
from scipy.spatial.distance import pdist

REPS = 1000
SEED = 0


@dataclass(frozen=True)
class EnergyResult:
    statistic: float
    p: float


def _samples(x, y) -> tuple[np.ndarray, np.ndarray]:
    first = np.asarray(x, dtype=float)
    second = np.asarray(y, dtype=float)
    if first.ndim != 2 or second.ndim != 2 or first.shape[1] != second.shape[1]:
        raise ValueError(f"Samples must have shapes (n, p) and (m, p), got {first.shape} and {second.shape}.")
    if not (np.isfinite(first).all() and np.isfinite(second).all()):
        raise ValueError("Samples must be finite.")
    return first, second


def energy_test(x, y, *, reps: int = REPS, seed: int = SEED) -> EnergyResult:
    """Energy-distance permutation test of ``x`` ``(n, p)`` against ``y`` ``(m, p)``."""
    first, second = _samples(x, y)
    statistic, p = Energy(compute_distance="euclidean").test(first, second, reps=reps, auto=False, random_state=seed)
    return EnergyResult(float(statistic), float(p))


def dispersion_ratio(x, y) -> float:
    """Mean pairwise Euclidean distance within ``x`` divided by that within ``y``."""
    first, second = _samples(x, y)
    if len(first) < 2 or len(second) < 2:
        return float("nan")
    within_y = float(np.mean(pdist(second)))
    return float(np.mean(pdist(first))) / within_y if within_y > 0 else float("nan")
