"""Inference on representational similarity: noise ceiling and bootstrap intervals.

The point scores of :mod:`mm_evalkit.stats.rsa` say how close a policy muscle RSM is
to a human RSM. They do not say how close any model could get, and they carry no
sampling uncertainty over subjects. This module adds both with rsatoolbox
(Nili et al. 2014; Schutt et al. 2023).

Computation
-----------
* Every RSM becomes an RDM vector ``1 - r`` over its lower off-diagonal triangle,
  the same entries that :func:`mm_evalkit.stats.rsa.rsa` uses. Spearman similarity
  is invariant to this transform, so the primary RSA metric is unchanged.
* The noise ceiling follows Nili et al. (2014), via
  :func:`rsatoolbox.inference.noise_ceiling.boot_noise_ceiling` with
  ``method="spearman"``. The upper bound correlates each subject RDM with the
  rank-averaged RDM of all subjects. The lower bound correlates each subject RDM
  with the rank-averaged RDM of the other subjects. The ceiling is the range of
  Spearman similarity that a model of the group-level geometry can reach, given
  between-subject variability.
* A policy population RSM is a fixed model
  (:class:`rsatoolbox.model.ModelFixed`). Its score is the mean Spearman
  similarity to the subject RDMs (:func:`rsatoolbox.rdm.compare`, the scoring step
  of :func:`rsatoolbox.inference.eval_fixed`, which also recomputes the ceiling).
* Percentile intervals resample subjects with replacement with
  :func:`scipy.stats.bootstrap` (:func:`bootstrap_mean_ci`). For a fixed model each
  subject score depends only on that subject's RDM. Resampling the per-subject
  scores therefore gives the interval of
  :func:`rsatoolbox.inference.eval_bootstrap_rdm` at a small fraction of its cost.
  Subject-matched RSA uses the same function.
* The ceiling is reported as the band between its lower and upper bound, as in
  Nili et al. (2014), without an interval. A bootstrap of the ceiling reruns
  :func:`boot_noise_ceiling` on every resample. That took 0.35 s per resample for
  20 subjects and 9.5 s for 120 subjects, too slow for every gait selection.

Parameters
----------
``N_BOOTSTRAP = 1000`` resamples, ``CI_LEVEL = 0.95``, and a fixed ``SEED`` for a
local :class:`numpy.random.Generator`. The global numpy RNG stays untouched.

NaN handling
------------
rsatoolbox excludes an RDM position only when it is NaN in every compared RDM and
raises otherwise. Subjects with non-finite or constant off-diagonal RSM entries
are therefore excluded by the caller (:func:`valid_rdm_mask`). Entries that are
non-finite in the model RDM are set to NaN in all subject RDMs for that model
only, so the model is scored on the shared finite pairs.

Limitations
-----------
Subjects are the resampling unit. Muscle pairs are not resampled, and the 55 pairs
of one RSM are not independent. The bootstrap treats subjects as exchangeable.
The ceiling is exact only for the Spearman similarity, and the policy score is
compared against a ceiling computed over all pairs.

References
----------
* Kriegeskorte, N., Mur, M., & Bandettini, P. (2008). Representational similarity
  analysis: connecting the branches of systems neuroscience. Frontiers in Systems
  Neuroscience, 2, 4. https://doi.org/10.3389/neuro.06.004.2008
* Nili, H., Wingfield, C., Walther, A., Su, L., Marslen-Wilson, W., &
  Kriegeskorte, N. (2014). A toolbox for representational similarity analysis.
  PLoS Computational Biology, 10(4), e1003553.
  https://doi.org/10.1371/journal.pcbi.1003553
* Schutt, H. H., Kipnis, A. D., Diedrichsen, J., & Kriegeskorte, N. (2023).
  Statistical inference on representational geometries. eLife, 12, e82566.
  https://doi.org/10.7554/eLife.82566
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from rsatoolbox.inference.noise_ceiling import boot_noise_ceiling
from rsatoolbox.model import ModelFixed
from rsatoolbox.rdm import RDMs, compare
from scipy.stats import bootstrap

N_BOOTSTRAP = 1000
CI_LEVEL = 0.95
SEED = 0
METHOD = "spearman"
MIN_PAIRS = 2
_FLAT = 1e-12


class Interval(NamedTuple):
    """A point estimate with a percentile interval; NaN when undefined."""

    estimate: float
    ci_low: float
    ci_high: float


NAN_INTERVAL = Interval(float("nan"), float("nan"), float("nan"))


def rsm_to_rdm_vector(rsm) -> np.ndarray:
    """Lower off-diagonal triangle of ``1 - rsm`` as a vector."""
    rsm = np.asarray(rsm, dtype=float)
    if rsm.ndim != 2 or rsm.shape[0] != rsm.shape[1]:
        raise ValueError(f"RSM must be square, got {rsm.shape}.")
    return 1.0 - rsm[np.tril_indices(rsm.shape[0], k=-1)]


def valid_rdm_mask(vectors) -> np.ndarray:
    """Subjects whose RDM vector is finite and not constant."""
    vectors = np.asarray(vectors, dtype=float)
    finite = np.isfinite(vectors).all(axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        varying = np.nanstd(vectors, axis=1) > _FLAT
    return finite & varying


def _rdms(vectors: np.ndarray) -> RDMs:
    return RDMs(vectors, rdm_descriptors={"index": np.arange(vectors.shape[0])})


def noise_ceiling(vectors) -> tuple[float, float]:
    """Lower and upper Spearman noise ceiling of subject RDM vectors (Nili et al. 2014)."""
    lower, upper = boot_noise_ceiling(_rdms(np.asarray(vectors, dtype=float)), method=METHOD)
    return float(lower), float(upper)


def _shared_pairs(model: np.ndarray, vectors: np.ndarray) -> np.ndarray | None:
    """Subject vectors with pairs that are non-finite in the model set to NaN, or None if unscorable."""
    keep = np.isfinite(model)
    if keep.sum() < MIN_PAIRS or np.std(model[keep]) <= _FLAT:
        return None
    masked = np.where(keep, vectors, np.nan)
    return masked if valid_rdm_mask(masked[:, keep]).all() else None


def model_scores(model_vector, vectors) -> np.ndarray | None:
    """Spearman similarity of a fixed model RDM vector to each subject RDM, or None."""
    model_vector = np.asarray(model_vector, dtype=float)
    masked = _shared_pairs(model_vector, np.asarray(vectors, dtype=float))
    if masked is None:
        return None
    model = ModelFixed("model", np.where(np.isfinite(model_vector), model_vector, np.nan))
    return np.asarray(compare(model.predict_rdm(), _rdms(masked), METHOD), dtype=float).reshape(-1)


def model_interval(
    model_vector, vectors, *, n_bootstrap: int = N_BOOTSTRAP, seed: int = SEED, level: float = CI_LEVEL
) -> Interval:
    """Mean Spearman similarity of a fixed model to the subject RDMs, with a subject bootstrap."""
    scores = model_scores(model_vector, vectors)
    if scores is None:
        return NAN_INTERVAL
    return bootstrap_mean_ci(scores, n_bootstrap=n_bootstrap, seed=seed, level=level)


def bootstrap_mean_ci(
    values: Sequence[float], *, n_bootstrap: int = N_BOOTSTRAP, seed: int = SEED, level: float = CI_LEVEL
) -> Interval:
    """Mean over finite values with a scipy percentile bootstrap interval."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < MIN_PAIRS:
        return Interval(float(values.mean()) if values.size else float("nan"), float("nan"), float("nan"))
    result = bootstrap(
        (values,),
        np.mean,
        n_resamples=n_bootstrap,
        confidence_level=level,
        method="percentile",
        rng=np.random.default_rng(seed),
    )
    interval = result.confidence_interval
    return Interval(float(values.mean()), float(interval.low), float(interval.high))
