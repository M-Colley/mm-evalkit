"""Muscle coordination beyond waveform correlation: co-contraction and synergies.

Per-muscle Pearson correlation and RSA are invariant to the amplitude of each
channel. A policy that activates an agonist and its antagonist together, or one
that drives every muscle with an independent pattern, can therefore score well on
both. This module adds two established descriptors of muscle coordination.

**Co-contraction index.** Simultaneous activation of antagonists stiffens a joint
and costs metabolic energy. Static optimization with an effort criterion, such as
the sum of cubed muscle stresses (Crowninshield & Brand, 1981), avoids antagonist
activity that opposes the required joint moment. The index therefore separates
effort-minimizing controllers from stiffening ones. The index of
Falconer & Winter (1985) is the shared area of two activation profiles relative
to their total area, ``CCI = 200 * sum(min(a, b)) / sum(a + b)`` in percent. It
is 0 for activity that never overlaps and 100 for identical profiles. Indices
from different methods disagree (Souissi et al., 2017), so one method is fixed
here. Lewek et al. (2004) define medial and lateral knee indices from the same
muscle pairs that the gait workflow uses.

**Muscle synergies.** Non-negative matrix factorisation (Lee & Seung, 1999)
decomposes a ``(muscles, samples)`` activation matrix into synergy weights and
their time-varying activations (Tresch et al., 2006). The variance accounted for
(VAF) by a given number of synergies measures the complexity of muscle
coordination. Four to five synergies account for muscle activity in healthy
walking (Ivanenko et al., 2004; Clark et al., 2010). Fewer synergies indicate merged, less independent
control, as after stroke (Clark et al., 2010) and in cerebral palsy (Steele et al.,
2015a). Synergy structure depends on the recorded muscles and the task (Steele
et al., 2015b), so policy and human synergies are only compared over the same
muscles, samples, and normalization.

VAF uses the uncentered total sum of squares, the convention of the synergy
literature (Torres-Oviedo et al., 2006). Synergies are extracted with
scikit-learn's NMF. The best of several initializations is kept because NMF
converges to local minima.

References
----------
Clark, D. J., Ting, L. H., Zajac, F. E., Neptune, R. R., & Kautz, S. A. (2010).
    Merging of healthy motor modules predicts reduced locomotor performance and
    muscle coordination complexity post-stroke. Journal of Neurophysiology,
    103(2), 844-857. https://doi.org/10.1152/jn.00825.2009
Crowninshield, R. D., & Brand, R. A. (1981). A physiologically based criterion
    of muscle force prediction in locomotion. Journal of Biomechanics, 14(11),
    793-801. https://doi.org/10.1016/0021-9290(81)90035-X
Falconer, K., & Winter, D. A. (1985). Quantitative assessment of co-contraction
    at the ankle joint in walking. Electromyography and Clinical
    Neurophysiology, 25(2-3), 135-149. PMID: 3987606
Ivanenko, Y. P., Poppele, R. E., & Lacquaniti, F. (2004). Five basic muscle
    activation patterns account for muscle activity during human locomotion.
    Journal of Physiology, 556(1), 267-282. https://doi.org/10.1113/jphysiol.2003.057174
Lee, D. D., & Seung, H. S. (1999). Learning the parts of objects by non-negative
    matrix factorization. Nature, 401, 788-791. https://doi.org/10.1038/44565
Lewek, M. D., Rudolph, K. S., & Snyder-Mackler, L. (2004). Control of frontal
    plane knee laxity during gait in patients with medial compartment knee
    osteoarthritis. Osteoarthritis and Cartilage, 12(9), 745-751.
    https://doi.org/10.1016/j.joca.2004.05.005
Souissi, H., Zory, R., Bredin, J., & Gerus, P. (2017). Comparison of
    methodologies to assess muscle co-contraction during gait. Journal of
    Biomechanics, 57, 141-145. https://doi.org/10.1016/j.jbiomech.2017.03.029
Steele, K. M., Rozumalski, A., & Schwartz, M. H. (2015a). Muscle synergies and
    complexity of neuromuscular control during gait in cerebral palsy.
    Developmental Medicine & Child Neurology, 57(12), 1176-1182.
    https://doi.org/10.1111/dmcn.12826
Steele, K. M., Tresch, M. C., & Perreault, E. J. (2015b). Consequences of
    biomechanically constrained tasks in the design and interpretation of
    synergy analyses. Journal of Neurophysiology, 113(7), 2102-2113.
    https://doi.org/10.1152/jn.00769.2013
Torres-Oviedo, G., Macpherson, J. M., & Ting, L. H. (2006). Muscle synergy
    organization is robust across a variety of postural perturbations. Journal
    of Neurophysiology, 96(3), 1530-1546. https://doi.org/10.1152/jn.00810.2005
Tresch, M. C., Cheung, V. C. K., & d'Avella, A. (2006). Matrix factorization
    algorithms for the identification of muscle synergies: Evaluation on
    simulated and experimental data sets. Journal of Neurophysiology, 95(4),
    2199-2212. https://doi.org/10.1152/jn.00222.2005
"""

from __future__ import annotations

import warnings
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import NMF
from sklearn.exceptions import ConvergenceWarning

NMF_RESTARTS = 5
NMF_MAX_ITER = 500
NMF_TOL = 1e-4


class Synergies(NamedTuple):
    """Unit-norm synergy weights ``(muscles, k)``, activations ``(k, samples)`` and VAF."""

    weights: np.ndarray
    activations: np.ndarray
    vaf: float


def peak_normalize(patterns: ArrayLike) -> np.ndarray:
    """Scale each channel of ``(channels, samples)`` to a peak of one.

    A channel without a positive finite peak has no defined scale and becomes
    ``NaN``. Negative samples, which envelope filtering can leave behind, are set
    to zero because activation and EMG envelopes are non-negative quantities.
    """
    array = np.asarray(patterns, dtype=float)
    if array.ndim != 2:
        raise ValueError(f"Patterns must have shape (channels, samples), got {array.shape}.")
    clipped = np.clip(array, 0.0, None)
    with np.errstate(invalid="ignore"):
        peaks = np.max(clipped, axis=1, keepdims=True)
    valid = np.isfinite(peaks) & (peaks > 0)
    return np.where(valid, clipped / np.where(valid, peaks, 1.0), np.nan)


def cocontraction_index(agonist: ArrayLike, antagonist: ArrayLike, *, normalize: bool = True) -> float:
    """Falconer & Winter (1985) co-contraction index of two profiles, in percent.

    ``normalize`` scales each profile to its own peak first, which makes profiles
    with different amplitude normalizations comparable. Set it to ``False`` only
    when both inputs share one physical scale, such as activations or EMG
    normalized to maximal voluntary contraction. ``NaN`` marks a silent or
    non-finite profile.
    """
    pair = np.vstack([np.asarray(agonist, dtype=float), np.asarray(antagonist, dtype=float)])
    if pair.ndim != 2 or pair.shape[1] < 2:
        raise ValueError("Co-contraction requires two 1-D profiles of equal length with at least two samples.")
    pair = peak_normalize(pair) if normalize else np.clip(pair, 0.0, None)
    if not np.isfinite(pair).all():
        return float("nan")
    total = float(pair.sum())
    if total <= 0:
        return float("nan")
    return 200.0 * float(np.minimum(pair[0], pair[1]).sum()) / total


def variance_accounted_for(patterns: ArrayLike, reconstruction: ArrayLike) -> float:
    """Uncentred VAF, ``1 - SSE / SST``, of a reconstruction."""
    data = np.asarray(patterns, dtype=float)
    model = np.asarray(reconstruction, dtype=float)
    if data.shape != model.shape:
        raise ValueError(f"Patterns and reconstruction differ in shape: {data.shape} and {model.shape}.")
    total = float(np.sum(data**2))
    if total <= 0:
        return float("nan")
    return 1.0 - float(np.sum((data - model) ** 2)) / total


def _nonnegative_matrix(patterns: ArrayLike) -> np.ndarray:
    data = np.asarray(patterns, dtype=float)
    if data.ndim != 2 or min(data.shape) < 1:
        raise ValueError(f"Patterns must have shape (muscles, samples), got {data.shape}.")
    if not np.isfinite(data).all() or np.any(data < 0):
        raise ValueError("Synergy extraction requires finite, non-negative patterns; see peak_normalize.")
    if not np.any(data > 0):
        raise ValueError("Synergy extraction requires at least one positive sample.")
    return data


def extract_synergies(
    patterns: ArrayLike,
    n_synergies: int,
    *,
    n_init: int = NMF_RESTARTS,
    random_state: int = 0,
) -> Synergies:
    """Best-of-``n_init`` NMF of ``(muscles, samples)`` patterns.

    The first initialization is the deterministic NNDSVDa; the others are seeded
    random initializations. Weight columns are scaled to unit norm and the
    activations absorb the scale, so ``weights @ activations`` is unchanged.
    """
    data = _nonnegative_matrix(patterns)
    if not 1 <= n_synergies <= data.shape[0]:
        raise ValueError(f"n_synergies must be between 1 and the {data.shape[0]} muscles, got {n_synergies}.")
    if n_init < 1:
        raise ValueError(f"n_init must be at least 1, got {n_init}.")

    best: tuple[float, np.ndarray, np.ndarray] | None = None
    for attempt in range(n_init):
        model = NMF(
            n_components=n_synergies,
            init="nndsvda" if attempt == 0 else "random",
            solver="cd",
            beta_loss="frobenius",
            max_iter=NMF_MAX_ITER,
            tol=NMF_TOL,
            random_state=random_state + attempt,
        )
        with warnings.catch_warnings():
            # A stopped fit only lowers the VAF it reports; it does not bias it upwards.
            warnings.simplefilter("ignore", ConvergenceWarning)
            weights = model.fit_transform(data)
        error = float(model.reconstruction_err_)
        if best is None or error < best[0]:
            best = (error, weights, model.components_)

    _, weights, activations = best
    norms = np.linalg.norm(weights, axis=0)
    norms[norms == 0] = 1.0
    weights, activations = weights / norms, activations * norms[:, None]
    return Synergies(weights, activations, variance_accounted_for(data, weights @ activations))


def vaf_curve(patterns: ArrayLike, max_synergies: int, **kwargs) -> np.ndarray:
    """VAF for 1 to ``max_synergies`` synergies (capped at the number of muscles)."""
    data = _nonnegative_matrix(patterns)
    upper = min(max_synergies, data.shape[0])
    if upper < 1:
        raise ValueError(f"max_synergies must be at least 1, got {max_synergies}.")
    return np.array([extract_synergies(data, k, **kwargs).vaf for k in range(1, upper + 1)])


def synergies_for_vaf(curve: ArrayLike, threshold: float) -> int | None:
    """Smallest synergy count whose VAF reaches ``threshold``; ``None`` if none does."""
    values = np.asarray(curve, dtype=float)
    reached = np.flatnonzero(values >= threshold)
    return int(reached[0]) + 1 if reached.size else None


def synergy_similarity(weights_a: ArrayLike, weights_b: ArrayLike) -> float:
    """Mean cosine similarity of synergy weights after optimal one-to-one matching.

    Synergies have no natural order, so the pairing that maximises the total
    similarity is found with the Hungarian algorithm before averaging.
    """
    a = np.asarray(weights_a, dtype=float)
    b = np.asarray(weights_b, dtype=float)
    if a.ndim != 2 or a.shape != b.shape:
        raise ValueError(f"Synergy weights must share one (muscles, k) shape, got {a.shape} and {b.shape}.")
    norm_a = np.linalg.norm(a, axis=0)
    norm_b = np.linalg.norm(b, axis=0)
    if np.any(norm_a == 0) or np.any(norm_b == 0) or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return float("nan")
    similarity = (a / norm_a).T @ (b / norm_b)
    rows, columns = linear_sum_assignment(similarity, maximize=True)
    return float(np.mean(similarity[rows, columns]))
