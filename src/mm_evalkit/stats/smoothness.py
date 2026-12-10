"""Movement smoothness of joint-space trajectories: SPARC and LDLJ.

Joint-angle RMSE and waveform correlation are computed on cycles that are
averaged over repetitions. Averaging cancels fluctuations that differ between
repetitions, and a low-amplitude, high-frequency oscillation adds little to an
RMSE. Both scores therefore miss jittery or intermittent movement. Human arm
movements follow smooth, minimum-jerk speed profiles (Flash & Hogan, 1985), and
continuous-control policies trained with reinforcement learning can converge to
bang-bang control (Seyde et al., 2021). Biomechanical user models in HCI add jerk
penalties for the same reason (Fischer et al., 2021; Miazga et al., 2026). This
module scores smoothness on single repetitions, before any averaging.

Both measures are computed from the joint-space movement of the evaluated joints:

* **SPARC** (spectral arc length; Balasubramanian et al., 2012, 2015) is the arc
  length of the normalized Fourier magnitude spectrum of the speed profile, up to
  an adaptive cut-off frequency. It is the primary measure because it is
  insensitive to amplitude and duration and robust to measurement noise.
* **LDLJ** (log dimensionless jerk; Hogan & Sternad, 2009; Balasubramanian et
  al., 2015) is ``-ln(T^3 / v_peak^2 * integral |d^2 v / dt^2|^2 dt)`` of the
  angular-velocity vector. It is invariant to amplitude and duration but
  sensitive to measurement noise, so it complements SPARC.

Values closer to zero are smoother for both measures. The speed profile is the
Euclidean norm of the angular-velocity vector, so joints with a larger range of
motion carry more weight. Both measures are invariant to the angle unit.

The computations call ``monalysa``, the movement-analysis library maintained by
the authors of SPARC.

References
----------
Balasubramanian, S., Melendez-Calderon, A., & Burdet, E. (2012). A robust and
    sensitive metric for quantifying movement smoothness. IEEE Transactions on
    Biomedical Engineering, 59(8), 2126-2136. https://doi.org/10.1109/TBME.2011.2179545
Balasubramanian, S., Melendez-Calderon, A., Roby-Brami, A., & Burdet, E. (2015).
    On the analysis of movement smoothness. Journal of NeuroEngineering and
    Rehabilitation, 12, 112. https://doi.org/10.1186/s12984-015-0090-9
Fischer, F., Bachinski, M., Klar, M., Fleig, A., & Mueller, J. (2021).
    Reinforcement learning control of a biomechanical model of the upper
    extremity. Scientific Reports, 11, 14445. https://doi.org/10.1038/s41598-021-93760-1
Flash, T., & Hogan, N. (1985). The coordination of arm movements: An
    experimentally confirmed mathematical model. Journal of Neuroscience, 5(7),
    1688-1703. https://doi.org/10.1523/JNEUROSCI.05-07-01688.1985
Hogan, N., & Sternad, D. (2009). Sensitivity of smoothness measures to movement
    duration, amplitude, and arrests. Journal of Motor Behavior, 41(6), 529-534.
    https://doi.org/10.3200/35-09-004-RC
Miazga, M. P., Bussmann, H., Oulasvirta, A., & Ebel, P. (2026). Log2Motion:
    Biomechanical motion synthesis from touch logs. CHI 2026.
    https://doi.org/10.1145/3772318.3790773
Seyde, T., Gilitschenski, I., Schwarting, W., Stellato, B., Riedmiller, M.,
    Wulfmeier, M., & Rus, D. (2021). Is bang-bang control all you need? Solving
    continuous control with Bernoulli policies. NeurIPS 2021. arXiv:2111.02552
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from monalysa.quality.smoothness import log_dimensionless_jerk as _monalysa_ldlj
from monalysa.quality.smoothness import sparc as _monalysa_sparc
from numpy.typing import ArrayLike

# Defaults recommended by Balasubramanian et al. (2015) for human movement.
SPARC_PADLEVEL = 4
SPARC_CUTOFF_HZ = 10.0
SPARC_AMPLITUDE_THRESHOLD = 0.05
MIN_SAMPLES = 3


class SmoothnessScores(NamedTuple):
    """SPARC and LDLJ of one movement; values closer to zero are smoother."""

    sparc: float
    ldlj: float


def _validated_trajectory(angles: ArrayLike, fs: float) -> np.ndarray:
    trajectory = np.asarray(angles, dtype=float)
    if trajectory.ndim == 1:
        trajectory = trajectory[:, None]
    if trajectory.ndim != 2 or trajectory.shape[1] == 0:
        raise ValueError(f"Trajectories must have shape (samples,) or (samples, joints), got {trajectory.shape}.")
    if trajectory.shape[0] < MIN_SAMPLES:
        raise ValueError(f"Smoothness requires at least {MIN_SAMPLES} samples, got {trajectory.shape[0]}.")
    if not np.isfinite(trajectory).all():
        raise ValueError("Trajectories must be finite.")
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError(f"fs must be finite and positive, got {fs!r}.")
    return trajectory


def joint_velocity(angles: ArrayLike, fs: float) -> np.ndarray:
    """Central-difference angular velocity ``(samples, joints)`` of a trajectory."""
    trajectory = _validated_trajectory(angles, fs)
    return np.gradient(trajectory, 1.0 / fs, axis=0)


def spectral_arc_length(
    speed: ArrayLike,
    fs: float,
    *,
    padlevel: int = SPARC_PADLEVEL,
    cutoff_hz: float = SPARC_CUTOFF_HZ,
    amplitude_threshold: float = SPARC_AMPLITUDE_THRESHOLD,
) -> float:
    """SPARC of a non-negative speed profile; ``NaN`` when nothing moves."""
    profile = np.asarray(speed, dtype=float)
    if profile.ndim != 1 or profile.size < MIN_SAMPLES:
        raise ValueError(f"SPARC requires a 1-D speed profile with at least {MIN_SAMPLES} samples.")
    if not np.isfinite(profile).all() or np.any(profile < 0):
        raise ValueError("SPARC requires a finite, non-negative speed profile.")
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError(f"fs must be finite and positive, got {fs!r}.")
    if not np.any(profile > 0):
        return float("nan")
    value, _, _ = _monalysa_sparc(profile, fs, padlevel=padlevel, fc=cutoff_hz, amp_th=amplitude_threshold)
    return float(value)


def log_dimensionless_jerk(velocity: ArrayLike, fs: float) -> float:
    """LDLJ of a velocity profile ``(samples,)`` or ``(samples, dims)``.

    ``NaN`` is returned when the peak speed or the jerk cost is zero, where the
    logarithm is undefined.
    """
    profile = _validated_trajectory(velocity, fs)
    if not np.any(np.linalg.norm(profile, axis=1) > 0):
        return float("nan")
    jerk = np.diff(profile, n=2, axis=0)
    if not np.any(jerk):
        return float("nan")
    return float(_monalysa_ldlj(profile, fs, data_type="vel"))


def joint_space_smoothness(angles: ArrayLike, fs: float) -> SmoothnessScores:
    """SPARC of the joint-space speed and LDLJ of the angular-velocity vector."""
    velocity = joint_velocity(angles, fs)
    speed = np.linalg.norm(velocity, axis=1)
    return SmoothnessScores(
        sparc=spectral_arc_length(speed, fs),
        ldlj=log_dimensionless_jerk(velocity, fs),
    )
