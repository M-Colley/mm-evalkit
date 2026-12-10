"""Muscle fatigue of policy rollouts with the 3CC-r model of MyoSuite.

Why it matters. Sustained effort limits how long a movement can continue. In
HCI ergonomics, fatigue predicts endurance time and the cost of repeated
interaction (Cheema et al., 2020). MuscleMimic policies drive the same muscle
actuators as MyoSuite. The 3CC-r model of the ``myo-sim`` package therefore
links the rollout activations to the fatigue simulations of MyoSuite.

Computation. Each muscle has three compartments: active (MA), fatigued (MF),
and resting (MR), with MA + MF + MR = 1. The controller drives MA toward the
target load TL. MA turns into MF at the rate F and MF recovers into MR at the
rate R. The recovery rate is multiplied by r at rest (Xia and Frey Law, 2008;
Frey-Law et al., 2012; Looft et al., 2018). F, R, and r come from the
functional muscle group of each muscle (Rakshit et al., 2021) through
:class:`myo_sim.physics.fatigue.CumulativeFatigue` with its default settings
(no sex-specific rows, rest threshold 0.01).

The model is the MyoFullBody MuJoCo model of ``musclemimic_models``. The
columns of ``episode_{e}_muscle_activations`` follow
:data:`~mm_evalkit.workflows.gait.channels.muscle_names_myo`. These names select
the actuators, so the 354 exported muscles map one to one to model actuators.
The actuator time constants come from the model.

The archive stores no commanded excitation. The target load is therefore the
exported MuJoCo activation state, which lags the command through the
activation dynamics. This approximates the commanded load and slightly
underestimates its fast changes. Every control step of the whole episode is
stepped at the archive ``dt``, from a fresh state (MF = 0) per episode. The
activation phase (pre or post step) shifts the series by one step, which
changes the result negligibly.

Per episode the module writes the final MF of every muscle and of every gait
muscle in ``analysis.channels.muscle_names``, the mean final MF over all
muscles, its rate per second of episode time (``mf_rate``), and the mean
activation over muscles and time. Subject-based analyses average the episodes
of each subject. Other analyses average all episodes into one population value.

Limitations.

* No human comparison is made. Gait120 EMG is peak-normalized and has no scaling
  to percent of maximum voluntary contraction (%MVC), so it cannot drive 3CC-r.
* The fatigue parameters come from isometric contractions of single joints.
  Their transfer to walking is untested.
* The exported activation replaces the commanded excitation.
* Walking episodes are short relative to the fatigue time scales (minutes), so
  the values rank policies and muscles. They are not endurance predictions.

Requires the optional extra ``fatigue`` (``pip install "mm-evalkit[fatigue]"``),
because ``myo-sim`` requires ``mujoco<4``.

References.

* Xia and Frey Law (2008). A theoretical approach for modeling peripheral muscle
  fatigue and recovery. J Biomech. doi:10.1016/j.jbiomech.2008.07.013
* Frey-Law, Looft and Heitsman (2012). A three-compartment muscle fatigue model
  accurately predicts joint-specific maximum endurance times for sustained
  isometric tasks. J Biomech. doi:10.1016/j.jbiomech.2012.04.018
* Looft, Herkert and Frey-Law (2018). Modification of a three-compartment muscle
  fatigue model to predict peak torque decline during intermittent tasks.
  J Biomech. doi:10.1016/j.jbiomech.2018.06.005
* Rakshit, Xiang and Yang (2021). Functional muscle group- and sex-specific
  parameters for a three-compartment controller muscle fatigue model applied to
  isometric contractions. J Biomech. doi:10.1016/j.jbiomech.2021.110695
* Cheema et al. (2020). Predicting mid-air interaction movements and fatigue
  using deep reinforcement learning. CHI 2020. doi:10.1145/3313831.3376701
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .channels import muscle_names_myo
from .numerics import finite_mean
from .state import GaitAnalysis, PolicyRun

FATIGUE_FILE = "fatigue_metrics.csv"
FIELDS = ("policy_id", "label", "scope", "metric", "channel", "unit_id", "value")
MODEL_NAME = "myofullbody"
INSTALL_HINT = 'Fatigue metrics need the optional extra: pip install "mm-evalkit[fatigue]"'
ALL_MUSCLES = "all_muscles"


def _import_fatigue_model():
    """The 3CC-r class of myo-sim, imported on demand."""
    from myo_sim.physics.fatigue import CumulativeFatigue

    return CumulativeFatigue


def _load_model():
    """The MyoFullBody MuJoCo model that the rollouts were generated with."""
    import mujoco
    from musclemimic_models import get_xml_path

    return mujoco.MjModel.from_xml_path(str(get_xml_path(MODEL_NAME)))


def episode_fatigue(tracker, activations: np.ndarray, dt: float) -> np.ndarray:
    """Final fatigued fraction MF of every muscle after stepping the whole episode.

    The tracker is reset first, so each episode starts rested.
    """
    tracker.reset()
    for target_load in np.asarray(activations, dtype=float):
        tracker.compute_act(target_load, dt=dt)
    return np.array(tracker.MF, dtype=float)


def _row(run: PolicyRun, scope: str, metric: str, channel: str, unit_id, value) -> dict:
    return {
        "policy_id": run.policy.id,
        "label": run.label,
        "scope": scope,
        "metric": metric,
        "channel": channel,
        "unit_id": str(unit_id),
        "value": float(value),
    }


def _episode_metrics(analysis: GaitAnalysis, final_mf: np.ndarray, activations: np.ndarray, dt: float) -> dict:
    """Scalar metrics of one episode, keyed by (metric, channel)."""
    duration = len(activations) * dt
    mean_mf = float(np.mean(final_mf))
    metrics = {
        ("mean_final_mf", ALL_MUSCLES): mean_mf,
        ("mf_rate", ALL_MUSCLES): mean_mf / duration,
        ("mean_activation", ALL_MUSCLES): float(np.mean(activations)),
    }
    for name, index in zip(analysis.channels.muscle_names, analysis.channels.muscle_indices_myo, strict=True):
        metrics[("final_mf", name)] = float(final_mf[index])
    return metrics


def _run_metrics(analysis: GaitAnalysis, run: PolicyRun, tracker) -> dict:
    """Episode metrics of the selected episodes, grouped by subject or population."""
    selected = set(analysis.human.subjects) if analysis.subject_based else None
    grouped: dict = {}
    with np.load(run.policy.trajectory_path, allow_pickle=False) as archive:
        dt = float(np.asarray(archive["dt"]).item())
        for record in run.episode_gait_records:
            if record["reason"] != "ok":
                continue
            unit = "population" if selected is None else record["subject_id"]
            if selected is not None and unit not in selected:
                continue
            activations = np.asarray(archive[f"episode_{record['episode']}_muscle_activations"], dtype=float)
            final_mf = episode_fatigue(tracker, activations, dt)
            grouped.setdefault(unit, []).append(_episode_metrics(analysis, final_mf, activations, dt))
    return grouped


def compute_fatigue_rows(analysis: GaitAnalysis) -> list[dict]:
    """Every fatigue value of the current selection; needs myo-sim and musclemimic-models."""
    fatigue_class = _import_fatigue_model()
    tracker = fatigue_class(_load_model(), frame_skip=1, muscles=list(muscle_names_myo))
    scope = "subject" if analysis.subject_based else "population"
    rows = []
    for run in analysis.policies:
        for unit_id, episodes in _run_metrics(analysis, run, tracker).items():
            for metric, channel in episodes[0]:
                value = finite_mean([episode[(metric, channel)] for episode in episodes])
                rows.append(_row(run, scope, metric, channel, unit_id, value))
    return rows


def _write(path: Path, fields, rows) -> Path:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _print_summary(analysis: GaitAnalysis, rows: list[dict]) -> None:
    print("\n  Muscle fatigue, 3CC-r (mean over units):")
    for run in analysis.policies:
        print(f"    {run.label.replace(chr(10), ' ')}:")
        for metric in ("mean_final_mf", "mf_rate", "mean_activation"):
            values = [
                r["value"]
                for r in rows
                if r["policy_id"] == run.policy.id and r["metric"] == metric and r["channel"] == ALL_MUSCLES
            ]
            print(f"      {metric:16s} {finite_mean(values):10.5f}")


def write_fatigue_metrics(analysis: GaitAnalysis) -> Path | None:
    """Compute, print, and write the fatigue metrics; ``None`` if myo-sim is missing."""
    try:
        _import_fatigue_model()
    except ImportError:
        print(f"\n  {INSTALL_HINT}")
        return None
    rows = compute_fatigue_rows(analysis)
    _print_summary(analysis, rows)
    return _write(Path(analysis.plots_dir) / FATIGUE_FILE, FIELDS, rows)
