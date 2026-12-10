"""Co-contraction, muscle synergies, and movement smoothness for gait analyses.

The rationale and references for each measure are in
:mod:`mm_evalkit.stats.muscle_coordination` and :mod:`mm_evalkit.stats.smoothness`.
Each measure uses the unit that the human data provide:

* Co-contraction and synergies use the subject-mean activation profile of each
  policy subject and the subject-mean EMG profile of the matching human subject.
  Both are peak-normalized per muscle, so neither the unknown EMG amplitude
  reference nor the activation scale enters the comparison. A population-only
  dataset scores the policy population profile against every human subject.
* Synergy weights are compared at one synergy count for all profiles: the median
  count that reaches :data:`VAF_THRESHOLD` over the human subjects of the
  current selection. The human-to-human similarity is the reference band.
* Smoothness uses the raw rollout joint trajectories of every retained gait
  cycle at the rollout ``dt``. The reference is the trajectory the policy tracked
  over the same frames. Phase-normalized cycles are not used because their linear
  interpolation adds high-frequency content of its own.

Every value is written to ``motor_control_metrics.csv``. Subject-based analyses
also write ``motor_control_tests.csv`` with paired Wilcoxon signed-rank tests of
the policy against the matching human or tracked reference, Holm-corrected over
all tests of one policy.

A non-significant Wilcoxon test does not show that a policy matches the reference.
Each test row therefore also carries a paired equivalence test (two one-sided
Wilcoxon signed-rank tests, TOST, :func:`mm_evalkit.stats.wilcoxon.paired_equivalence`).
The equivalence bound is :data:`EQUIVALENCE_SD_FRACTION` times the sample standard
deviation (ddof=1) of the reference values of that comparison: the human values, the
tracked-reference smoothness values, or the human-human similarity values. This bound
is a convention. A smaller fraction demands a closer match and yields fewer
equivalent results, a larger fraction yields more, so the fraction changes the
conclusion and must be reported with it. ``p_tost_holm`` is Holm-corrected over the
TOST p-values of one policy, and ``equivalent`` means ``p_tost_holm < 0.05``.

* Schuirmann, D. J. (1987). A comparison of the two one-sided tests procedure and the
  power approach for assessing the equivalence of average bioavailability. Journal of
  Pharmacokinetics and Biopharmaceutics, 15, 657-680.
  https://doi.org/10.1007/BF01068419
* Lakens, D. (2017). Equivalence tests: a practical primer for t tests, correlations,
  and meta-analyses. Social Psychological and Personality Science, 8, 355-362.
  https://doi.org/10.1177/1948550617697177
* Lakens, D., Scheel, A. M., & Isager, P. M. (2018). Equivalence testing for
  psychological research: a tutorial. Advances in Methods and Practices in
  Psychological Science, 1, 259-269. https://doi.org/10.1177/2515245918770963
"""

from __future__ import annotations

import csv
import math
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np

from mm_evalkit.stats.muscle_coordination import (
    Synergies,
    cocontraction_index,
    extract_synergies,
    peak_normalize,
    synergies_for_vaf,
    synergy_similarity,
)
from mm_evalkit.stats.smoothness import joint_space_smoothness
from mm_evalkit.stats.wilcoxon import holm_correction, paired_equivalence, paired_wilcoxon

from .numerics import finite_mean
from .state import GaitAnalysis, PolicyRun

# Agonist-antagonist pairs: ankle dorsiflexor against plantarflexors, and the
# lateral and medial quadriceps-hamstring pairs of Lewek et al. (2004).
COCONTRACTION_PAIRS = (
    ("tibant_r", "soleus_r"),
    ("tibant_r", "gasmed_r"),
    ("vaslat_r", "bflh_r"),
    ("vasmed_r", "semiten_r"),
    ("vasmed_r", "semimem_r"),
)
MAX_SYNERGIES = 6
VAF_THRESHOLD = 0.90
EQUIVALENCE_SD_FRACTION = 0.5
EQUIVALENCE_ALPHA = 0.05
# Rollout joint arrays start with six root coordinates (see policy_data and loading).
ROOT_COORDINATES = 6

METRICS_FILE = "motor_control_metrics.csv"
TESTS_FILE = "motor_control_tests.csv"
METRIC_FIELDS = ("policy_id", "label", "scope", "metric", "channel", "unit", "unit_id", "value")
TEST_FIELDS = (
    "policy_id",
    "label",
    "metric",
    "channel",
    "comparison",
    "n",
    "n_nonzero",
    "median_policy",
    "median_reference",
    "median_diff",
    "W",
    "p",
    "p_holm",
    "effect_size",
    "equivalence_bound",
    "p_tost",
    "p_tost_holm",
    "equivalent",
    "note",
)

SynergySet = list[Synergies] | None


def available_pairs(muscle_names: Iterable[str]) -> tuple[tuple[str, str], ...]:
    """The configured antagonist pairs whose two muscles are both evaluated."""
    names = set(muscle_names)
    return tuple(pair for pair in COCONTRACTION_PAIRS if pair[0] in names and pair[1] in names)


def _pair_label(pair: tuple[str, str]) -> str:
    return f"{pair[0]}-{pair[1]}"


def _cocontraction(profile: np.ndarray, muscle_names: tuple[str, ...], pairs) -> dict[str, float]:
    index = {name: i for i, name in enumerate(muscle_names)}
    return {_pair_label(pair): cocontraction_index(profile[index[pair[0]]], profile[index[pair[1]]]) for pair in pairs}


def _synergies(profile: np.ndarray) -> SynergySet:
    """Synergies for 1..MAX_SYNERGIES of one profile; ``None`` if a muscle is silent."""
    patterns = peak_normalize(profile)
    if not np.isfinite(patterns).all():
        return None
    upper = min(MAX_SYNERGIES, patterns.shape[0])
    return [extract_synergies(patterns, k) for k in range(1, upper + 1)]


def _synergy_count(synergies: SynergySet) -> int | None:
    return None if synergies is None else synergies_for_vaf([s.vaf for s in synergies], VAF_THRESHOLD)


def reference_synergy_count(human: Mapping[int, SynergySet]) -> int | None:
    """Median human synergy count, rounded up; an unreached threshold counts as the maximum."""
    counts = []
    for synergies in human.values():
        if synergies is not None:
            count = _synergy_count(synergies)
            counts.append(len(synergies) if count is None else count)
    return math.ceil(float(np.median(counts))) if counts else None


def _weights(synergies: SynergySet, k: int | None) -> np.ndarray | None:
    if synergies is None or k is None or k > len(synergies):
        return None
    return synergies[k - 1].weights


def _row(run: PolicyRun | None, scope: str, metric: str, channel: str, unit: str, unit_id, value) -> dict:
    return {
        "policy_id": "" if run is None else run.policy.id,
        "label": "Human" if run is None else run.label,
        "scope": scope,
        "metric": metric,
        "channel": channel,
        "unit": unit,
        "unit_id": str(unit_id),
        "value": float(value) if value is not None else float("nan"),
    }


def _coordination_rows(run, scope, unit, unit_id, cci: dict[str, float], synergies: SynergySet) -> list[dict]:
    rows = [_row(run, scope, "cocontraction_index", channel, unit, unit_id, value) for channel, value in cci.items()]
    if synergies is not None:
        rows += [
            _row(run, scope, "synergy_vaf", f"k={k}", unit, unit_id, s.vaf) for k, s in enumerate(synergies, start=1)
        ]
    count = _synergy_count(synergies)
    rows.append(_row(run, scope, "synergy_count_vaf90", "all_muscles", unit, unit_id, count))
    return rows


def _policy_profiles(analysis: GaitAnalysis, run: PolicyRun) -> tuple[str, dict]:
    """Subject-mean profiles keyed by subject, or the population profile."""
    per_subject = run.profiles.per_subject_muscle
    if analysis.subject_based and per_subject:
        selected = set(analysis.human.subjects)
        return "subject_matched", {int(s): p for s, p in per_subject.items() if int(s) in selected}
    return "population", {"population": run.profiles.avg_muscle_gaits}


def _cycle_smoothness(analysis: GaitAnalysis, run: PolicyRun) -> dict:
    """Policy and tracked-reference smoothness of every selected raw gait cycle."""
    selected = set(analysis.human.subjects) if analysis.subject_based else None
    columns = np.asarray(analysis.channels.joint_indices_myo) + ROOT_COORDINATES
    scores: dict = {}
    if not any(record["reason"] == "ok" and record["gait_indexes"] for record in run.episode_gait_records):
        return scores
    with np.load(run.policy.trajectory_path, allow_pickle=False) as archive:
        fs = 1.0 / float(np.asarray(archive["dt"]).item())
        for record in run.episode_gait_records:
            if record["reason"] != "ok":
                continue
            unit = "population" if selected is None else record["subject_id"]
            if selected is not None and unit not in selected:
                continue
            episode = record["episode"]
            policy = np.asarray(archive[f"episode_{episode}_joint_positions"])[:, columns]
            reference = np.asarray(archive[f"episode_{episode}_traj_qpos"])[:, columns]
            for position, (start, end) in enumerate(record["gait_indexes"]):
                if analysis.gait_position is not None and position != analysis.gait_position:
                    continue
                scores.setdefault(unit, []).append(
                    (
                        joint_space_smoothness(policy[start:end], fs),
                        joint_space_smoothness(reference[start:end], fs),
                    )
                )
    return scores


def _smoothness_rows(run: PolicyRun, scope: str, scores: dict) -> list[dict]:
    rows = []
    unit = "subject" if scope == "subject_matched" else "population"
    for unit_id, cycles in scores.items():
        for metric in ("sparc", "ldlj"):
            policy = finite_mean([getattr(policy, metric) for policy, _ in cycles])
            reference = finite_mean([getattr(reference, metric) for _, reference in cycles])
            rows.append(_row(run, scope, f"smoothness_{metric}", "joint_space", unit, unit_id, policy))
            rows.append(_row(run, "reference", f"smoothness_{metric}", "joint_space", unit, unit_id, reference))
    return rows


def compute_motor_control_rows(analysis: GaitAnalysis) -> list[dict]:
    """Every co-contraction, synergy, and smoothness value of the current selection."""
    muscles = tuple(analysis.channels.muscle_names)
    pairs = available_pairs(muscles)
    human = analysis.human
    human_profiles = {int(subject): human.muscle_data[pos] for pos, subject in enumerate(human.subjects)}
    human_synergies = {subject: _synergies(profile) for subject, profile in human_profiles.items()}
    k_ref = reference_synergy_count(human_synergies)
    weights = {subject: _weights(s, k_ref) for subject, s in human_synergies.items()}

    rows = []
    for subject, profile in human_profiles.items():
        cci = _cocontraction(profile, muscles, pairs)
        rows += _coordination_rows(None, "human", "subject", subject, cci, human_synergies[subject])
    subjects = list(human_profiles)
    for i, first in enumerate(subjects):
        for second in subjects[i + 1 :]:
            if weights[first] is not None and weights[second] is not None:
                value = synergy_similarity(weights[first], weights[second])
                channel = f"k={k_ref}"
                rows.append(
                    _row(None, "human_human", "synergy_similarity", channel, "subject_pair", f"{first}-{second}", value)
                )

    for run in analysis.policies:
        scope, profiles = _policy_profiles(analysis, run)
        for unit_id, profile in profiles.items():
            synergies = _synergies(profile)
            unit = "subject" if scope == "subject_matched" else "population"
            rows += _coordination_rows(run, scope, unit, unit_id, _cocontraction(profile, muscles, pairs), synergies)
            policy_weights = _weights(synergies, k_ref)
            if policy_weights is None:
                continue
            targets = [unit_id] if scope == "subject_matched" else subjects
            for subject in targets:
                if weights.get(subject) is not None:
                    value = synergy_similarity(policy_weights, weights[subject])
                    rows.append(_row(run, scope, "synergy_similarity", f"k={k_ref}", "subject", subject, value))
        rows += _smoothness_rows(run, scope, _cycle_smoothness(analysis, run))
    return rows


def _values(rows, policy_id: str, scope: str, metric: str, channel: str) -> dict[str, float]:
    return {
        row["unit_id"]: row["value"]
        for row in rows
        if row["policy_id"] == policy_id
        and row["scope"] == scope
        and row["metric"] == metric
        and row["channel"] == channel
    }


def _between_subject_similarity(rows) -> dict[str, float]:
    """Mean human-to-human synergy similarity of each subject to every other subject."""
    totals: dict[str, list[float]] = {}
    for row in rows:
        if row["scope"] == "human_human":
            for subject in row["unit_id"].split("-"):
                totals.setdefault(subject, []).append(row["value"])
    return {subject: finite_mean(values) for subject, values in totals.items()}


def _equivalence_bound(reference_values) -> float:
    """Convention bound: :data:`EQUIVALENCE_SD_FRACTION` times the reference SD (ddof=1)."""
    values = np.asarray(reference_values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return float("nan")
    return EQUIVALENCE_SD_FRACTION * float(np.std(values, ddof=1))


def compute_motor_control_tests(analysis: GaitAnalysis, rows: list[dict]) -> list[dict]:
    """Paired Wilcoxon and equivalence tests of each policy against its matched reference, per subject."""
    if not analysis.subject_based:
        return []
    comparisons = [
        *(
            ("cocontraction_index", _pair_label(pair), "human")
            for pair in available_pairs(analysis.channels.muscle_names)
        ),
        ("synergy_vaf", "k=1", "human"),
        ("synergy_count_vaf90", "all_muscles", "human"),
        ("smoothness_sparc", "joint_space", "reference"),
        ("smoothness_ldlj", "joint_space", "reference"),
    ]
    between = _between_subject_similarity(rows)
    tests = []
    for run in analysis.policies:
        policy_tests = []
        for metric, channel, reference_scope in comparisons:
            policy = _values(rows, run.policy.id, "subject_matched", metric, channel)
            reference_id = "" if reference_scope == "human" else run.policy.id
            reference = _values(rows, reference_id, reference_scope, metric, channel)
            policy_tests.append((metric, channel, f"policy vs {reference_scope}", policy, reference))
        similarity = [
            row for row in rows if row["policy_id"] == run.policy.id and row["metric"] == "synergy_similarity"
        ]
        if similarity:
            channel = similarity[0]["channel"]
            policy = {row["unit_id"]: row["value"] for row in similarity}
            policy_tests.append(("synergy_similarity", channel, "policy-human vs human-human", policy, between))
        for metric, channel, comparison, policy, reference in policy_tests:
            units = sorted(set(policy) & set(reference))
            policy_values = [policy[u] for u in units]
            reference_values = [reference[u] for u in units]
            result = paired_wilcoxon(policy_values, reference_values)
            equivalence = paired_equivalence(policy_values, reference_values, _equivalence_bound(reference_values))
            tests.append(
                {
                    "policy_id": run.policy.id,
                    "label": run.label,
                    "metric": metric,
                    "channel": channel,
                    "comparison": comparison,
                    "n": result["n"],
                    "n_nonzero": result["n_nonzero"],
                    "median_policy": result["median_a"],
                    "median_reference": result["median_b"],
                    "median_diff": result["median_diff"],
                    "W": result["W"],
                    "p": result["p"],
                    "p_holm": float("nan"),
                    "effect_size": result["effect_size"],
                    "equivalence_bound": equivalence["bound"],
                    "p_tost": equivalence["p_tost"],
                    "p_tost_holm": float("nan"),
                    "equivalent": False,
                    "note": result["note"],
                }
            )
        policy_rows = [test for test in tests if test["policy_id"] == run.policy.id]
        for test, corrected in zip(policy_rows, holm_correction([t["p"] for t in policy_rows]), strict=True):
            test["p_holm"] = float(corrected)
        tost_holm = holm_correction([t["p_tost"] for t in policy_rows])
        for test, corrected in zip(policy_rows, tost_holm, strict=True):
            test["p_tost_holm"] = float(corrected)
            test["equivalent"] = bool(corrected < EQUIVALENCE_ALPHA)
    return tests


def _write(path: Path, fields, rows) -> Path:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _print_summary(analysis: GaitAnalysis, rows: list[dict]) -> None:
    print("\n  Motor control (mean over units; human or tracked reference in brackets):")
    for run in analysis.policies:
        print(f"    {run.label.replace(chr(10), ' ')}:")
        keys = sorted({(r["metric"], r["channel"]) for r in rows if r["policy_id"] == run.policy.id})
        for metric, channel in keys:
            if metric == "synergy_similarity":
                reference_scope, reference_id = "human_human", ""
            elif metric.startswith("smoothness"):
                reference_scope, reference_id = "reference", run.policy.id
            else:
                reference_scope, reference_id = "human", ""
            scope = "population" if not analysis.subject_based else "subject_matched"
            policy = finite_mean(list(_values(rows, run.policy.id, scope, metric, channel).values()))
            reference = finite_mean(list(_values(rows, reference_id, reference_scope, metric, channel).values()))
            print(f"      {metric:22s} {channel:22s} {policy:8.3f} [{reference:8.3f}]")


def write_motor_control_metrics(analysis: GaitAnalysis) -> tuple[Path, Path | None]:
    """Compute, print, and write the motor-control metrics and their paired tests."""
    rows = compute_motor_control_rows(analysis)
    _print_summary(analysis, rows)
    metrics_path = _write(Path(analysis.plots_dir) / METRICS_FILE, METRIC_FIELDS, rows)
    tests = compute_motor_control_tests(analysis, rows)
    tests_path = _write(Path(analysis.plots_dir) / TESTS_FILE, TEST_FIELDS, tests) if tests else None
    return metrics_path, tests_path
