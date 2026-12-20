"""Enterprise Pack 4: human-gold calibrated judge with automatic Cohen's kappa drift halt (ENG-9289)."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from fwdi_verifiers.core import JudgeCalibrationDriftError, ScoreResult, TaskItem

# Optional model-backed judge callback: (task, candidate_output) -> (reward_0_to_1, passed, diagnostics)
JudgeGraderFn = Callable[[TaskItem, str], tuple[float, bool, str]]


def compute_cohens_kappa(human_labels: Sequence[bool], judge_labels: Sequence[bool]) -> float:
    """Compute Cohen's kappa inter-rater agreement between gold human labels and judge verdicts."""
    if len(human_labels) != len(judge_labels) or not human_labels:
        raise ValueError("human_labels and judge_labels must be non-empty sequences of equal length")
    if any(type(x) is not bool for labels in (human_labels, judge_labels) for x in labels):
        raise ValueError("calibration labels must be boolean")
    n = len(human_labels)
    agree = sum(1 for h, j in zip(human_labels, judge_labels, strict=True) if h == j)
    p_o = agree / n
    p_h_true = sum(1 for h in human_labels if h) / n
    p_j_true = sum(1 for j in judge_labels if j) / n
    p_e = (p_h_true * p_j_true) + ((1.0 - p_h_true) * (1.0 - p_j_true))
    if p_e >= 1.0:
        raise JudgeCalibrationDriftError("Calibration halted: Cohen's kappa undefined for constant labels")
    return (p_o - p_e) / (1.0 - p_e)


class CalibratedJudgeVerifier:
    """Human-gold calibrated judge failing closed unless Cohen's kappa meets ``min_kappa``."""

    def __init__(
        self,
        *,
        min_kappa: float = 0.70,
        human_labels: Sequence[bool] | None = None,
        judge_labels: Sequence[bool] | None = None,
        judge_fn: JudgeGraderFn | None = None,
    ) -> None:
        if not 0.0 <= min_kappa <= 1.0:
            raise ValueError("min_kappa must be between zero and one")
        self.min_kappa = min_kappa
        self._default_human_labels = tuple(human_labels) if human_labels is not None else None
        self._default_judge_labels = tuple(judge_labels) if judge_labels is not None else None
        self._judge_fn = judge_fn

    def assert_calibrated(self, *, human_labels: Sequence[bool], judge_labels: Sequence[bool]) -> float:
        kappa = compute_cohens_kappa(human_labels, judge_labels)
        if kappa < self.min_kappa:
            raise JudgeCalibrationDriftError(
                f"Judge calibration halted: Cohen's kappa {kappa:.3f} < required floor {self.min_kappa:.3f}"
            )
        return kappa

    def score(self, task: TaskItem, candidate_output: str, metadata: Mapping[str, Any] | None = None) -> ScoreResult:
        meta = metadata or {}
        if self._default_human_labels is not None and self._default_judge_labels is not None:
            raw_human = list(self._default_human_labels)
            raw_judge = list(self._default_judge_labels)
        elif "human_labels" in meta and "judge_labels" in meta:
            raw_human = list(meta["human_labels"])
            raw_judge = list(meta["judge_labels"])
        else:
            raise JudgeCalibrationDriftError(
                "Judge calibration evidence (both human_labels and judge_labels) is required before scoring."
            )
        kappa = self.assert_calibrated(human_labels=raw_human, judge_labels=raw_judge)
        judge_fn = self._judge_fn
        if judge_fn is not None:
            raw_reward, passed, diag = judge_fn(task, candidate_output)
            if not math.isfinite(raw_reward) or not 0 <= raw_reward <= 1 or type(passed) is not bool:
                raise ValueError("Judge returned an invalid reward or verdict")
            reward = round(float(raw_reward), 4)
            return ScoreResult(
                reward=reward,
                passed=bool(passed),
                checks={"kappa_calibrated": kappa >= self.min_kappa, "rubric_met": bool(passed)},
                diagnostics=f"kappa={kappa:.3f} judge={diag}",
            )
        required_keywords = [str(k).lower() for k in task.expected_signals.get("rubric_keywords", [])]
        lower_out = candidate_output.lower()
        hits = sum(1 for kw in required_keywords if kw in lower_out)
        ratio = (hits / len(required_keywords)) if required_keywords else 0.0
        passed = ratio >= 0.75
        return ScoreResult(
            reward=round(ratio, 4),
            passed=passed,
            checks={"kappa_calibrated": kappa >= self.min_kappa, "rubric_met": passed},
            diagnostics=f"kappa={kappa:.3f} keyword_ratio={ratio:.3f}",
        )
