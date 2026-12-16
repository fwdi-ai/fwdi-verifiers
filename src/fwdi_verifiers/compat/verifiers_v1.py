"""Zero-rewrite compatibility adapter for upstream Prime `verifiers v1` environments."""

from __future__ import annotations

import hashlib
import importlib
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from fwdi_verifiers.core import (
    Environment,
    Harness,
    RuntimeConfig,
    ScoreResult,
    TaskItem,
    Taskset,
)


class VerifiersV1Adapter:
    """Zero-rewrite adapter wrapping an upstream `verifiers v1` scoring callable."""

    def __init__(self, *, score_fn: Callable[[str, str, dict[str, Any]], float], pass_threshold: float = 0.5) -> None:
        self._score_fn = score_fn
        self._pass_threshold = pass_threshold

    def score(self, task: TaskItem, candidate_output: str, metadata: Mapping[str, Any] | None = None) -> ScoreResult:
        _ = metadata
        raw = float(self._score_fn(task.prompt, candidate_output, dict(task.expected_signals)))
        if not math.isfinite(raw):
            return ScoreResult(
                reward=0.0,
                passed=False,
                checks={"verifiers_v1_finite": False, "verifiers_v1_threshold": False},
                diagnostics=f"verifiers_v1 non-finite score rejected fail-closed (raw={raw!r})",
            )
        clamped = max(0.0, min(1.0, raw))
        passed = clamped >= self._pass_threshold
        return ScoreResult(
            reward=clamped,
            passed=passed,
            checks={"verifiers_v1_finite": True, "verifiers_v1_threshold": passed},
            diagnostics=f"verifiers_v1 score={clamped:.4f}",
        )

    @classmethod
    def wrap_environment(
        cls,
        *,
        slug: str,
        version: str,
        dataset: Sequence[Mapping[str, Any]],
        score_fn: Callable[[str, str, dict[str, Any]], float],
        policy_hash: str,
        pass_threshold: float = 0.5,
    ) -> Environment:
        tasks = tuple(
            TaskItem(
                task_id=str(row.get("id", f"vf-{idx}")),
                prompt=str(row["prompt"]),
                expected_signals=dict(row.get("info", {})),
                slice_tag=str(row.get("slice", "verifiers_v1")),
                partition="test",
            )
            for idx, row in enumerate(dataset)
        )
        return Environment(
            slug=slug,
            version=version,
            taskset=Taskset(name=slug, tasks=tasks, axiom_dataset_policy_hash=policy_hash),
            harness=Harness(name=f"{slug}-vf1", entrypoint="verifiers_v1.run", compat="verifiers_v1"),
            runtime=RuntimeConfig(),
            rubric=cls(score_fn=score_fn, pass_threshold=pass_threshold),
        )


def adapt_verifiers_environment(
    slug: str,
    *,
    version: str = "1.0.0",
    dataset: Sequence[Mapping[str, Any]] | None = None,
    score_fn: Callable[[str, str, dict[str, Any]], float] | None = None,
    policy_hash: str | None = None,
    loader: Callable[[str], Any] | None = None,
) -> Environment:
    """Adapt an upstream `verifiers >= 1.0` environment into a native Forward Environment.

    Accepts either an explicit ``(dataset, score_fn)`` pair or loads via an installed
    ``verifiers.load_environment`` callable (or custom ``loader``).
    """
    resolved_policy = policy_hash or hashlib.sha256(f"verifiers-v1:{slug}@{version}".encode()).hexdigest()
    if dataset is not None and score_fn is not None:
        return VerifiersV1Adapter.wrap_environment(
            slug=slug,
            version=version,
            dataset=dataset,
            score_fn=score_fn,
            policy_hash=resolved_policy,
        )

    env_loader = loader
    if env_loader is None:
        try:
            upstream_mod = importlib.import_module("verifiers")
        except ImportError as exc:
            raise ImportError(
                "Upstream 'verifiers' package is not installed; install `verifiers>=1.0` "
                "or pass explicit `dataset` and `score_fn` arguments."
            ) from exc
        env_loader = getattr(upstream_mod, "load_environment", None)
        if env_loader is None:
            raise AttributeError("Installed 'verifiers' module does not expose `load_environment`.")

    upstream_env = env_loader(slug)
    upstream_dataset = getattr(upstream_env, "dataset", None)
    if upstream_dataset is None:
        raise ValueError(f"Upstream verifiers environment '{slug}' exposes no `dataset` attribute.")

    upstream_rubric = getattr(upstream_env, "rubric", None)

    def _wrapped_score(prompt: str, completion: str, info: dict[str, Any]) -> float:
        if callable(upstream_rubric):
            raw_score: Any = upstream_rubric(prompt, completion, info)
            return float(raw_score)
        if upstream_rubric is not None and hasattr(upstream_rubric, "score"):
            raw_score = upstream_rubric.score(prompt, completion, info)
            return float(raw_score)
        raise ValueError(f"Upstream verifiers environment '{slug}' has no callable rubric.")

    return VerifiersV1Adapter.wrap_environment(
        slug=slug,
        version=version,
        dataset=list(upstream_dataset),
        score_fn=_wrapped_score,
        policy_hash=resolved_policy,
    )
