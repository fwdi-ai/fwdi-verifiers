"""Zero-rewrite compatibility adapter for upstream Prime `verifiers` (`verifiers.v1`) environments."""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import importlib
import itertools
import math
import re
import threading
from collections.abc import Callable, Coroutine, Iterable, Mapping, Sequence
from typing import Any, TypeVar

from fwdi_verifiers.core import (
    Environment,
    Harness,
    RuntimeConfig,
    ScoreResult,
    TaskItem,
    Taskset,
)

SUPPORTED_VERIFIERS_SPEC = "verifiers>=0.4.0,<1.0"
_NON_FINITE_REWARD_RE = re.compile(r"^reward .+ must be finite, got ")

_T = TypeVar("_T")


def _run_coro_sync(coro: Coroutine[Any, Any, _T]) -> _T:
    """Execute a coroutine synchronously whether or not an event loop is already running in this thread."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    ctx = contextvars.copy_context()
    outcome: list[_T] = []
    failure: list[BaseException] = []

    def _runner() -> None:
        try:
            outcome.append(ctx.run(asyncio.run, coro))
        except BaseException as exc:  # noqa: BLE001
            failure.append(exc)

    thread = threading.Thread(target=_runner, daemon=True)
    thread.start()
    thread.join()
    if failure:
        raise failure[0]
    return outcome[0]


def _validate_pass_threshold(pass_threshold: float) -> float:
    threshold = float(pass_threshold)
    if not math.isfinite(threshold):
        raise ValueError(f"`pass_threshold` must be finite, got {pass_threshold!r}.")
    return threshold


def _score_to_result(
    raw: float,
    *,
    pass_threshold: float,
    extra_checks: Mapping[str, bool] | None = None,
    extra_metrics: Mapping[str, int | float] | None = None,
) -> ScoreResult:
    if not math.isfinite(raw):
        return ScoreResult(
            reward=0.0,
            passed=False,
            checks={"verifiers_v1_finite": False, "verifiers_v1_threshold": False},
            diagnostics=f"verifiers_v1 non-finite score rejected fail-closed (raw={raw!r})",
        )
    passed = raw >= pass_threshold
    clamped = max(0.0, min(1.0, raw))
    checks: dict[str, bool] = {"verifiers_v1_finite": True, "verifiers_v1_threshold": passed}
    if extra_checks:
        checks.update(extra_checks)
    metrics: dict[str, int | float] = {"raw_reward": raw}
    if extra_metrics:
        metrics.update(extra_metrics)
    diag = (
        f"verifiers_v1 score={clamped:.4f}" if clamped == raw else f"verifiers_v1 score={clamped:.4f} (raw={raw:.4f})"
    )
    return ScoreResult(
        reward=clamped,
        passed=passed,
        checks=checks,
        diagnostics=diag,
        metrics=metrics,
    )


class VerifiersV1Adapter:
    """Zero-rewrite adapter wrapping an upstream `verifiers` scoring callable or `verifiers.v1.Task` map."""

    def __init__(
        self,
        *,
        score_fn: Callable[[str, str, dict[str, Any]], float] | None = None,
        task_scorer: Callable[[TaskItem, str, Mapping[str, Any] | None], ScoreResult] | None = None,
        pass_threshold: float = 0.5,
    ) -> None:
        if (score_fn is None) == (task_scorer is None):
            raise ValueError("VerifiersV1Adapter requires exactly one of `score_fn` or `task_scorer`.")
        self._score_fn = score_fn
        self._task_scorer = task_scorer
        self._pass_threshold = _validate_pass_threshold(pass_threshold)

    def score(self, task: TaskItem, candidate_output: str, metadata: Mapping[str, Any] | None = None) -> ScoreResult:
        if self._task_scorer is not None:
            return self._task_scorer(task, candidate_output, metadata)
        assert self._score_fn is not None
        _ = metadata
        raw = float(self._score_fn(task.prompt, candidate_output, dict(task.expected_signals)))
        return _score_to_result(raw, pass_threshold=self._pass_threshold)

    @classmethod
    def wrap_environment(
        cls,
        *,
        slug: str,
        version: str,
        dataset: Iterable[Mapping[str, Any]],
        score_fn: Callable[[str, str, dict[str, Any]], float],
        policy_hash: str,
        pass_threshold: float = 0.5,
        max_tasks: int | None = None,
    ) -> Environment:
        if max_tasks is not None and max_tasks < 1:
            raise ValueError("`max_tasks` must be >= 1 when specified.")
        bounded_rows = itertools.islice(dataset, max_tasks) if max_tasks is not None else dataset
        tasks = tuple(
            TaskItem(
                task_id=str(row.get("id", f"vf-{idx}")),
                prompt=str(row["prompt"]),
                expected_signals=dict(row.get("info", {})),
                slice_tag=str(row.get("slice", "verifiers_v1")),
                partition="test",
            )
            for idx, row in enumerate(bounded_rows)
        )
        return Environment(
            slug=slug,
            version=version,
            taskset=Taskset(name=slug, tasks=tasks, axiom_dataset_policy_hash=policy_hash),
            harness=Harness(name=f"{slug}-vf1", entrypoint="verifiers_v1.run", compat="verifiers_v1"),
            runtime=RuntimeConfig(),
            rubric=cls(score_fn=score_fn, pass_threshold=pass_threshold),
        )


def _parse_v1_slug(slug: str) -> tuple[str | None, str]:
    cleaned = slug.strip()
    if "+" in cleaned:
        env_id, taskset_id = cleaned.split("+", 1)
        return (env_id.strip() or None), taskset_id.strip()
    return None, cleaned


def _build_v1_env_config(
    v1_mod: Any,
    slug: str,
    env_config: Any = None,
) -> Any:
    """Resolve an upstream `verifiers.v1.EnvConfig` from a slug (`taskset_id` or `env_id+taskset_id`) or config."""
    env_config_cls = getattr(v1_mod, "EnvConfig", None)
    resolve_fn = getattr(v1_mod, "resolve_env_config", None)
    slug_env_id, slug_taskset_id = _parse_v1_slug(slug)

    raw: Any
    if env_config is None:
        raw = {"taskset": {"id": slug_taskset_id}}
        if slug_env_id:
            raw["id"] = slug_env_id
    elif isinstance(env_config, Mapping):
        raw = dict(env_config)
        if not raw.get("id") and slug_env_id:
            raw["id"] = slug_env_id
        taskset_val = raw.get("taskset")
        if taskset_val is None:
            raw["taskset"] = {"id": slug_taskset_id}
        elif isinstance(taskset_val, Mapping):
            if not taskset_val.get("id"):
                raw["taskset"] = {**taskset_val, "id": slug_taskset_id}
        elif not getattr(taskset_val, "id", None):
            copy_fn = getattr(taskset_val, "model_copy", None)
            raw["taskset"] = copy_fn(update={"id": slug_taskset_id}) if callable(copy_fn) else {"id": slug_taskset_id}
    elif env_config_cls is not None and isinstance(env_config, env_config_cls):
        existing_id = getattr(env_config, "id", None)
        ts_obj = getattr(env_config, "taskset", None)
        ts_id = getattr(ts_obj, "id", None) if ts_obj is not None else None
        needs_id = not existing_id and bool(slug_env_id)
        needs_ts_id = ts_obj is None or not ts_id
        if needs_id or needs_ts_id or type(env_config) is env_config_cls:
            dumped_cfg: dict[str, Any] = dict(env_config.model_dump(exclude_unset=True))
            if existing_id:
                dumped_cfg["id"] = existing_id
            elif slug_env_id:
                dumped_cfg["id"] = slug_env_id
            if ts_obj is None:
                dumped_cfg["taskset"] = {"id": slug_taskset_id}
            else:
                ts_dumped = (
                    dict(ts_obj.model_dump(exclude_unset=True)) if callable(getattr(ts_obj, "model_dump", None)) else {}
                )
                ts_dumped["id"] = ts_id or slug_taskset_id
                dumped_cfg["taskset"] = ts_dumped
            raw = dumped_cfg
        else:
            raw = env_config
    else:
        return env_config

    if callable(resolve_fn):
        return resolve_fn(raw)
    if env_config_cls is not None:
        return raw if isinstance(raw, env_config_cls) else env_config_cls.model_validate(raw)
    return raw


def _message_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence):
        fragments: list[str] = []
        for part in content:
            if isinstance(part, str) and part:
                fragments.append(part)
            elif isinstance(part, Mapping):
                text = part.get("text")
                if isinstance(text, str) and text:
                    fragments.append(text)
            else:
                text = getattr(part, "text", None)
                if isinstance(text, str) and text:
                    fragments.append(text)
        return "\n".join(fragments)
    return ""


def _extract_v1_task_prompt(task_data: Any) -> str:
    prompt_text = getattr(task_data, "prompt_text", None)
    if isinstance(prompt_text, str):
        return prompt_text
    raw_prompt = getattr(task_data, "prompt", None)
    if isinstance(raw_prompt, str):
        return raw_prompt
    if isinstance(raw_prompt, Sequence):
        parts: list[str] = []
        for msg in raw_prompt:
            content = msg.get("content") if isinstance(msg, Mapping) else getattr(msg, "content", None)
            text = _message_content_to_text(content)
            if text:
                parts.append(text)
        return "\n\n".join(parts)
    return ""


def _adapt_v1_taskset_env(
    *,
    v1_mod: Any,
    upstream_env: Any,
    slug: str,
    version: str,
    policy_hash: str,
    max_tasks: int | None,
    pass_threshold: float,
) -> Environment:
    """Adapt a live `verifiers.v1.Env` (with `env.taskset` and `Task.score(trace)`) into a Forward Environment."""
    upstream_taskset = getattr(upstream_env, "taskset", None)
    if upstream_taskset is None:
        raise ValueError(f"Upstream verifiers environment '{slug}' exposes no `taskset` attribute.")

    if max_tasks is not None and max_tasks < 1:
        raise ValueError("`max_tasks` must be >= 1 when specified.")

    is_bounded = getattr(upstream_taskset, "bounded", True)
    if not is_bounded and max_tasks is None:
        raise ValueError(
            f"Upstream verifiers taskset '{slug}' is unbounded; supply `max_tasks` to bound materialization."
        )

    bounded_iter = itertools.islice(upstream_taskset, max_tasks) if max_tasks is not None else upstream_taskset
    task_items: list[TaskItem] = []
    v1_tasks_by_id: dict[str, Any] = {}
    for idx, v1_task in enumerate(bounded_iter):
        data = getattr(v1_task, "data", None)
        if data is None:
            raise ValueError(f"Upstream verifiers task at index {idx} in '{slug}' exposes no `data` attribute.")
        raw_id = getattr(data, "id", None) or getattr(data, "name", None)
        base_id = (
            str(raw_id)
            if raw_id
            else f"vf-{getattr(data, 'idx', idx) if getattr(data, 'idx', None) is not None else idx}"
        )
        task_id = base_id
        suffix = idx
        while task_id in v1_tasks_by_id:
            task_id = f"{base_id}-{suffix}"
            suffix += 1
        prompt_text = _extract_v1_task_prompt(data)
        dump_fn = getattr(data, "model_dump", None)
        dumped: Any = dump_fn(mode="json", exclude_none=True) if callable(dump_fn) else {}
        expected_signals: dict[str, Any] = {str(k): v for k, v in dumped.items()} if isinstance(dumped, Mapping) else {}
        task_items.append(
            TaskItem(
                task_id=task_id,
                prompt=prompt_text,
                expected_signals=expected_signals,
                slice_tag="verifiers_v1",
                partition="test",
            )
        )
        v1_tasks_by_id[task_id] = v1_task

    if not task_items:
        raise ValueError(f"Upstream verifiers environment '{slug}' produced zero tasks.")

    trace_cls = v1_mod.Trace
    trace_task_cls = v1_mod.TraceTask
    agent_info_cls = v1_mod.AgentInfo
    agent_config_cls = v1_mod.AgentConfig
    message_node_cls = v1_mod.MessageNode
    user_msg_cls = v1_mod.UserMessage
    assistant_msg_cls = v1_mod.AssistantMessage
    system_msg_cls = getattr(v1_mod, "SystemMessage", None)
    task_error_cls = getattr(v1_mod, "TaskError", None)

    def _score_v1_task(task: TaskItem, candidate_output: str, metadata: Mapping[str, Any] | None) -> ScoreResult:
        _ = metadata
        v1_task = v1_tasks_by_id.get(task.task_id)
        if v1_task is None:
            raise KeyError(f"Task '{task.task_id}' does not belong to adapted verifiers environment '{slug}'.")

        from_task = getattr(trace_task_cls, "from_task", None)
        trace_task = (
            from_task(v1_task)
            if callable(from_task)
            else trace_task_cls(type=type(v1_task).__name__, data=v1_task.data)
        )
        nodes: list[Any] = []
        parent_idx: int | None = None
        system_prompt = getattr(v1_task.data, "system_prompt", None)
        if isinstance(system_prompt, str) and system_prompt and system_msg_cls is not None:
            nodes.append(message_node_cls(parent=None, message=system_msg_cls(content=system_prompt), sampled=False))
            parent_idx = 0

        raw_prompt = getattr(v1_task.data, "prompt", None)
        if isinstance(raw_prompt, str):
            if raw_prompt:
                nodes.append(
                    message_node_cls(parent=parent_idx, message=user_msg_cls(content=raw_prompt), sampled=False)
                )
                parent_idx = len(nodes) - 1
        elif isinstance(raw_prompt, Sequence):
            for msg in raw_prompt:
                nodes.append(message_node_cls(parent=parent_idx, message=msg, sampled=False))
                parent_idx = len(nodes) - 1

        nodes.append(
            message_node_cls(
                parent=parent_idx,
                message=assistant_msg_cls(content=candidate_output),
                sampled=True,
            )
        )
        trace = trace_cls(
            task=trace_task,
            agent=agent_info_cls(config=agent_config_cls()),
            nodes=nodes,
        )
        try:
            _run_coro_sync(v1_task.score(trace))
        except Exception as exc:
            cause = exc.__cause__
            is_task_error = isinstance(exc, task_error_cls) if isinstance(task_error_cls, type) else False
            if is_task_error and isinstance(cause, ValueError) and _NON_FINITE_REWARD_RE.match(str(cause)):
                return ScoreResult(
                    reward=0.0,
                    passed=False,
                    checks={"verifiers_v1_finite": False, "verifiers_v1_threshold": False},
                    diagnostics=f"verifiers_v1 non-finite score rejected fail-closed ({cause})",
                )
            raise

        if getattr(trace, "dropped", False):
            return ScoreResult(
                reward=0.0,
                passed=False,
                checks={
                    "verifiers_v1_finite": True,
                    "verifiers_v1_not_dropped": False,
                    "verifiers_v1_threshold": False,
                },
                diagnostics=f"verifiers_v1 task '{task.task_id}' trace was dropped during scoring.",
            )

        errors = getattr(trace, "errors", None) or []
        if errors:
            return ScoreResult(
                reward=0.0,
                passed=False,
                checks={"verifiers_v1_finite": True, "verifiers_v1_no_errors": False, "verifiers_v1_threshold": False},
                diagnostics=f"verifiers_v1 task scoring recorded error(s): {errors!r}",
            )

        rewards_map = getattr(trace, "rewards", None) or {}
        non_null_rewards = {name: r for name, r in rewards_map.items() if r is not None}
        if not non_null_rewards:
            return ScoreResult(
                reward=0.0,
                passed=False,
                checks={
                    "verifiers_v1_finite": True,
                    "verifiers_v1_has_rewards": False,
                    "verifiers_v1_threshold": False,
                },
                diagnostics=f"verifiers_v1 task '{task.task_id}' produced no rewards without a live runtime.",
            )

        total_reward = float(getattr(trace, "reward", 0.0))
        extra_checks: dict[str, bool] = {}
        extra_metrics: dict[str, int | float] = {}
        for name, reward_entry in non_null_rewards.items():
            score_val = float(getattr(reward_entry, "score", getattr(reward_entry, "value", 0.0)))
            weight_val = float(getattr(reward_entry, "weight", 1.0))
            weighted_val = float(getattr(reward_entry, "value", score_val * weight_val))
            if math.isfinite(weighted_val):
                extra_metrics[f"reward:{name}"] = weighted_val
            if weight_val < 0.0:
                extra_checks[f"reward:{name}"] = weighted_val >= 0.0
            elif weight_val == 0.0:
                extra_checks[f"reward:{name}"] = score_val > 0.0
            else:
                extra_checks[f"reward:{name}"] = weighted_val > 0.0

        trace_metrics = getattr(trace, "metrics", None)
        if isinstance(trace_metrics, Mapping):
            for metric_name, metric_val in trace_metrics.items():
                if isinstance(metric_val, bool):
                    continue
                if isinstance(metric_val, (int, float)) and math.isfinite(float(metric_val)):
                    extra_metrics[f"metric:{metric_name}"] = metric_val

        return _score_to_result(
            total_reward,
            pass_threshold=pass_threshold,
            extra_checks=extra_checks,
            extra_metrics=extra_metrics,
        )

    return Environment(
        slug=slug,
        version=version,
        taskset=Taskset(name=slug, tasks=tuple(task_items), axiom_dataset_policy_hash=policy_hash),
        harness=Harness(name=f"{slug}-vf1", entrypoint="verifiers_v1.run", compat="verifiers_v1"),
        runtime=RuntimeConfig(),
        rubric=VerifiersV1Adapter(task_scorer=_score_v1_task, pass_threshold=pass_threshold),
    )


def adapt_verifiers_environment(
    slug: str,
    *,
    version: str = "1.0.0",
    dataset: Iterable[Mapping[str, Any]] | None = None,
    score_fn: Callable[[str, str, dict[str, Any]], float] | None = None,
    policy_hash: str | None = None,
    loader: Callable[[str], Any] | None = None,
    env_config: Any = None,
    max_tasks: int | None = None,
    pass_threshold: float = 0.5,
) -> Environment:
    """Adapt an upstream Prime `verifiers` (`verifiers>=0.4.0,<1.0`) environment into a native Forward Environment.

    Supports three paths:
    1. Explicit ``(dataset, score_fn)`` pairs (zero external dependencies).
    2. Installed upstream ``verifiers.v1.load_environment(config: EnvConfig)`` (``verifiers>=0.4.0,<1.0``),
       scoring via each ``verifiers.v1.Task.score(trace)`` hook.
    3. Legacy ``verifiers.load_environment(slug)`` or a custom ``loader`` returning an object with
       ``dataset`` and callable ``rubric``.
    """
    validated_threshold = _validate_pass_threshold(pass_threshold)
    if max_tasks is not None and max_tasks < 1:
        raise ValueError("`max_tasks` must be >= 1 when specified.")

    resolved_policy = policy_hash or hashlib.sha256(f"verifiers-v1:{slug}@{version}".encode()).hexdigest()
    if dataset is not None and score_fn is not None:
        return VerifiersV1Adapter.wrap_environment(
            slug=slug,
            version=version,
            dataset=dataset,
            score_fn=score_fn,
            policy_hash=resolved_policy,
            pass_threshold=validated_threshold,
            max_tasks=max_tasks,
        )

    v1_mod: Any = None
    upstream_env: Any
    if loader is not None:
        upstream_env = loader(slug)
        if getattr(upstream_env, "taskset", None) is not None and getattr(upstream_env, "dataset", None) is None:
            try:
                v1_mod = importlib.import_module("verifiers.v1")
            except ModuleNotFoundError as exc:
                if exc.name not in {"verifiers", "verifiers.v1"}:
                    raise
                raise ImportError(
                    "Loaded a `verifiers.v1` environment via `loader`, "
                    f"but `{SUPPORTED_VERIFIERS_SPEC}` is not installed."
                ) from exc
    else:
        try:
            upstream_mod = importlib.import_module("verifiers")
        except ImportError as exc:
            raise ImportError(
                f"Upstream 'verifiers' package is not installed; install `{SUPPORTED_VERIFIERS_SPEC}` "
                '(e.g. `pip install "fwdi-verifiers[verifiers]"`) or pass explicit `dataset` and `score_fn` arguments.'
            ) from exc

        try:
            v1_mod = importlib.import_module("verifiers.v1")
        except ModuleNotFoundError as exc:
            if exc.name not in {"verifiers", "verifiers.v1"}:
                raise
            v1_mod = None

        v1_loader = getattr(v1_mod, "load_environment", None) if v1_mod is not None else None
        if callable(v1_loader):
            resolved_cfg = _build_v1_env_config(v1_mod, slug, env_config)
            upstream_env = v1_loader(resolved_cfg)
        else:
            legacy_loader = getattr(upstream_mod, "load_environment", None)
            if not callable(legacy_loader):
                raise AttributeError(
                    "Installed 'verifiers' module exposes neither `verifiers.v1.load_environment` "
                    f"nor `verifiers.load_environment`; install `{SUPPORTED_VERIFIERS_SPEC}`."
                )
            upstream_env = legacy_loader(slug)

    if getattr(upstream_env, "taskset", None) is not None and getattr(upstream_env, "dataset", None) is None:
        if v1_mod is None:
            v1_mod = importlib.import_module("verifiers.v1")
        return _adapt_v1_taskset_env(
            v1_mod=v1_mod,
            upstream_env=upstream_env,
            slug=slug,
            version=version,
            policy_hash=resolved_policy,
            max_tasks=max_tasks,
            pass_threshold=validated_threshold,
        )

    upstream_dataset = getattr(upstream_env, "dataset", None)
    if upstream_dataset is None:
        raise ValueError(f"Upstream verifiers environment '{slug}' exposes neither `taskset` nor `dataset`.")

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
        dataset=upstream_dataset,
        score_fn=_wrapped_score,
        policy_hash=resolved_policy,
        pass_threshold=validated_threshold,
        max_tasks=max_tasks,
    )
