"""Zero-rewrite compatibility adapter for upstream Prime `verifiers` (`verifiers.v1`) environments."""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import math
import threading
from collections.abc import Callable, Coroutine, Mapping, Sequence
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

_T = TypeVar("_T")


def _run_coro_sync(coro: Coroutine[Any, Any, _T]) -> _T:
    """Execute a coroutine synchronously whether or not an event loop is already running in this thread."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    outcome: list[_T] = []
    failure: list[BaseException] = []

    def _runner() -> None:
        try:
            outcome.append(asyncio.run(coro))
        except BaseException as exc:  # noqa: BLE001
            failure.append(exc)

    thread = threading.Thread(target=_runner, daemon=True)
    thread.start()
    thread.join()
    if failure:
        raise failure[0]
    return outcome[0]


def _score_to_result(
    raw: float, *, pass_threshold: float, extra_checks: Mapping[str, bool] | None = None
) -> ScoreResult:
    if not math.isfinite(raw):
        return ScoreResult(
            reward=0.0,
            passed=False,
            checks={"verifiers_v1_finite": False, "verifiers_v1_threshold": False},
            diagnostics=f"verifiers_v1 non-finite score rejected fail-closed (raw={raw!r})",
        )
    clamped = max(0.0, min(1.0, raw))
    passed = clamped >= pass_threshold
    checks: dict[str, bool] = {"verifiers_v1_finite": True, "verifiers_v1_threshold": passed}
    if extra_checks:
        checks.update(extra_checks)
    return ScoreResult(
        reward=clamped,
        passed=passed,
        checks=checks,
        diagnostics=f"verifiers_v1 score={clamped:.4f}",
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
        if score_fn is None and task_scorer is None:
            raise ValueError("VerifiersV1Adapter requires either `score_fn` or `task_scorer`.")
        self._score_fn = score_fn
        self._task_scorer = task_scorer
        self._pass_threshold = pass_threshold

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


def _build_v1_env_config(
    v1_mod: Any,
    slug: str,
    env_config: Mapping[str, Any] | Any | None,
) -> Any:
    """Resolve an upstream `verifiers.v1.EnvConfig` from a slug (`taskset_id` or `env_id+taskset_id`) or config."""
    env_config_cls = getattr(v1_mod, "EnvConfig", None)
    if env_config is not None and env_config_cls is not None and isinstance(env_config, env_config_cls):
        return env_config

    if isinstance(env_config, Mapping):
        raw: dict[str, Any] = dict(env_config)
        taskset_val = raw.get("taskset")
        if taskset_val is None:
            raw["taskset"] = {"id": slug}
        elif isinstance(taskset_val, Mapping) and not taskset_val.get("id"):
            raw["taskset"] = {**taskset_val, "id": slug}
    elif env_config is None:
        if "+" in slug:
            env_id, taskset_id = slug.split("+", 1)
            raw = {"id": env_id.strip(), "taskset": {"id": taskset_id.strip()}}
        else:
            raw = {"taskset": {"id": slug.strip()}}
    else:
        return env_config

    resolve_fn = getattr(v1_mod, "resolve_env_config", None)
    if callable(resolve_fn):
        return resolve_fn(raw)
    if env_config_cls is not None:
        return env_config_cls.model_validate(raw)
    return raw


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
            content = getattr(msg, "content", None)
            if isinstance(content, str) and content:
                parts.append(content)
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

    task_items: list[TaskItem] = []
    v1_tasks_by_id: dict[str, Any] = {}
    for idx, v1_task in enumerate(upstream_taskset):
        if max_tasks is not None and idx >= max_tasks:
            break
        data = getattr(v1_task, "data", None)
        if data is None:
            raise ValueError(f"Upstream verifiers task at index {idx} in '{slug}' exposes no `data` attribute.")
        raw_id = getattr(data, "id", None) or getattr(data, "name", None)
        base_id = (
            str(raw_id)
            if raw_id
            else f"vf-{getattr(data, 'idx', idx) if getattr(data, 'idx', None) is not None else idx}"
        )
        task_id = base_id if base_id not in v1_tasks_by_id else f"{base_id}-{idx}"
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
            nodes.append(message_node_cls(parent=None, message=system_msg_cls(content=system_prompt)))
            parent_idx = 0
        nodes.append(message_node_cls(parent=parent_idx, message=user_msg_cls(content=task.prompt)))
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
            if isinstance(cause, ValueError) and "must be finite" in str(cause).lower():
                return ScoreResult(
                    reward=0.0,
                    passed=False,
                    checks={"verifiers_v1_finite": False, "verifiers_v1_threshold": False},
                    diagnostics=f"verifiers_v1 non-finite score rejected fail-closed ({cause})",
                )
            raise

        errors = getattr(trace, "errors", None) or []
        if errors:
            return ScoreResult(
                reward=0.0,
                passed=False,
                checks={"verifiers_v1_finite": True, "verifiers_v1_no_errors": False, "verifiers_v1_threshold": False},
                diagnostics=f"verifiers_v1 task scoring recorded error(s): {errors!r}",
            )

        rewards_map = getattr(trace, "rewards", None) or {}
        if not rewards_map:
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
        extra_checks = {
            f"reward:{name}": bool(r is not None and float(r.value) > 0.0) for name, r in rewards_map.items()
        }
        return _score_to_result(total_reward, pass_threshold=pass_threshold, extra_checks=extra_checks)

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
    dataset: Sequence[Mapping[str, Any]] | None = None,
    score_fn: Callable[[str, str, dict[str, Any]], float] | None = None,
    policy_hash: str | None = None,
    loader: Callable[[str], Any] | None = None,
    env_config: Mapping[str, Any] | Any | None = None,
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
    resolved_policy = policy_hash or hashlib.sha256(f"verifiers-v1:{slug}@{version}".encode()).hexdigest()
    if dataset is not None and score_fn is not None:
        return VerifiersV1Adapter.wrap_environment(
            slug=slug,
            version=version,
            dataset=dataset,
            score_fn=score_fn,
            policy_hash=resolved_policy,
            pass_threshold=pass_threshold,
        )

    v1_mod: Any = None
    upstream_env: Any
    if loader is not None:
        upstream_env = loader(slug)
        if getattr(upstream_env, "taskset", None) is not None and getattr(upstream_env, "dataset", None) is None:
            try:
                v1_mod = importlib.import_module("verifiers.v1")
            except ImportError as exc:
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
        except ImportError:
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
            pass_threshold=pass_threshold,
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

    rows = list(upstream_dataset)
    if max_tasks is not None:
        if max_tasks < 1:
            raise ValueError("`max_tasks` must be >= 1 when specified.")
        rows = rows[:max_tasks]

    return VerifiersV1Adapter.wrap_environment(
        slug=slug,
        version=version,
        dataset=rows,
        score_fn=_wrapped_score,
        policy_hash=resolved_policy,
        pass_threshold=pass_threshold,
    )
