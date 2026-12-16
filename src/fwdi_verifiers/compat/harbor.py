"""Zero-rewrite compatibility adapter for Harbor tasksets and bundle directories."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from fwdi_verifiers.core import (
    AntiRewardHackingProxy,
    Environment,
    Harness,
    Rubric,
    RuntimeConfig,
    TaskItem,
    Taskset,
)


class HarborAdapter:
    """Zero-rewrite adapter loading Harbor-formatted tasksets."""

    @staticmethod
    def wrap_taskset(
        *,
        slug: str,
        version: str,
        harbor_tasks: Sequence[Mapping[str, Any]],
        rubric: Rubric,
        policy_hash: str,
    ) -> Environment:
        tasks = tuple(
            TaskItem(
                task_id=str(item["task_id"]),
                prompt=str(item["instruction"]),
                expected_signals=dict(item.get("expected", {})),
                slice_tag=str(item.get("category", "harbor")),
                partition="test",
            )
            for item in harbor_tasks
        )
        return Environment(
            slug=slug,
            version=version,
            taskset=Taskset(name=slug, tasks=tasks, axiom_dataset_policy_hash=policy_hash),
            harness=Harness(name=f"{slug}-harbor", entrypoint="harbor.execute", compat="harbor"),
            runtime=RuntimeConfig(),
            rubric=rubric,
        )


def load_harbor_directory(
    directory: str | Path,
    *,
    slug: str,
    rubric: Rubric,
    version: str = "1.0.0",
    policy_hash: str | None = None,
) -> tuple[Environment, dict[str, str]]:
    """Load a Harbor directory (`tasks.json` + workspace files) while withholding `tests/` from sandbox mounts."""
    root = Path(directory)
    tasks_file = root / "tasks.json"
    if not tasks_file.is_file():
        raise FileNotFoundError(f"Harbor tasks manifest not found at {tasks_file}")
    raw_tasks = json.loads(tasks_file.read_text(encoding="utf-8"))
    if not isinstance(raw_tasks, list):
        raise ValueError("Harbor tasks.json must contain a JSON array of task objects")

    all_files: dict[str, str] = {}
    for file_path in sorted(root.rglob("*")):
        if not file_path.is_file():
            continue
        rel = file_path.relative_to(root).as_posix()
        # Withhold hidden tests and gold-bearing task manifests from sandbox mounts.
        if rel == "tests" or rel.startswith("tests/") or rel in {"tasks.json", "tasks.jsonl"}:
            continue
        try:
            all_files[rel] = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

    proxy = AntiRewardHackingProxy()
    sanitized_mounts = proxy.sanitize_sandbox_mounts(all_files)
    resolved_policy = policy_hash or hashlib.sha256(f"harbor:{slug}@{version}".encode()).hexdigest()
    env = HarborAdapter.wrap_taskset(
        slug=slug,
        version=version,
        harbor_tasks=raw_tasks,
        rubric=rubric,
        policy_hash=resolved_policy,
    )
    return env, sanitized_mounts
