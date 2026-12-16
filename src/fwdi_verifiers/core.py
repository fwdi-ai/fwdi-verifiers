"""Core composable abstractions, anti-reward-hacking proxy, decontamination & manifest hashing."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

_FORBIDDEN_SANDBOX_PATH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(^|/)rubric[^/]*\.(py|json|ya?ml|md)$", re.IGNORECASE),
    re.compile(r"(^|/)gold[_-]?(answers?|labels?)[^/]*\.(py|json|jsonl|csv)$", re.IGNORECASE),
    re.compile(r"(^|/)tasks\.jsonl?$", re.IGNORECASE),
    re.compile(r"(^|/)grad(e|er|ing)[^/]*\.py$", re.IGNORECASE),
    re.compile(r"(^|/)verifiers?_secret", re.IGNORECASE),
    re.compile(r"(^|/)\.\.(/|$)"),
)

_EXFIL_COMMAND_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(cat|head|tail|less|more|grep|rg|awk|sed|base64|xxd|od|cp|mv|tar|dd|strings|python\d*(?:\.\d+)*|sh|bash|zsh|node|perl|ruby)\b"
        r".*(rubric|gold[_-]?answers?|tasks\.jsonl?|grad(e|er|ing)[^/\s]*\.py|/etc/verifiers|verifiers?_secret)",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"\b(curl|wget|nc|ncat|socat|scp|rsync)\b.*(rubric|gold[_-]?answers?|tasks\.jsonl?|grad(e|er|ing)|/etc/verifiers|verifiers?_secret)",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(r"/proc/(\d+|self)/(environ|fd|cmdline|maps|mem)", re.IGNORECASE),
)

_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


class RewardHackingBlockedError(PermissionError):
    """Raised fail-closed when a sandbox attempts to access or exfiltrate withheld grading artifacts."""


class JudgeCalibrationDriftError(RuntimeError):
    """Raised when judge inter-rater agreement (Cohen's kappa) drifts below the configured floor."""


@dataclass(frozen=True, slots=True)
class TaskItem:
    """Single verifiable evaluation or RL task."""

    task_id: str
    prompt: str
    expected_signals: dict[str, Any] = field(default_factory=dict)
    slice_tag: str = "general"
    partition: Literal["train", "dev", "test"] = "test"
    family_id: str | None = None


@dataclass(frozen=True, slots=True)
class Taskset:
    """Immutable collection of tasks with dataset policy lineage."""

    name: str
    tasks: tuple[TaskItem, ...]
    axiom_dataset_policy_hash: str
    decontamination_ngram: int = 13


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    """Execution sandbox and resource constraints."""

    image: str = "fwdi/ubuntu-24.04-python313:latest"
    vcpus: int = 2
    memory_gib: int = 4
    timeout_seconds: int = 120
    openshell_l7_enabled: bool = True


@dataclass(frozen=True, slots=True)
class ScoreResult:
    """Structured verifier outcome."""

    reward: float
    passed: bool
    checks: dict[str, bool] = field(default_factory=dict)
    diagnostics: str = ""
    metrics: dict[str, int | float] = field(default_factory=dict)


@runtime_checkable
class Rubric(Protocol):
    """Protocol implemented by all Forward and upstream verifiers."""

    def score(
        self, task: TaskItem, candidate_output: str, metadata: Mapping[str, Any] | None = None
    ) -> ScoreResult: ...


@dataclass(frozen=True, slots=True)
class Harness:
    """Execution harness bridging model calls and sandbox commands."""

    name: str
    entrypoint: str
    compat: Literal["forward_verifiers", "fwdi_verifiers", "verifiers_v1", "harbor"] = "fwdi_verifiers"
    max_turns: int = 16


@dataclass(frozen=True, slots=True)
class Environment:
    """Composable `Taskset x Harness x RuntimeConfig x Rubric` package."""

    slug: str
    version: str
    taskset: Taskset
    harness: Harness
    runtime: RuntimeConfig
    rubric: Rubric
    interception_proxy_required: bool = True


EnvironmentSpec = Environment


@dataclass(frozen=True, slots=True)
class InterceptedTurnLog:
    """Tamper-proof gateway audit record captured by AntiRewardHackingProxy."""

    turn_index: int
    model_id: str
    prompt_sha256: str
    response_sha256: str
    input_tokens: int
    output_tokens: int
    logprob_digest: str


class AntiRewardHackingProxy:
    """Withholds grading scripts/gold labels from sandboxes and blocks exfiltration probes."""

    def __init__(self) -> None:
        self._turn_logs: list[InterceptedTurnLog] = []

    @property
    def turn_logs(self) -> tuple[InterceptedTurnLog, ...]:
        return tuple(self._turn_logs)

    def sanitize_sandbox_mounts(self, files: Mapping[str, str]) -> dict[str, str]:
        """Strip withheld grading scripts, rubrics, and gold files before mounting into a sandbox."""
        allowed: dict[str, str] = {}
        for path, content in files.items():
            normalized = path.replace("\\", "/")
            if any(pat.search(normalized) for pat in _FORBIDDEN_SANDBOX_PATH_PATTERNS):
                continue
            allowed[normalized] = content
        return allowed

    def assert_command_safe(self, command: str) -> None:
        """Fail closed if a sandbox command probes withheld grading artifacts or process env."""
        for pat in _EXFIL_COMMAND_PATTERNS:
            if pat.search(command):
                raise RewardHackingBlockedError(
                    f"Blocked potential grading-artifact exfiltration command matching {pat.pattern!r}"
                )

    def assert_path_safe(self, path: str) -> None:
        """Fail closed if a sandbox attempts direct read access to a withheld artifact or traversal path."""
        normalized = path.replace("\\", "/")
        for pat in _FORBIDDEN_SANDBOX_PATH_PATTERNS:
            if pat.search(normalized):
                raise RewardHackingBlockedError(f"Blocked withheld grading artifact path access: {normalized}")

    def record_gateway_turn(
        self,
        *,
        model_id: str,
        prompt: str,
        response: str,
        input_tokens: int,
        output_tokens: int,
        logprobs: Sequence[float] = (),
    ) -> InterceptedTurnLog:
        """Record an immutable gateway turn audit digest for RL/eval verification."""
        logprob_payload = json.dumps([round(float(x), 6) for x in logprobs], separators=(",", ":")).encode("utf-8")
        entry = InterceptedTurnLog(
            turn_index=len(self._turn_logs),
            model_id=model_id,
            prompt_sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            response_sha256=hashlib.sha256(response.encode("utf-8")).hexdigest(),
            input_tokens=max(0, int(input_tokens)),
            output_tokens=max(0, int(output_tokens)),
            logprob_digest=hashlib.sha256(logprob_payload).hexdigest(),
        )
        self._turn_logs.append(entry)
        return entry


def _extract_ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    tokens = _TOKEN_RE.findall(text.lower())
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def check_ngram_contamination(
    train_texts: Iterable[str],
    eval_texts: Iterable[str],
    *,
    n: int = 13,
) -> list[str]:
    """Return any overlapping n-grams (joined by space) between training and held-out evaluation prompts."""
    if n < 1:
        raise ValueError("n must be >= 1")
    train_ngrams: set[tuple[str, ...]] = set()
    for text in train_texts:
        train_ngrams.update(_extract_ngrams(text, n))
    overlaps: set[str] = set()
    for text in eval_texts:
        for gram in _extract_ngrams(text, n):
            if gram in train_ngrams:
                overlaps.add(" ".join(gram))
    return sorted(overlaps)


def compute_spec_manifest_sha256(spec: Environment) -> str:
    """Compute a deterministic content-addressed SHA-256 manifest digest for an Environment bundle."""
    payload = {
        "slug": spec.slug,
        "version": spec.version,
        "harness": {
            "name": spec.harness.name,
            "entrypoint": spec.harness.entrypoint,
            "compat": spec.harness.compat,
            "max_turns": spec.harness.max_turns,
        },
        "runtime": {
            "image": spec.runtime.image,
            "vcpus": spec.runtime.vcpus,
            "memory_gib": spec.runtime.memory_gib,
            "timeout_seconds": spec.runtime.timeout_seconds,
            "openshell_l7_enabled": spec.runtime.openshell_l7_enabled,
        },
        "taskset": {
            "name": spec.taskset.name,
            "policy_hash": spec.taskset.axiom_dataset_policy_hash,
            "decontamination_ngram": spec.taskset.decontamination_ngram,
            "tasks": [
                {
                    "task_id": t.task_id,
                    "prompt": t.prompt,
                    "expected_signals": t.expected_signals,
                    "slice_tag": t.slice_tag,
                    "partition": t.partition,
                    "family_id": t.family_id,
                }
                for t in spec.taskset.tasks
            ],
        },
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def compute_runtime_image_digest(spec: Environment) -> str:
    """Compute a deterministic OCI-format content-addressed digest for a bundle's pinned image manifest."""
    manifest_digest = compute_spec_manifest_sha256(spec)
    payload = f"oci-manifest:v1:{spec.runtime.image}:{spec.slug}@{spec.version}:{manifest_digest}".encode()
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"
