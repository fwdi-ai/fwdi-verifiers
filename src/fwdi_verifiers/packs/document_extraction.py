"""Enterprise Pack 3: Docling / Nemotron Parse table & key-value span fidelity grader (ENG-9289)."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Mapping
from typing import Any

from fwdi_verifiers.core import ScoreResult, TaskItem


def _span_score(expected: Any, observed: Any, *, exact: bool) -> float:
    # Money, IDs, dates and legal section numbers are ordered, signed spans. Splitting
    # on punctuation and comparing token bags would equate 2.99 with 99.2 or -2.99.
    if isinstance(expected, (list, dict, bool)) or isinstance(observed, (list, dict, bool)):
        return float(type(expected) is type(observed) and expected == observed)
    if expected is None or observed is None:
        return float(expected is observed)
    exp_str = str(expected).strip()
    obs_str = str(observed).strip()
    if exp_str == obs_str:
        return 1.0
    if exact or re.search(r"\d", exp_str) or re.search(r"\d", obs_str):
        return 0.0
    exp_toks = re.findall(r"\w+", exp_str.casefold())
    obs_toks = re.findall(r"\w+", obs_str.casefold())
    if not exp_toks or not obs_toks:
        return 0.0
    overlap = sum((Counter(exp_toks) & Counter(obs_toks)).values())
    return 2 * overlap / (len(exp_toks) + len(obs_toks))


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate keys in extracted object")
    return result


def _reject_constant(token: str) -> None:
    raise ValueError(f"Invalid JSON number: {token}")


class DocumentExtractionVerifier:
    """Strict JSON structure, key-value token/span F1, and table-cell graph fidelity verifier."""

    def score(self, task: TaskItem, candidate_output: str, metadata: Mapping[str, Any] | None = None) -> ScoreResult:
        _ = metadata
        expected_fields = dict(task.expected_signals.get("expected_fields", {}))
        expected_tables = list(task.expected_signals.get("expected_tables", []))
        json_valid = False
        extracted: dict[str, Any] = {}
        try:
            parsed = json.loads(candidate_output, object_pairs_hook=_strict_object, parse_constant=_reject_constant)
            if isinstance(parsed, dict):
                json_valid = True
                extracted = parsed
        except (ValueError, RecursionError):
            json_valid = False
        if not json_valid:
            return ScoreResult(
                reward=0.0,
                passed=False,
                checks={"json_valid": False, "span_fidelity_met": False},
                diagnostics="invalid JSON object payload",
            )
        exact_mode = bool(task.expected_signals.get("exact_match", False))
        field_scores: list[float] = []
        matched = 0
        for k, v in expected_fields.items():
            if k not in extracted:
                field_scores.append(0.0)
                continue
            hit = _span_score(v, extracted[k], exact=exact_mode)
            field_scores.append(hit)
            if hit >= 1.0:
                matched += 1

        table_scores: list[float] = []
        if expected_tables:
            raw_tables = extracted.get("tables")
            obs_tables = raw_tables if isinstance(raw_tables, list) else []
            # Score the union of coordinates, so inventing rows or cells costs precision.
            for t_idx in range(max(len(expected_tables), len(obs_tables))):
                exp_rows = expected_tables[t_idx] if t_idx < len(expected_tables) else []
                obs_rows = obs_tables[t_idx] if t_idx < len(obs_tables) else []
                if not isinstance(exp_rows, list) or not isinstance(obs_rows, list):
                    table_scores.append(0.0)
                    continue
                for r_idx in range(max(len(exp_rows), len(obs_rows))):
                    exp_row = exp_rows[r_idx] if r_idx < len(exp_rows) else []
                    obs_row = obs_rows[r_idx] if r_idx < len(obs_rows) else []
                    if not isinstance(exp_row, list) or not isinstance(obs_row, list):
                        table_scores.append(0.0)
                        continue
                    for c_idx in range(max(len(exp_row), len(obs_row))):
                        if c_idx >= min(len(exp_row), len(obs_row)):
                            table_scores.append(0.0)
                        else:
                            table_scores.append(_span_score(exp_row[c_idx], obs_row[c_idx], exact=exact_mode))

        all_scores = [*field_scores, *table_scores]
        fidelity = (sum(all_scores) / len(all_scores)) if all_scores else 0.0
        minimum = float(task.expected_signals.get("min_fidelity", 0.9))
        if not math.isfinite(minimum) or not 0 < minimum <= 1:
            raise ValueError("min_fidelity must be in (0, 1]")
        passed = fidelity >= minimum
        return ScoreResult(
            reward=round(fidelity, 4),
            passed=passed,
            checks={"json_valid": True, "span_fidelity_met": passed},
            diagnostics=(
                f"matched_fields={matched}/{len(expected_fields)} "
                f"table_cells={len(table_scores)} fidelity={fidelity:.4f}"
            ),
        )
