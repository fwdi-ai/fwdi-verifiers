"""Enterprise Pack 3: Docling / Nemotron Parse table & key-value span fidelity grader (ENG-9289)."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from fwdi_verifiers.core import ScoreResult, TaskItem


def _tokenize_span(value: Any) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(value).lower())


def _token_f1(expected: Any, observed: Any) -> float:
    exp_str = str(expected).strip()
    obs_str = str(observed).strip()
    if exp_str == obs_str:
        return 1.0
    exp_toks = _tokenize_span(exp_str)
    obs_toks = _tokenize_span(obs_str)
    if not exp_toks or not obs_toks:
        return 0.0
    exp_counts: dict[str, int] = {}
    for t in exp_toks:
        exp_counts[t] = exp_counts.get(t, 0) + 1
    overlap = 0
    for t in obs_toks:
        if exp_counts.get(t, 0) > 0:
            overlap += 1
            exp_counts[t] -= 1
    if overlap == 0:
        return 0.0
    prec = overlap / len(obs_toks)
    rec = overlap / len(exp_toks)
    return 2 * prec * rec / (prec + rec)


class DocumentExtractionVerifier:
    """Strict JSON structure, key-value token/span F1, and table-cell graph fidelity verifier."""

    def score(self, task: TaskItem, candidate_output: str, metadata: Mapping[str, Any] | None = None) -> ScoreResult:
        _ = metadata
        expected_fields = dict(task.expected_signals.get("expected_fields", {}))
        expected_tables = list(task.expected_signals.get("expected_tables", []))
        json_valid = False
        extracted: dict[str, Any] = {}
        try:
            parsed = json.loads(candidate_output)
            if isinstance(parsed, dict):
                json_valid = True
                extracted = parsed
        except json.JSONDecodeError:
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
            if exact_mode:
                hit = 1.0 if str(extracted[k]).strip() == str(v).strip() else 0.0
            else:
                hit = _token_f1(v, extracted[k])
            field_scores.append(hit)
            if hit >= 1.0:
                matched += 1

        table_scores: list[float] = []
        if expected_tables:
            obs_tables = extracted.get("tables") if isinstance(extracted.get("tables"), list) else []
            for t_idx, exp_rows in enumerate(expected_tables):
                obs_rows = obs_tables[t_idx] if t_idx < len(obs_tables) and isinstance(obs_tables[t_idx], list) else []
                if isinstance(exp_rows, list):
                    for r_idx, exp_row in enumerate(exp_rows):
                        obs_row = obs_rows[r_idx] if r_idx < len(obs_rows) and isinstance(obs_rows[r_idx], list) else []
                        if isinstance(exp_row, list):
                            for c_idx, exp_cell in enumerate(exp_row):
                                obs_cell = obs_row[c_idx] if c_idx < len(obs_row) else ""
                                table_scores.append(_token_f1(exp_cell, obs_cell))

        all_scores = [*field_scores, *table_scores]
        fidelity = (sum(all_scores) / len(all_scores)) if all_scores else 1.0
        passed = fidelity >= float(task.expected_signals.get("min_fidelity", 0.9))
        return ScoreResult(
            reward=round(fidelity, 4),
            passed=passed,
            checks={"json_valid": True, "span_fidelity_met": passed},
            diagnostics=(
                f"matched_fields={matched}/{len(expected_fields)} "
                f"table_cells={len(table_scores)} fidelity={fidelity:.4f}"
            ),
        )
