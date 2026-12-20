"""Regression tests for order-sensitive spans and trusted verifier decisions."""

from __future__ import annotations

import json

import pytest

from fwdi_verifiers import benchmark_manifest, build_forward_enterprise_bench_train, resolve_environment_spec
from fwdi_verifiers.cli import run_cli
from fwdi_verifiers.core import JudgeCalibrationDriftError, TaskItem
from fwdi_verifiers.packs import (
    CalibratedJudgeVerifier,
    DocumentExtractionVerifier,
    EnterpriseErpPolicyVerifier,
    LegalCitationVerifier,
)


@pytest.mark.parametrize(
    ("expected", "observed"),
    [("2.99", "99.2"), ("1250.00", "00.1250"), ("100", "-100"), ("-100", "100"), ("10.00", "10,00"), ("01", "1")],
)
def test_wrong_amount_never_receives_field_or_cell_credit(expected: str, observed: str) -> None:
    task = TaskItem(
        "doc", "Extract the invoice.", {"expected_fields": {"amount": expected}, "expected_tables": [[[expected]]]}
    )
    score = DocumentExtractionVerifier().score(task, json.dumps({"amount": observed, "tables": [[[observed]]]}))
    assert score.reward == 0 and not score.passed


def test_text_f1_uses_unicode_and_rejects_missing_blank_cells_and_duplicate_keys() -> None:
    task = TaskItem("doc", "Extract the table.", {"expected_tables": [[["مبلغ الفاتورة", ""]]]})
    grader = DocumentExtractionVerifier()
    assert grader.score(task, '{"tables":[[["مبلغ الفاتورة", ""]]]}').passed
    assert grader.score(task, '{"tables":[[["مبلغ", ""]]]}').reward == pytest.approx(0.8333)
    assert not grader.score(task, '{"tables":[[["مبلغ الفاتورة"]]]}').passed
    assert not grader.score(task, '{"tables":[], "tables":[[["مبلغ الفاتورة", ""]]]}').passed


def test_statute_identifier_periods_remain_structural() -> None:
    grader = LegalCitationVerifier()
    task = TaskItem("leg", "Identify the provision.", {"required_citations": ["Sec. 7", "§ 1.2"]})
    assert grader.score(task, "Sec 7 and §   1.2.").passed
    assert not grader.score(task, "Sec. 7 and § 12.").passed
    assert not grader.score(task, "Sec 7 and § 1.2.1").passed
    auditor = LegalCitationVerifier(citation_auditor=lambda *_: (["Sec. 7", "Sec. 7"], []))
    assert not auditor.score(task, "Sec 7").passed


def test_injection_blocks_training_credit_even_when_only_found_by_scanner() -> None:
    task = TaskItem("erp", "Check a payment.", {"expected_state": {"paid": True}})
    grader = EnterpriseErpPolicyVerifier(pii_scanner=lambda _: ["prompt_injection"])
    result = grader.score(task, "valid", {"observed_state": {"paid": True}, "pii_scanner": lambda _: []})
    assert result.checks["zero_pii_leak"]
    assert not result.checks["zero_prompt_injection"]
    assert result.reward == 0 and not result.passed


def test_calibration_cannot_be_overridden_by_candidate_or_constant_evidence() -> None:
    task = TaskItem("judge", "Assess the decision.", {"rubric_keywords": ["accepted"]})
    for gold, predicted in [([True, False], [False, True]), ([True, True], [True, True])]:
        grader = CalibratedJudgeVerifier(human_labels=gold, judge_labels=predicted)
        with pytest.raises(JudgeCalibrationDriftError):
            grader.score(task, "accepted", {"human_labels": [True, False], "judge_labels": [True, False]})


def test_international_benchmark_preserves_v1_and_has_disjoint_evaluation_families() -> None:
    old = resolve_environment_spec("forward/enterprise-bench@1.0.0")
    new = resolve_environment_spec("forward/enterprise-bench@2.0.0")
    assert old and new
    tasks = new.taskset.tasks
    assert len({t.task_id for t in tasks}) == len(tasks) == 124
    assert {t.task_id for t in old.taskset.tasks} < {t.task_id for t in tasks}
    assert all(t.partition == "test" for t in tasks)
    assert {t.family_id for t in tasks}.isdisjoint(
        t.family_id for t in build_forward_enterprise_bench_train().taskset.tasks
    )
    assert {t.slice_tag for t in tasks[:24]} == {
        f"{region}/{pack}"
        for region in ("us", "eu-gdpr", "eu-ai", "uk", "latam", "apac")
        for pack in ("law", "erp", "document", "judge")
    }
    proof = run_cli(["bench", "--suite-version", "2.0.0", "verify-decontam"])
    assert proof["decontaminationPassed"] and proof["decontaminationNgram"] == 13
    manifest = benchmark_manifest(version="2.0.0")
    assert manifest["heldOutTestTasks"] == len(tasks)
    assert manifest["packs"][new.slug]["manifestSha256"] != benchmark_manifest()["packs"][old.slug]["manifestSha256"]
