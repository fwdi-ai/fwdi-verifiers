"""fwdi-verifiers — Apache-2.0 composable environments, enterprise verifier packs & Forward-EnterpriseBench."""

from fwdi_verifiers.bench.enterprise_bench import (
    CompositeBenchRubric,
    benchmark_manifest,
    build_forward_enterprise_bench,
    build_forward_enterprise_bench_train,
    resolve_environment_spec,
)
from fwdi_verifiers.compat.harbor import HarborAdapter, load_harbor_directory
from fwdi_verifiers.compat.verifiers_v1 import VerifiersV1Adapter, adapt_verifiers_environment
from fwdi_verifiers.core import (
    AntiRewardHackingProxy,
    Environment,
    EnvironmentSpec,
    Harness,
    InterceptedTurnLog,
    JudgeCalibrationDriftError,
    RewardHackingBlockedError,
    Rubric,
    RuntimeConfig,
    ScoreResult,
    TaskItem,
    Taskset,
    check_ngram_contamination,
    compute_runtime_image_digest,
    compute_spec_manifest_sha256,
)
from fwdi_verifiers.packs.calibrated_judge import CalibratedJudgeVerifier, compute_cohens_kappa
from fwdi_verifiers.packs.document_extraction import DocumentExtractionVerifier
from fwdi_verifiers.packs.enterprise_erp import EnterpriseErpPolicyVerifier
from fwdi_verifiers.packs.finsec import (
    FINSEC_OVERLAY_BYPASS_SLUG,
    FINSEC_ROE_COMPLIANCE_SLUG,
    FINSEC_VERIFIER_SLUGS,
    FINSEC_VERIFIER_VERSION,
    FINSEC_YARA_FP_FN_SLUG,
    FinSecModelBenchmarkMetrics,
    FinSecOverlayBypassVerifier,
    FinSecRoeComplianceVerifier,
    FinSecYaraFpFnVerifier,
    build_finsec_verifier_environments,
    build_finsec_verifier_train_environments,
    evaluate_finsec_sovereign_lora_qualification,
    finsec_benchmark_manifest,
    resolve_finsec_environment_spec,
)
from fwdi_verifiers.packs.legal_citation import LegalCitationVerifier

__version__ = "0.1.0"

__all__ = [
    "AntiRewardHackingProxy",
    "CalibratedJudgeVerifier",
    "CompositeBenchRubric",
    "DocumentExtractionVerifier",
    "EnterpriseErpPolicyVerifier",
    "Environment",
    "EnvironmentSpec",
    "FINSEC_OVERLAY_BYPASS_SLUG",
    "FINSEC_ROE_COMPLIANCE_SLUG",
    "FINSEC_VERIFIER_SLUGS",
    "FINSEC_VERIFIER_VERSION",
    "FINSEC_YARA_FP_FN_SLUG",
    "FinSecModelBenchmarkMetrics",
    "FinSecOverlayBypassVerifier",
    "FinSecRoeComplianceVerifier",
    "FinSecYaraFpFnVerifier",
    "HarborAdapter",
    "Harness",
    "InterceptedTurnLog",
    "JudgeCalibrationDriftError",
    "LegalCitationVerifier",
    "RewardHackingBlockedError",
    "Rubric",
    "RuntimeConfig",
    "ScoreResult",
    "TaskItem",
    "Taskset",
    "VerifiersV1Adapter",
    "__version__",
    "adapt_verifiers_environment",
    "benchmark_manifest",
    "build_finsec_verifier_environments",
    "build_finsec_verifier_train_environments",
    "build_forward_enterprise_bench",
    "build_forward_enterprise_bench_train",
    "check_ngram_contamination",
    "compute_cohens_kappa",
    "compute_runtime_image_digest",
    "compute_spec_manifest_sha256",
    "evaluate_finsec_sovereign_lora_qualification",
    "finsec_benchmark_manifest",
    "load_harbor_directory",
    "resolve_environment_spec",
    "resolve_finsec_environment_spec",
]
