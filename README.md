# fwdi-verifiers

Apache-2.0 composable environments, local mount and command guard helpers, enterprise verifier packs, and **`Forward-EnterpriseBench`** for RL post-training and hosted evaluations from Forward Intelligence (`fwdi.ai`).

Compatible with upstream `verifiers v1` environments and `Harbor` tasksets.

## Install

```bash
pip install fwdi-verifiers
# With enterprise validation extras:
pip install "fwdi-verifiers[enterprise]"
# With upstream Prime `verifiers` (`verifiers.v1`, >=0.4.0,<1.0) adapter support:
pip install "fwdi-verifiers[verifiers]"
```

Pair with the unified Forward CLI (`fwdi`) to run single-turn hosted evaluations (`$0` sandbox compute on Forward Inference; interrupted runs fail and must be resubmitted):

```bash
uv tool install fwdi
fwdi eval run forward/enterprise-bench --model "$GRID_MODEL_ID" --seeds 3 --hosted
```

## Composable Core (`Taskset x Harness x RuntimeConfig x Rubric`)

`AntiRewardHackingProxy` is an in-process SDK helper that filters withheld grading paths from local mount dicts, checks command strings against exfiltration patterns, and records turn digests in memory. Dedicated sandboxed Hosted Evaluation workers and a network interception proxy are planned. `compute_runtime_image_digest()` returns a deterministic `sha256` digest of the environment manifest text rather than a registry-mirrored container image digest.

```python
from fwdi_verifiers import (
    AntiRewardHackingProxy,
    Environment,
    Rubric,
    build_forward_enterprise_bench,
    resolve_environment_spec,
)
from fwdi_verifiers.compat.verifiers_v1 import adapt_verifiers_environment
from fwdi_verifiers.packs.legal_citation import LegalCitationVerifier
from fwdi_verifiers.packs.enterprise_erp import EnterpriseErpPolicyVerifier
from fwdi_verifiers.packs.document_extraction import DocumentExtractionVerifier
from fwdi_verifiers.packs.calibrated_judge import CalibratedJudgeVerifier

suite = resolve_environment_spec("forward/enterprise-bench")
assert suite is not None
print(f"{suite.slug}@{suite.version}: {len(suite.taskset.tasks)} held-out tasks")
```

## Enterprise Verifier Packs

| Pack | Module | What it verifies today |
| --- | --- | --- |
| **Legal & Citation** | `fwdi_verifiers.packs.legal_citation` | Deterministic boundary-safe matching of required and forbidden citation text (optional `citation_auditor` callback in SDK; no external authoritative corpus checker wired by default) |
| **Enterprise ERP & Policy** | `fwdi_verifiers.packs.enterprise_erp` | Deterministic nested JSON/dict state comparison paired with regex PII (email/SSN/CPF/IBAN/keys) and prompt-injection checks (optional `pii_scanner` callback in SDK) |
| **Document Extraction** | `fwdi_verifiers.packs.document_extraction` | Strict JSON structure and field/table cell span fidelity (exact numeric spans and text token overlap; no live Docling pipeline wired inside default scoring) |
| **Calibrated Judge** | `fwdi_verifiers.packs.calibrated_judge` | Fail-closed Cohen's `kappa` check against paired boolean human and judge labels (optional `judge_fn` callback; falls back to `rubric_keywords` coverage when unset) |

## Forward-EnterpriseBench v1

`Forward-EnterpriseBench` ships **100 held-out test tasks** (`25` per pack) plus a **20-task disjoint training split** (`forward/enterprise-bench-train`) verified for zero 13-gram overlap.

Inspect the manifest and verify decontamination offline:

```bash
fwdi-verifiers bench info
fwdi-verifiers bench verify-decontam
fwdi-verifiers bench manifest
```

## Reproducing the international suite

Pin `forward/enterprise-bench@2.0.0` to run 124 evaluation tasks, including 24 new
cases for the US, EU (GDPR and AI Act), UK, Latin America and Asia-Pacific.
Unversioned requests keep the original 100-task suite. Both versions compare
against the same 20 training tasks. Cases are synthetic. The legal pack checks
specific required citations; the ERP fixture grades reported JSON state rather
than certifying a real external transaction.

```bash
fwdi-verifiers bench --suite-version 2.0.0 info
fwdi-verifiers bench --suite-version 2.0.0 manifest > manifest.json
fwdi-verifiers bench --suite-version 2.0.0 verify-decontam > overlap.json
```

Check that `overlapCount` is zero for 13-grams and keep the manifest with the
run. Record the actual image digest, model revision, seed and grader versions
separately. For the judge pack, supply independent paired human and model
labels from a calibration split. Halt if the kappa check fails. Compare
acceptance rates by `slice_tag`, reporting sample counts and failed cases.
The manifest is reproducibility metadata, not a measured model score.

## License

Apache License 2.0. See [LICENSE](LICENSE).
