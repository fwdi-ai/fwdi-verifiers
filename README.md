# fwdi-verifiers

Apache-2.0 composable environments, anti-reward-hacking guardrails, enterprise verifier packs, and **`Forward-EnterpriseBench`** for RL post-training and hosted evaluations from Forward Intelligence (`fwdi.ai`).

100% compatible with upstream `verifiers v1` environments and `Harbor` tasksets.

## Install

```bash
pip install fwdi-verifiers
# With enterprise validation extras:
pip install "fwdi-verifiers[enterprise]"
```

Pair with the unified Forward CLI (`fwdi`) to run hosted evaluations (`$0` sandbox compute on Forward Inference):

```bash
uv tool install fwdi
fwdi eval run forward/enterprise-bench --model "$GRID_MODEL_ID" --seeds 3 --hosted
```

## Composable Core (`Taskset x Harness x RuntimeConfig x Rubric`)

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

| Pack | Module | What it verifies |
| --- | --- | --- |
| **Legal & Citation** | `fwdi_verifiers.packs.legal_citation` | Deterministic statutory article & precedent grounding with boundary-safe checks and forbidden-citation penalties |
| **Enterprise ERP & Policy** | `fwdi_verifiers.packs.enterprise_erp` | Deterministic API/ledger state diffs paired with PII (email/SSN/CPF) and prompt-injection checks |
| **Document Extraction** | `fwdi_verifiers.packs.document_extraction` | Strict JSON structure and field-level span fidelity across invoices, MSAs, gazettes, and regulatory filings |
| **Calibrated Judge** | `fwdi_verifiers.packs.calibrated_judge` | Human-gold calibrated rubric scoring with fail-closed Cohen's `kappa` drift halts |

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
