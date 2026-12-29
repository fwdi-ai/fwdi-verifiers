# Working in `fwdi-ai/fwdi-verifiers`

Standalone Apache-2.0 repository for **`fwdi-verifiers`** — composable RL environments, enterprise verifier packs, and `Forward-EnterpriseBench` for Forward Intelligence (`https://fwdi.ai`).

## Repository Topology & Public OSS Hygiene

- **Umbrella superproject:** Mounted at `packages/verifiers` (`L0-common-base`, public, `branch = .`) in `fwdi-ai/workspace`. Keep `test` and `main` aligned with superproject gitlinks.
- **Compatibility:** Supports Python `>=3.11` (tested across `3.11`, `3.12`, and `3.13`), upstream `verifiers` (`verifiers.v1`, `>=0.4.0,<1.0`), and `Harbor` tasksets.
- **Public OSS hygiene:** Never commit internal issue IDs, customer identifiers, private infrastructure hostnames, or credentials.

## Branch & Promotion Policy

- Feature PRs target **`test`** (`--base test`). Start from `fwdi-ai/workspace` with `make branch MODULE=verifiers BRANCH=feat/<topic>` and publish via `uv run python scripts/dev/submodule_pull_request.py --submodule verifiers --title "<conventional title>" --ready`.
- Release PRs promote accepted `test` commits to **`main`** (`--base main`), then tag `vX.Y.Z` to publish to PyPI via OIDC trusted publishing.
- Never push directly to `test` or `main` or bypass branch rulesets.

## Planning & Estimation

- Anchor all plans and sequencing to **milestones** and their hierarchy (Initiative → Project → Milestone → Parent issue → Sub-issue) — never calendar days or weeks.

## Local Quality Gate

```bash
uvx ruff@0.15.12 format --check src tests
uvx ruff@0.15.12 check src tests
uv run --isolated --no-project --python 3.11 --with mypy==1.20.2 --with types-pyyaml --with pytest mypy src tests
uv run --isolated --no-project --python 3.11 --with pyright==1.1.409 --with pytest --with pyyaml pyright src tests
uv run pytest tests -q
```

Before releasing, verify wheel packaging (`uv build && uvx twine check --strict dist/*`) and upstream `verifiers` adapter compatibility.
