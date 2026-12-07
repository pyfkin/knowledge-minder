# KM-009 — Verification and Engineering Constraints

## Objective and approval

Complete the Homework #4 engineering baseline with one reproducible offline backend verification command. The approved design starts on `feature/architecture-security` at the KM-008 commit `50b58300c60a8ccbdcfa2027723251ba06e80d16`. Stage 2 authorizes this specification only. Implementation requires explicit approval of this specification.

Preserve the application and public API, OpenAPI, database schema, migrations, connection lifecycle, test selection, dependency declarations, lockfile, and installed environment. Follow [ADR 0001](../../docs/adr/0001-architecture-and-ai-boundary.md), the [architecture overview](../../docs/architecture/overview.md), and the [threat model](../../docs/security/threat-model.md).

## Local verification command

Create `backend/verify.py` as a small standard-library Python wrapper. Run it from the repository root with the existing backend interpreter.

Windows PowerShell

```powershell
& .\backend\.venv\Scripts\python.exe -I -S -B .\backend\verify.py
```

Linux

```sh
./backend/.venv/bin/python -I -S -B backend/verify.py
```

Resolve the source layout from the script's location. Verify that the executing interpreter is CPython 3.14.10 in a virtual environment using `sys.implementation`, `sys.version_info`, and `sys.prefix` versus `sys.base_prefix`. Launch the backend checks through the absolute `sys.executable`. Keep the virtual environment's launcher path when it is a symlink to the base Python. The Windows interpreter and wrapper startup flags were confirmed during Stage 2. Linux compatibility remains unverified until the command is exercised on Linux with the existing backend environment.

Use the wrapper flags `-I -S -B` to isolate its startup, skip `site` initialization, and avoid bytecode writes. Launch child Python processes with `-E -s -B -X utf8` and the explicitly constructed environment. Child processes require normal `site` initialization to import the installed tools and the temporary backend working directory on the import path. Use argument lists with `subprocess` and no shell. Invoke Import Linter through its installed `lint-imports` entry point, `importlinter.cli:lint_imports_command`, using the same interpreter. The runner must neither invoke uv nor install, resolve, upgrade, or synchronize anything. It must run without external network access, Docker, the development database, or real credentials.

Run all five mandatory checks in this order from the temporary `backend` directory. Preserve the existing `pyproject.toml` configuration.

| Step | Required invocation or behavior |
| --- | --- |
| Pytest | `python -m pytest -c pyproject.toml -p _hypothesis_pytestplugin tests -m "not postgres" --hypothesis-show-statistics`. Set `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` for the process and keep pytest scratch and cache files in the temporary workspace. |
| Ruff lint | `python -m ruff check --config pyproject.toml --no-cache --no-fix --output-format json app tests verify.py`. Use the configured `S` rules and the existing scoped test exception. |
| Ruff format | `python -m ruff format --config pyproject.toml --no-cache --check app tests verify.py`. |
| mypy | `python -m mypy --config-file pyproject.toml app tests verify.py`. Set its cache directory inside the temporary workspace. |
| Import Linter | Use `lint-imports --no-cache pyproject.toml` through the entry point described above. Run both configured contracts. |

Return zero only when all five checks execute and exit successfully and the temporary workspace is cleaned up. Continue with later checks after an individual check fails or cannot launch if the workspace remains usable. Return the first tool exit code in the range 1 to 255. Use exit 1 if the first failure is preparation, launch, abnormal termination, cleanup, or a child status outside that range. Report the actual child status when available. When preparation fails, identify any checks that could not run. Preserve the original failure if cleanup also fails and report the cleanup failure separately using safe fields.

## Temporary workspace and diagnostics

Create a temporary project root outside the main checkout. Copy ordinary `.py` files under `backend/app` and `backend/tests`, the required `.sql` files under `backend/migrations`, `backend/pyproject.toml`, and `backend/verify.py`, preserving their relative paths. Validate the source paths and path components before reading or descending. Reject symlinks, junctions, special files, and other filesystem redirections on the selected paths. Exclude real dotenv files, credentials, virtual environments, caches, Git metadata, and unrelated files. Confirm the temporary root is outside the checkout before copying.

Use the copied `backend` directory as each check's working directory. Avoid uv dotenv loading by invoking Python directly. Application settings derive the root `.env` path from the copied `config.py`, so that lookup also points into the temporary project. A change of working directory or a `load_dotenv` flag alone would leave the absolute application settings path exposed. Existing tests may create and use their own synthetic dotenv fixtures in temporary locations.

Build the child environment from an allowlist of required system variables, such as Windows `SystemRoot`, and explicit verification settings. Point scratch and cache locations into the temporary workspace. Exclude inherited credentials, DSNs, debugging settings, `PYTHONPATH`, `PYTEST_ADDOPTS`, and other uncontrolled pytest options. Use managed temporary storage and clean it up on normal completion and failure. The temporary layout isolates the verification inputs for the existing tools and tests. OS-level access restrictions and network isolation require separate controls.

Capture child stdout and stderr. Report only validated fields: the step name, actual exit code when available, available pytest counts and Hypothesis statistics, Ruff rule IDs, relative source locations, and statuses of the known `domain-isolation` and `persistence-independence` contracts. Validate numeric fields, identifiers, and locations against the expected format and selected files. Omit unrestricted tool output, exception messages, source snippets, credentials, DSNs, and payloads. If details cannot be parsed safely, retain the step name, outcome, and actual exit code and state that details are unavailable. Keep parsing local to the checks and avoid a reusable diagnostic framework.

## Verification effectiveness

Perform intentional mutations only in disposable source copies. Use the existing backend interpreter and installed tools throughout. Keep the main checkout and its virtual environment free of experiment changes.

| Experiment | Required evidence |
| --- | --- |
| Clean run | All five checks execute and exit zero. The wrapper exits zero and reports available pytest and Hypothesis counts and both contract statuses. Treat 78 database-independent tests, 9 PostgreSQL tests, 87 total tests, and 400 generated Hypothesis examples as historical KM-008 figures. Use observed counts in the new report. |
| Architecture violation | In a disposable copy, add `from app.core import config as config` to `backend/app/domain/__init__.py`. Import Linter must report `domain-isolation` as broken and exit nonzero. The wrapper must also exit nonzero. Reuse the earlier KM-007 experiments for the other import-graph cases. |
| Security violation | Add an ordinary Python probe under `backend/tests` with a synthetic hardcoded password assignment that triggers `S105`. Ruff and the wrapper must exit nonzero. Report the rule and relative location and assert that the synthetic literal is absent from the published output. Confirm that safe subsequent checks still run. |
| Tool launch failure | In a disposable copy of `verify.py`, change only the Import Linter step's executable to an absolute path that is confirmed missing inside the disposable workspace. Verify that the wrapper identifies the step as unable to launch, publishes a useful safe summary, and exits nonzero. Label this result as a simulated launch failure. Establish actual tool availability separately from the clean run. Keep the installed virtual environment in place and use no production test hook. |
| Dotenv and environment exclusion | Put a synthetic dotenv file with a unique marker at the root of a disposable source project. Set a different synthetic marker as a credential and a `KM_TEST_POSTGRES_DSN` in the parent environment. Verify that the runtime workspace excludes the source dotenv file, child environments exclude the inherited test values, and published output contains neither marker. Existing synthetic dotenv fixture tests must still pass. |
| Restoration | Restore the clean inputs or use a fresh disposable copy. Repeat the command and verify exit zero, five successful checks, and temporary workspace cleanup. |

## Engineering constraints and documentation

Put both root-level commands directly in [AGENTS.md](../../AGENTS.md). Use the [README](../../README.md) for setup prerequisites, platform verification status, scope of each check, diagnostic behavior, and troubleshooting. Explicitly identify PostgreSQL integration, extended SAST, SCA, and the PR secret-pattern review as separate procedures outside the mandatory local command. Keep the existing disposable PostgreSQL procedure with an explicit test DSN and preserve the extended SAST procedure in [KM-008](03-security-baseline-and-guardrails.md#static-analysis).

Preserve existing valid engineering rules and add concise requirements covering the following.

- Follow ADR 0001 and the threat model. Preserve the domain's separation from application infrastructure and persistence's independence from HTTP and service orchestration. Keep both Import Linter contracts active. Their coverage is the static import graph and the named rules.
- Apply the Dependency Approval Gate before dependency changes, installation, resolution, sync, or upgrades. Present the purpose, exact versions and sources, and the runtime, transitive dependency, and lockfile impact relevant to the request. Obtain explicit approval before proceeding.
- Prevent direct and indirect access to real secrets during engineering checks. Prohibit committing real secret files and hardcoding real credentials. Use the minimum permissions and data needed. Repository instructions guide behavior and Git ignore rules control Git path handling. Enforced file access restrictions come from separately configured OS or sandbox controls.
- Prohibit `shell=True`, `eval`, unsafe deserialization, and unjustified suppression of security findings. Obtain explicit approval for each narrowly scoped security exception and document the rule, location, rationale, and residual risk.
- Publish safe diagnostics and report only evidence from actual checks. Distinguish current runs, historical results, simulations, failures, skipped checks, and incomplete verification.

### Accepted SCA limitation

Preserve this historical evidence in the README and future PR report. On 2026-12-07, `uv 0.13.10` used OSV for the KM-008 audit targeting Windows x64 and CPython 3.14.10. The expected target-specific package count was 39. The audit reported 40 audited packages, zero vulnerabilities, zero adverse statuses, and exit 0. The exact audited dependency set and the completeness of the response remain unverified. These reported counts do not establish complete dependency coverage or the absence of vulnerabilities.

R-04 remains **UNRESOLVED**, with its verification limitation explicitly accepted for the current educational milestone. Preserve the separate audit procedure and keep advisory queries subject to separate explicit approval. Do not repeat the audit or reopen R-04 in KM-009.

## Full PR secret-pattern review

Reconfirm the local merge base of the feature branch and `origin/main` before final verification. The approved base is `f54077f1966e7ebacdfd65a27f47ba10a05079a5`. Use local Git metadata without fetching. If the merge base differs, report the discrepancy and resolve the review range before claiming PR-wide coverage.

Inspect path and mode metadata before requesting content. Cover the added lines in the complete base-to-final diff for KM-007, KM-008, and KM-009, and check staged and unstaged layers separately so an overridden staged addition is still reviewed. Read explicitly approved untracked files in full. Use exact approved path filters, no patch context, and no external diff or text conversion. Treat renames as removal and addition for review. Review the tracked `.env.example` only for placeholders. Exclude real dotenv files, private-key files, virtual environments, filesystem redirections, and unapproved paths before reading content. If a sensitive path is newly added or tracked, report it using safe path metadata and require explicit resolution without opening it.

Apply the four [KM-008 review categories](03-security-baseline-and-guardrails.md#local-secret-pattern-review): private-key headers, common token prefixes, credential-bearing URLs, and suspicious assignments to sensitive variables. Validate detection for each category with synthetic inputs and assert that matched text and values are absent from diagnostics. Report only safe relative paths, locations, and rule categories, with any locally established placeholder or synthetic classification. Record binary and excluded paths as coverage limitations. The review covers the selected local changes. It does not cover the full Git history. Do not install Gitleaks or add a permanent scanner for this task.

## Scope and acceptance

The complete KM-009 task may change only this specification, `backend/verify.py`, `README.md`, and `AGENTS.md`. Stage 2 creates this specification only. Git Hooks remain deferred. Git configuration changes, CI/CD, application changes, and dependency or environment changes are outside scope.

After explicit implementation approval, accept KM-009 when the following conditions are met.

1. The documented entry point uses the existing backend environment and passes all five checks on Windows. Report actual results for any Linux run or record Linux as unverified. Check that the local command has no setup, dependency, network, Docker, database, or real-secret requirements.
2. Record positive, negative, and restored runs, with expected failure attribution, actual exit status, sensitive-value exclusion, and cleanup evidence. State which results were simulated.
3. Verify the approved PR range, finish the secret-pattern review with safe reporting, and check relative documentation links and the final Git diff. Confirm that all changes fit the approved scope and that no application, API, database, dependency, or environment changes were introduced.
4. Report PostgreSQL integration, extended SAST, SCA, and PR secret-pattern review separately from the local command. Preserve the historical SCA evidence and unresolved R-04 status.
