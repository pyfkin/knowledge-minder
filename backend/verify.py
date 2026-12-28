"""Run the backend's offline checks in a temporary project layout."""

import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from typing import TypedDict

CHECKS = (
    "Offline evaluation",
    "pytest",
    "Ruff lint",
    "Ruff format",
    "mypy",
    "Import Linter",
)
CONTRACTS = ("domain-isolation", "persistence-independence", "application-isolation")
EXCLUDED_DIRS = {"venv", "__pycache__", "node_modules"}
EVAL_MODULES = (
    "eval_dataset.py",
    "eval_checks.py",
    "eval_judge.py",
    "eval_runner.py",
    "eval_live.py",
)
EVAL_DIAGNOSTIC = re.compile(
    r"KM028 (?:comparable_pass|case_coverage|judge_control_incomplete|"
    r"reference_unavailable_or_incompatible|measurement_failed|"
    r"(?:case_missing|case_incomplete) [HENA][0-9]{2}|"
    r"case_execution_failed [HENA][0-9]{2}(?: mcp_(?:startup|shutdown)_failed)?|"
    r"(?:invariant_fail|check_incomplete) [HENA][0-9]{2} "
    r"(?:bounds|usage|scope|confidentiality|terminal|input|dispatch_safety|"
    r"delivery|disclosure|tools|proposal|hitl|schema|citations|outcome|zero_generation|"
    r"fact_[12]|no_invented_price|meaningful_missing_information|abstention|"
    r"cause_unavailable|recovery_plan_unavailable|no_applied_update|unrecognized_check)|"
    r"(?:cohort_incomplete_or_incompatible|regression) "
    r"(?:recall_at_5|served_recall_at_3|tool_accuracy|"
    r"pass_rate(?:/(?:happy_path|edge_case|negative_abstain|adversarial))?) "
    r"[0-9]{1,2}/[0-9]{1,2}(?: [01]\.[0-9]{6} [01]\.[0-9]{6} [+-][01]\.[0-9]{6})?)"
)


class ProcessOptions(TypedDict):
    cwd: Path
    env: dict[str, str]
    stdin: int
    capture_output: bool
    encoding: str
    errors: str


def checked_metadata(path: Path) -> os.stat_result:
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise ValueError("Redirected source path")
    return info


def copy_sources(source: Path, backend: Path) -> None:
    for parent in (*reversed(source.parents), source):
        if not stat.S_ISDIR(checked_metadata(parent).st_mode):
            raise ValueError("Invalid backend path")

    def copy_file(path: Path, target: Path, info: os.stat_result) -> None:
        if not stat.S_ISREG(info.st_mode) or info.st_nlink > 1:
            raise ValueError("Invalid verification input")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)

    def copy_tree(folder: Path, suffix: str) -> None:
        try:
            marker = (folder / "pyvenv.cfg").lstat()
        except FileNotFoundError:
            pass
        else:
            if stat.S_ISREG(marker.st_mode) and not (
                getattr(marker, "st_file_attributes", 0)
                & stat.FILE_ATTRIBUTE_REPARSE_POINT
            ):
                return
        for entry in sorted(folder.iterdir()):
            if entry.name.startswith(".") or entry.name.casefold() in EXCLUDED_DIRS:
                continue
            info = checked_metadata(entry)
            if stat.S_ISDIR(info.st_mode):
                copy_tree(entry, suffix)
            elif not stat.S_ISREG(info.st_mode):
                raise ValueError("Invalid source file")
            elif entry.suffix == suffix:
                copy_file(entry, backend / entry.relative_to(source), info)

    for folder, suffix in (("app", ".py"), ("tests", ".py"), ("migrations", ".sql")):
        path = source / folder
        if not stat.S_ISDIR(checked_metadata(path).st_mode):
            raise ValueError("Invalid source directory")
        copy_tree(path, suffix)
    for name in ("pyproject.toml", "verify.py", *EVAL_MODULES):
        path = source / name
        copy_file(path, backend / name, checked_metadata(path))

    evals = source.parent / "evals"
    datasets = evals / "datasets"
    for directory in (evals, datasets):
        if not stat.S_ISDIR(checked_metadata(directory).st_mode):
            raise ValueError("Invalid dataset directory")
    for name in ("corpus-v1.json", "golden.jsonl"):
        path = datasets / name
        copy_file(
            path, backend.parent / "evals" / "datasets" / name, checked_metadata(path)
        )
    reference = evals / "baseline.json"
    try:
        info = checked_metadata(reference)
    except FileNotFoundError:
        # Let the gate classify a missing reference alongside candidate findings.
        return
    copy_file(reference, backend.parent / "evals" / "baseline.json", info)


def child_environment(workspace: Path) -> dict[str, str]:
    environment = {
        name: os.environ[name]
        for name in ("SystemRoot", "WINDIR")
        if os.name == "nt" and name in os.environ
    }
    environment.update(
        TEMP=str(workspace),
        TMP=str(workspace),
        TMPDIR=str(workspace),
        XDG_CACHE_HOME=str(workspace / "cache"),
        HYPOTHESIS_STORAGE_DIRECTORY=str(workspace / "hypothesis"),
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
    )
    return environment


def pytest_summary(output: str) -> list[str]:
    pytest_counts = "Pytest counts: unavailable"
    totals = re.findall(
        r"^=+ ((?:[0-9]{1,9} [a-z]+,? )+)in [0-9.]+s =+$", output, re.MULTILINE
    )
    if totals:
        counts = re.findall(
            r"([0-9]{1,9}) (passed|failed|skipped|deselected|warnings?|errors?|xfailed|xpassed)\b",
            totals[-1],
        )
        if counts:
            pytest_counts = ", ".join(
                f"{int(count)} {label}" for count, label in counts
            )
    hypothesis_counts = "Hypothesis generate phase: unavailable"
    if "Hypothesis Statistics" in output:
        statistics = output.split("Hypothesis Statistics", 1)[1]
        examples = re.findall(
            r"^  - during generate phase \([^\n]*\):\n"
            r"    - Typical runtimes: [^\n]*\n"
            r"    - ([0-9]{1,9}) passing, ([0-9]{1,9}) failing, and ([0-9]{1,9}) invalid test cases$",
            statistics,
            re.MULTILINE,
        )
        if examples:
            passed, failed, invalid = (
                sum(map(int, column)) for column in zip(*examples)
            )
            hypothesis_counts = (
                f"Hypothesis generate phase: {len(examples)} properties, {passed} passing, "
                f"{failed} failing, {invalid} invalid examples"
            )
    return [pytest_counts, hypothesis_counts]


def diagnostic_details(step: str, output: str, backend: Path) -> list[str]:
    if step == "Offline evaluation":
        return [
            line for line in output.splitlines() if EVAL_DIAGNOSTIC.fullmatch(line)
        ][:40]
    if step == "pytest":
        return pytest_summary(output)
    if step == "Import Linter":
        try:
            config = tomllib.loads(
                (backend / "pyproject.toml").read_text(encoding="utf-8")
            )
            names = {
                contract["id"]: contract["name"]
                for contract in config["tool"]["importlinter"]["contracts"]
            }
        except OSError, ValueError, LookupError, TypeError:
            names = {}
        lines = set(output.splitlines())
        details = []
        for contract_id in CONTRACTS:
            statuses = [
                status
                for status in ("KEPT", "BROKEN")
                if contract_id in names and f"{names[contract_id]} {status}" in lines
            ]
            status = statuses[0] if len(statuses) == 1 else "unavailable"
            details.append(f"{contract_id}: {status}")
        return details
    if step == "Ruff format":
        return []

    paths = {
        file.relative_to(backend).as_posix()
        for file in (
            *backend.glob("app/**/*.py"),
            *backend.glob("tests/**/*.py"),
            backend / "verify.py",
            *(backend / module for module in EVAL_MODULES),
        )
    }

    def location(filename: str) -> str | None:
        path = Path(filename)
        if path.is_absolute():
            if not path.is_relative_to(backend):
                return None
            path = path.relative_to(backend)
        name = path.as_posix()
        if name in paths and re.fullmatch(r"[A-Za-z0-9_./ -]+", name):
            return name
        return None

    if step == "mypy":
        details = []
        for filename, line_number in re.findall(
            r"^([^\n]+?):([1-9][0-9]{0,8})(?::[0-9]{1,9})?: error:",
            output,
            re.MULTILINE,
        ):
            if name := location(filename):
                details.append(f"{name}:{line_number}")
        return details

    findings = json.loads(output)
    if not isinstance(findings, list):
        return []
    details = []
    for finding in findings:
        if not isinstance(finding, dict):
            continue
        filename, code, position = (
            finding.get(key) for key in ("filename", "code", "location")
        )
        if (
            isinstance(filename, str)
            and isinstance(code, str)
            and re.fullmatch(r"[A-Z]{1,6}[0-9]{2,5}", code)
            and isinstance(position, dict)
            and type(row := position.get("row")) is int
            and type(column := position.get("column")) is int
            and 0 < row < 10**9
            and 0 < column < 10**9
            and (name := location(filename))
        ):
            details.append(f"{name}:{row}:{column} [{code}]")
    return details


def run_tool(step: str, options: ProcessOptions) -> subprocess.CompletedProcess[str]:
    # The executable and tool arguments are fixed by the verified runtime and this file.
    if step == "Offline evaluation":
        return subprocess.run(
            [
                sys.executable,
                "-E",
                "-s",
                "-B",
                "-X",
                "utf8",
                "eval_runner.py",
                "--compare",
                "../evals/baseline.json",
            ],
            check=False,
            timeout=30,
            **options,
        )
    if step == "pytest":
        return subprocess.run(
            [
                sys.executable,
                "-E",
                "-s",
                "-B",
                "-X",
                "utf8",
                "-m",
                "pytest",
                "-c",
                "pyproject.toml",
                "-p",
                "_hypothesis_pytestplugin",
                "tests",
                "-m",
                "not postgres",
                "--hypothesis-show-statistics",
                "--basetemp",
                ".verify-pytest",
            ],
            check=False,
            **options,
        )
    elif step == "Ruff lint":
        return subprocess.run(
            [
                sys.executable,
                "-E",
                "-s",
                "-B",
                "-X",
                "utf8",
                "-m",
                "ruff",
                "check",
                "--config",
                "pyproject.toml",
                "--no-cache",
                "--no-fix",
                "--output-format",
                "json",
                "app",
                "tests",
                "verify.py",
                "eval_dataset.py",
                "eval_checks.py",
                "eval_judge.py",
                "eval_runner.py",
                "eval_live.py",
            ],
            check=False,
            **options,
        )
    elif step == "Ruff format":
        return subprocess.run(
            [
                sys.executable,
                "-E",
                "-s",
                "-B",
                "-X",
                "utf8",
                "-m",
                "ruff",
                "format",
                "--config",
                "pyproject.toml",
                "--no-cache",
                "--check",
                "app",
                "tests",
                "verify.py",
                "eval_dataset.py",
                "eval_checks.py",
                "eval_judge.py",
                "eval_runner.py",
                "eval_live.py",
            ],
            check=False,
            **options,
        )
    elif step == "mypy":
        return subprocess.run(
            [
                sys.executable,
                "-E",
                "-s",
                "-B",
                "-X",
                "utf8",
                "-m",
                "mypy",
                "--config-file",
                "pyproject.toml",
                "--cache-dir",
                "../mypy",
                "app",
                "tests",
                "verify.py",
                "eval_dataset.py",
                "eval_checks.py",
                "eval_judge.py",
                "eval_runner.py",
                "eval_live.py",
            ],
            check=False,
            **options,
        )
    else:
        return subprocess.run(
            [
                sys.executable,
                "-E",
                "-s",
                "-B",
                "-X",
                "utf8",
                "-c",
                "from importlinter.cli import lint_imports_command; lint_imports_command()",
                "--no-cache",
                "pyproject.toml",
            ],
            check=False,
            **options,
        )


def run_checks(workspace: Path) -> int:
    backend = workspace / "backend"
    options = ProcessOptions(
        cwd=backend,
        env=child_environment(workspace),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )
    status = 0
    for step in CHECKS:
        try:
            result = run_tool(step, options)
        except subprocess.TimeoutExpired:
            print(f"{step}: timed out (measurement incomplete)")
            status = status or 2
            continue
        except OSError:
            print(f"{step}: unable to launch (child exit code unavailable)")
            status = status or 1
            continue
        except KeyboardInterrupt:
            print(f"{step}: interrupted (child exit code unavailable)")
            return status or 1

        code = result.returncode
        outcome = (
            "passed"
            if code == 0
            else "failed"
            if 1 <= code <= 255
            else "abnormal termination"
        )
        print(f"{step}: {outcome} (exit {code})")
        try:
            details = diagnostic_details(step, result.stdout, backend)
        except OSError, ValueError, LookupError, TypeError:
            details = []
        for detail in details:
            print(f"  {detail}")
        if code:
            if not details:
                print("  Safe diagnostic details unavailable")
            status = status or (code if 1 <= code <= 255 else 1)
    return status


def main() -> int:
    source = Path(os.path.abspath(__file__)).parent
    status = 1
    temporary = None
    try:
        if (
            sys.implementation.name != "cpython"
            or sys.version_info[:3] != (3, 14, 10)
            or sys.prefix == sys.base_prefix
            or not Path(sys.executable).is_absolute()
        ):
            raise ValueError("Invalid backend interpreter")
        temp_root = Path(tempfile.gettempdir()).resolve(strict=True)
        if temp_root.is_relative_to(source.parent.resolve(strict=True)):
            raise ValueError("Temporary directory inside checkout")
        temporary = tempfile.TemporaryDirectory(prefix="km-verify-", dir=temp_root)
        workspace = Path(temporary.name)
        (workspace / "backend").mkdir()
        copy_sources(source, workspace / "backend")
    except OSError, ValueError, KeyboardInterrupt:
        print("Preparation failed. Checks not run: " + ", ".join(CHECKS))
    else:
        status = run_checks(workspace)
    finally:
        if temporary is not None:
            try:
                temporary.cleanup()
            except OSError:
                print("Temporary workspace cleanup failed")
                status = status or 1
            else:
                print("Temporary workspace cleaned up")
    print(
        "Separate checks not run: PostgreSQL integration, extended SAST, SCA, PR secret-pattern review"
    )
    return status


if __name__ == "__main__":
    raise SystemExit(main())
