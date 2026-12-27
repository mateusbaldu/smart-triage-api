import argparse
import ast
import subprocess
import sys
from collections import defaultdict, deque
from pathlib import Path

SOURCE_ROOTS = ("app", "scripts")
UNIT_TESTS_ROOT = "tests/unit"
INTEGRATION_TESTS_ROOT = "tests/integration"
GLOBAL_FOUNDATION_FILES = frozenset(
    {
        "pyproject.toml",
        "uv.lock",
        "tests/conftest.py",
        "tests/unit/conftest.py",
        "app/config.py",
        "app/database.py",
        "app/main.py",
    }
)


def normalize_rel_path(raw_path: str) -> str:
    return raw_path.strip().replace("\\", "/").removeprefix("./")


def path_to_module(rel_path: str) -> str | None:
    normalized = normalize_rel_path(rel_path)
    if not normalized.endswith(".py"):
        return None
    without_ext = normalized[:-3]
    parts = [part for part in without_ext.split("/") if part]
    if not parts:
        return None
    if parts[-1] == "__init__":
        parts = parts[:-1]
    if not parts:
        return None
    return ".".join(parts)


def run_git(repo_root: Path, args: list[str]) -> list[str]:
    result = subprocess.run(
        ["git", *args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode != 0:
        return []
    return [normalize_rel_path(line) for line in result.stdout.splitlines() if line.strip()]


def git_ref_exists(repo_root: Path, ref: str) -> bool:
    result = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", ref],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode == 0


def collect_changed_files(repo_root: Path, base: str | None = None) -> list[str]:
    if base:
        return sorted(
            set(run_git(repo_root, ["diff", "--name-only", "--no-renames", f"{base}...HEAD"]))
        )

    working = set(run_git(repo_root, ["diff", "--name-only", "--no-renames", "HEAD"]))
    untracked = set(run_git(repo_root, ["ls-files", "--others", "--exclude-standard"]))
    combined = working | untracked
    if combined:
        return sorted(combined)

    if git_ref_exists(repo_root, "main"):
        return sorted(
            set(run_git(repo_root, ["diff", "--name-only", "--no-renames", "main...HEAD"]))
        )

    return []


def iter_python_files(repo_root: Path) -> list[str]:
    results: list[str] = []
    for root_name in (*SOURCE_ROOTS, UNIT_TESTS_ROOT):
        root_dir = repo_root / root_name
        if not root_dir.is_dir():
            continue
        for file_path in sorted(root_dir.rglob("*.py")):
            if "__pycache__" in file_path.parts:
                continue
            results.append(normalize_rel_path(str(file_path.relative_to(repo_root))))
    return results


def resolve_relative_module(current_module: str, is_package: bool, level: int) -> str:
    parts = current_module.split(".")
    package_parts = parts if is_package else parts[:-1]
    drop = level - 1
    if drop > len(package_parts):
        return ""
    if drop > 0:
        package_parts = package_parts[:-drop]
    return ".".join(package_parts)


def extract_imported_modules(file_path: Path, current_module: str, is_package: bool) -> set[str]:
    try:
        source = file_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(file_path))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return set()

    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            base_module = node.module or ""
            if node.level > 0:
                resolved = resolve_relative_module(current_module, is_package, node.level)
                if resolved and base_module:
                    base_module = f"{resolved}.{base_module}"
                elif resolved:
                    base_module = resolved
            if base_module:
                imported.add(base_module)
                for alias in node.names:
                    if alias.name != "*":
                        imported.add(f"{base_module}.{alias.name}")
    return imported


def build_reverse_import_graph(repo_root: Path) -> tuple[dict[str, str], dict[str, set[str]]]:
    module_to_path: dict[str, str] = {}
    imports_by_module: dict[str, set[str]] = {}
    reverse_graph: dict[str, set[str]] = defaultdict(set)

    for rel_path in iter_python_files(repo_root):
        module_name = path_to_module(rel_path)
        if not module_name:
            continue
        module_to_path[module_name] = rel_path
        is_package = rel_path.endswith("/__init__.py") or rel_path == "__init__.py"
        imports_by_module[module_name] = extract_imported_modules(
            repo_root / rel_path,
            module_name,
            is_package,
        )

    for module_name, imported in imports_by_module.items():
        for target in imported:
            reverse_graph[target].add(module_name)
            parts = target.split(".")
            while len(parts) > 1:
                parts.pop()
                prefix = ".".join(parts)
                if prefix in module_to_path:
                    reverse_graph[prefix].add(module_name)

    return module_to_path, reverse_graph


def is_unit_test_file(rel_path: str) -> bool:
    normalized = normalize_rel_path(rel_path)
    if not normalized.startswith(f"{UNIT_TESTS_ROOT}/"):
        return False
    return Path(normalized).name.startswith("test_") and normalized.endswith(".py")


def find_naming_matches(repo_root: Path, rel_path: str) -> set[str]:
    stem = Path(rel_path).stem
    if stem == "__init__":
        return set()
    unit_dir = repo_root / UNIT_TESTS_ROOT
    if not unit_dir.is_dir():
        return set()
    matches: set[str] = set()
    for test_file in unit_dir.rglob("test_*.py"):
        if test_file.stem == f"test_{stem}" or test_file.stem.startswith(f"test_{stem}_"):
            matches.add(normalize_rel_path(str(test_file.relative_to(repo_root))))
    return matches


def is_global_foundation_change(rel_path: str) -> bool:
    normalized = normalize_rel_path(rel_path)
    return normalized in GLOBAL_FOUNDATION_FILES or normalized.startswith("alembic/")


def _find_impacted_unit_tests(
    repo_root: Path,
    rel_path: str,
    module_to_path: dict[str, str],
    reverse_graph: dict[str, set[str]],
) -> set[str]:
    file_matches: set[str] = set()
    file_matches.update(find_naming_matches(repo_root, rel_path))
    start_module = path_to_module(rel_path)
    if not start_module:
        return file_matches

    visited: set[str] = {start_module}
    queue: deque[str] = deque([start_module])
    while queue:
        current = queue.popleft()
        for dependent in reverse_graph.get(current, set()):
            if dependent in visited:
                continue
            visited.add(dependent)
            dep_path = module_to_path.get(dependent)
            if dep_path and is_unit_test_file(dep_path):
                file_matches.add(dep_path)
            queue.append(dependent)
    return file_matches


def select_impacted_targets(repo_root: Path, changed_files: list[str]) -> tuple[list[str], str]:
    normalized_changes = [normalize_rel_path(path) for path in changed_files if path.strip()]
    if not normalized_changes:
        return [UNIT_TESTS_ROOT], "no changed files detected; running full unit suite"

    for changed in normalized_changes:
        if is_global_foundation_change(changed):
            return [UNIT_TESTS_ROOT], f"global foundation changed ({changed})"

    relevant_python = [
        path
        for path in normalized_changes
        if path.endswith(".py")
        and (
            any(path.startswith(f"{root}/") for root in SOURCE_ROOTS)
            or path.startswith(f"{UNIT_TESTS_ROOT}/")
            or path.startswith(f"{INTEGRATION_TESTS_ROOT}/")
        )
    ]
    if not relevant_python:
        return [], "no Python or configuration changes detected; skipping selective tests"

    only_integration = all(
        path.startswith(f"{INTEGRATION_TESTS_ROOT}/") for path in relevant_python
    )
    if only_integration:
        return (
            [],
            "only integration tests changed (requires Docker); run 'uv run task verify:full'",
        )

    module_to_path, reverse_graph = build_reverse_import_graph(repo_root)
    selected: set[str] = set()

    for changed in relevant_python:
        if is_unit_test_file(changed):
            if (repo_root / changed).is_file():
                selected.add(changed)
            continue

        if changed.startswith(f"{INTEGRATION_TESTS_ROOT}/"):
            continue

        file_matches = _find_impacted_unit_tests(repo_root, changed, module_to_path, reverse_graph)
        if not file_matches:
            return (
                [UNIT_TESTS_ROOT],
                f"no mapped unit tests for {changed}; falling back to full unit suite",
            )
        selected.update(file_matches)

    if not selected:
        return [UNIT_TESTS_ROOT], "no specific test files resolved; running full unit suite"

    ordered = sorted(selected)
    return ordered, f"selected {len(ordered)} impacted unit test file(s)"


def main() -> int:
    parser = argparse.ArgumentParser(description="Git-diff Test Impact Analysis runner.")
    parser.add_argument("--base", default=None, help="Git ref to diff against HEAD.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    changed_files = collect_changed_files(repo_root, base=args.base)
    targets, reason = select_impacted_targets(repo_root, changed_files)

    print(f"TIA: {reason}")
    if not targets:
        return 0

    print(f"TIA targets: {', '.join(targets)}")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--no-cov", *targets],
        cwd=repo_root,
        check=False,
    )
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
