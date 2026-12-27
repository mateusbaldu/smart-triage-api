from pathlib import Path

import pytest

from scripts import test_tia
from scripts.test_tia import (
    collect_changed_files,
    path_to_module,
    resolve_relative_module,
    select_impacted_targets,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_file(base: Path, rel_path: str, content: str) -> None:
    target = base / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")


def test_path_to_module_handles_regular_and_init_files() -> None:
    assert path_to_module("app/services/s3_service.py") == "app.services.s3_service"
    assert path_to_module("app/services/__init__.py") == "app.services"
    assert path_to_module("README.md") is None


def test_resolve_relative_module_handles_levels_and_packages() -> None:
    assert resolve_relative_module("app.services.sub.worker", False, 1) == "app.services.sub"
    assert resolve_relative_module("app.services.sub.worker", False, 2) == "app.services"
    assert resolve_relative_module("app.services.sub", True, 1) == "app.services.sub"
    assert resolve_relative_module("app.services", True, 5) == ""


def test_select_direct_unit_test_file_change() -> None:
    targets, _ = select_impacted_targets(REPO_ROOT, ["tests/unit/test_schemas.py"])
    assert targets == ["tests/unit/test_schemas.py"]


def test_select_source_module_resolves_direct_unit_test() -> None:
    targets, _ = select_impacted_targets(REPO_ROOT, ["app/services/s3_service.py"])
    assert "tests/unit/test_s3_service.py" in targets
    assert targets != ["tests/unit"]


def test_select_schema_change_resolves_transitive_dependents() -> None:
    targets, _ = select_impacted_targets(REPO_ROOT, ["app/schemas/ticket.py"])
    assert "tests/unit/test_schemas.py" in targets
    assert "tests/unit/test_llm_service.py" in targets


def test_global_foundation_change_falls_back_to_full_unit_suite() -> None:
    targets_pyproject, _ = select_impacted_targets(REPO_ROOT, ["pyproject.toml"])
    targets_conftest, _ = select_impacted_targets(REPO_ROOT, ["tests/unit/conftest.py"])
    targets_alembic, _ = select_impacted_targets(REPO_ROOT, ["alembic/versions/0001.py"])
    assert targets_pyproject == ["tests/unit"]
    assert targets_conftest == ["tests/unit"]
    assert targets_alembic == ["tests/unit"]


def test_non_python_change_skips_selective_tests() -> None:
    targets, reason = select_impacted_targets(REPO_ROOT, ["README.md"])
    assert targets == []
    assert "skipping" in reason


def test_empty_changed_files_runs_full_unit_suite(tmp_path: Path) -> None:
    targets, reason = select_impacted_targets(tmp_path, [])
    assert targets == ["tests/unit"]
    assert "no changed files" in reason


def test_only_integration_tests_changed_skips_with_hint(tmp_path: Path) -> None:
    targets, reason = select_impacted_targets(tmp_path, ["tests/integration/test_health_api.py"])
    assert targets == []
    assert "verify:full" in reason


def test_unmapped_source_change_falls_back_to_full_unit_suite(tmp_path: Path) -> None:
    _write_file(tmp_path, "app/services/orphan.py", "def run() -> int:\n    return 1\n")
    targets, reason = select_impacted_targets(tmp_path, ["app/services/orphan.py"])
    assert targets == ["tests/unit"]
    assert "falling back" in reason


def test_reverse_import_graph_is_order_independent_for_package_prefixes(tmp_path: Path) -> None:
    _write_file(
        tmp_path,
        "app/api/route.py",
        "from app.services.worker.sub import run\n",
    )
    _write_file(tmp_path, "app/services/worker/__init__.py", "")
    _write_file(tmp_path, "app/services/worker/sub.py", "def run() -> int:\n    return 1\n")
    _write_file(
        tmp_path,
        "tests/unit/test_route.py",
        "from app.api.route import run\n",
    )
    _write_file(
        tmp_path,
        "tests/unit/test_worker.py",
        "from app.services.worker import sub\n",
    )

    targets, _ = select_impacted_targets(tmp_path, ["app/services/worker/__init__.py"])
    assert targets == ["tests/unit/test_route.py", "tests/unit/test_worker.py"]


def test_relative_import_is_tracked_in_reverse_graph(tmp_path: Path) -> None:
    _write_file(tmp_path, "app/services/__init__.py", "")
    _write_file(tmp_path, "app/services/helper.py", "VALUE = 1\n")
    _write_file(tmp_path, "app/services/consumer.py", "from .helper import VALUE\n")
    _write_file(
        tmp_path,
        "tests/unit/test_consumer.py",
        "from app.services.consumer import VALUE\n",
    )

    targets, _ = select_impacted_targets(tmp_path, ["app/services/helper.py"])
    assert targets == ["tests/unit/test_consumer.py"]


def test_collect_changed_files_modes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def fake_run_git(repo_root: Path, args: list[str]) -> list[str]:
        calls.append(args)
        if args == ["diff", "--name-only", "--no-renames", "origin/main...HEAD"]:
            return ["app/a.py", "app/a.py"]
        if args == ["diff", "--name-only", "--no-renames", "HEAD"]:
            return ["app/b.py"]
        if args == ["ls-files", "--others", "--exclude-standard"]:
            return ["app/c.py"]
        if args == ["diff", "--name-only", "--no-renames", "main...HEAD"]:
            return ["app/d.py"]
        return []

    monkeypatch.setattr(test_tia, "run_git", fake_run_git)
    monkeypatch.setattr(test_tia, "git_ref_exists", lambda _root, ref: ref == "main")

    assert collect_changed_files(tmp_path, base="origin/main") == ["app/a.py"]
    assert collect_changed_files(tmp_path) == ["app/b.py", "app/c.py"]

    def fake_clean_git(repo_root: Path, args: list[str]) -> list[str]:
        if args == ["diff", "--name-only", "--no-renames", "main...HEAD"]:
            return ["app/d.py"]
        return []

    monkeypatch.setattr(test_tia, "run_git", fake_clean_git)
    assert collect_changed_files(tmp_path) == ["app/d.py"]


def test_mixed_diff_with_unmapped_source_falls_back_to_full_unit_suite(tmp_path: Path) -> None:
    _write_file(tmp_path, "app/services/orphan.py", "def run() -> int:\n    return 1\n")
    _write_file(tmp_path, "tests/unit/test_schemas.py", "def test_ok() -> None:\n    pass\n")

    targets, reason = select_impacted_targets(
        tmp_path,
        ["app/services/orphan.py", "tests/unit/test_schemas.py"],
    )
    assert targets == ["tests/unit"]
    assert "orphan.py" in reason


def test_unit_helper_tracks_importers_and_falls_back_when_unmapped(tmp_path: Path) -> None:
    _write_file(tmp_path, "tests/unit/helpers.py", "VALUE = 1\n")
    _write_file(
        tmp_path,
        "tests/unit/test_using_helper.py",
        "from tests.unit.helpers import VALUE\n",
    )
    _write_file(tmp_path, "tests/unit/unused_helper.py", "VALUE = 2\n")
    _write_file(tmp_path, "tests/unit/test_schemas.py", "def test_ok() -> None:\n    pass\n")

    mapped_targets, _ = select_impacted_targets(tmp_path, ["tests/unit/helpers.py"])
    assert mapped_targets == ["tests/unit/test_using_helper.py"]

    unmapped_targets, reason = select_impacted_targets(
        tmp_path,
        ["tests/unit/unused_helper.py", "tests/unit/test_schemas.py"],
    )
    assert unmapped_targets == ["tests/unit"]
    assert "unused_helper.py" in reason
