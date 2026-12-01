"""Enforces the code layout: constants, functions and classes never share a module."""

import ast
from pathlib import Path

import pytest

PACKAGE_DIR = Path(__file__).resolve().parents[1] / "src" / "betting_system"
MODULES = sorted(p for p in PACKAGE_DIR.glob("*.py") if p.name not in {"__init__.py", "__main__.py"})
CONSTANTS_MODULE = "config.py"


def top_level_kinds(path: Path) -> set[str]:
    """Kinds of top-level definitions in a module: ``constants``, ``functions`` and/or ``classes``."""
    kinds = set()
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            kinds.add("functions")
        elif isinstance(node, ast.ClassDef):
            kinds.add("classes")
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            kinds.add("constants")
    return kinds


@pytest.mark.parametrize("path", MODULES, ids=lambda p: p.name)
def test_module_has_a_single_kind_of_content(path):
    kinds = top_level_kinds(path)
    assert len(kinds) <= 1, f"{path.name} mixes {sorted(kinds)}; split it into separate modules"


@pytest.mark.parametrize("path", MODULES, ids=lambda p: p.name)
def test_constants_only_live_in_config(path):
    if path.name != CONSTANTS_MODULE:
        assert "constants" not in top_level_kinds(path), f"move the constants of {path.name} to config.py"
