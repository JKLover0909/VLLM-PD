"""Architecture guard: the generic engine must not import either domain application."""
import ast
from pathlib import Path

import pytest

CORE_DIR = Path(__file__).resolve().parents[2] / "agent_core"
ALL_FORBIDDEN_ROOTS = ("msm_agent", "abnormal_agent", "domain", "agent.domain")


def _core_files():
    return sorted(CORE_DIR.rglob("*.py"))


def _imported_modules(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            # Relative imports stay inside agent_core and are always allowed.
            if node.level == 0 and node.module:
                modules.append(node.module)
    return modules


def _is_forbidden(module: str) -> bool:
    return any(module == root or module.startswith(root + ".") for root in ALL_FORBIDDEN_ROOTS)


@pytest.mark.parametrize("path", _core_files(), ids=lambda p: str(p.relative_to(CORE_DIR)))
def test_agent_core_has_no_msm_or_domain_imports(path):
    bad = [module for module in _imported_modules(path) if _is_forbidden(module)]
    assert bad == [], f"{path.relative_to(CORE_DIR)} imports {bad}"


def test_domain_pairs_are_glob_derived():
    domains = sorted(p.name for p in (CORE_DIR.parent / "domain").iterdir() if p.is_dir() and (p / "__init__.py").exists())
    assert domains == ["abnormal", "demo", "fivem1e", "mms", "msm"]  # update expected list ONLY via this test failing when a domain is added


def test_forbidden_roots_cover_all_spellings():
    bad = ["msm_agent", "msm_agent.service", "abnormal_agent", "abnormal_agent.kb",
           "domain.msm", "domain.abnormal.tools", "agent.domain", "agent.domain.msm.graph"]
    good = ["agent_core.llm", "agent_core", "domainlib", "msm_agentx"]
    for m in bad:
        assert _is_forbidden(m), m
    for m in good:
        assert not _is_forbidden(m), m


def test_core_package_is_present():
    assert (CORE_DIR / "config.py").is_file()
    assert (CORE_DIR / "safety" / "gate.py").is_file()
