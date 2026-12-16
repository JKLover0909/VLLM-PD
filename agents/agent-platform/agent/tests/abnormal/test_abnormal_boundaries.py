"""Kiểm tra ranh giới kiến trúc: Đảm bảo không rò rỉ mã MSM, IP cũ hoặc import sai."""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # agent/


def test_no_msm_domain_imports():
    """Kiểm tra toàn bộ file python của Abnormal không import msm_agent hoặc domain.msm."""
    roots = (ROOT / "domain" / "abnormal", ROOT / "apps" / "abnormal")
    for root in roots:
        for p in root.rglob("*.py"):
            if ".venv" in p.parts or "__pycache__" in p.parts:
                continue
            code = p.read_text(encoding="utf-8")
            try:
                tree = ast.parse(code, filename=str(p))
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith("msm_agent"), f"{p}: imports {alias.name}"
                        assert not alias.name.startswith("domain.msm"), f"{p}: imports {alias.name}"
                        assert not alias.name.startswith("domain.fivem1e"), f"{p}: imports {alias.name}"
                        assert not alias.name.startswith("domain.demo"), f"{p}: imports {alias.name}"
                        assert not alias.name.startswith("agent.domain"), f"{p}: imports {alias.name}"
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    assert not mod.startswith("msm_agent"), f"{p}: imports from {mod}"
                    assert not mod.startswith("domain.msm"), f"{p}: imports from {mod}"
                    assert not mod.startswith("domain.fivem1e"), f"{p}: imports from {mod}"
                    assert not mod.startswith("domain.demo"), f"{p}: imports from {mod}"
                    assert not mod.startswith("agent.domain"), f"{p}: imports from {mod}"


def test_no_msm_ip_leaks():
    """Kiểm tra không có IP của MSM (192.84.100.67) rò rỉ vào code hoặc knowledge của Abnormal."""
    disallowed = "192.84.100.67"
    for p in (ROOT.parent / "knowledge" / "abnormal").glob("*.md"):
        assert disallowed not in p.read_text(encoding="utf-8"), f"IP {disallowed} in {p}"
    for p in (ROOT / "domain" / "abnormal").rglob("*.py"):
        assert disallowed not in p.read_text(encoding="utf-8"), f"IP {disallowed} in {p}"


def test_agent_core_is_domain_agnostic():
    """Kiểm tra agent_core không import domain bất kỳ."""
    core_dir = ROOT / "agent_core"
    for p in core_dir.rglob("*.py"):
        if ".venv" in p.parts or "__pycache__" in p.parts:
            continue
        code = p.read_text(encoding="utf-8")
        try:
            tree = ast.parse(code, filename=str(p))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("domain."), f"{p}: core imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("domain."), f"{p}: core imports from {mod}"
