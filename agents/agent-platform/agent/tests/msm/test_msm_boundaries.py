"""Kiểm tra ranh giới kiến trúc: Đảm bảo không rò rỉ mã Abnormal vào MSM."""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # agent/


def test_no_abnormal_domain_imports():
    """Kiểm tra toàn bộ file python của MSM không import abnormal_agent hoặc domain.abnormal."""
    roots = (ROOT / "domain" / "msm", ROOT / "apps" / "msm")
    forbidden = ("abnormal_agent", "domain.abnormal", "agent.domain.abnormal")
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
                        for prefix in forbidden:
                            assert not alias.name.startswith(prefix), f"{p}: imports {alias.name}"
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    for prefix in forbidden:
                        assert not mod.startswith(prefix), f"{p}: imports from {mod}"
