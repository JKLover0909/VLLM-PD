"""Discover every domain package under ``agent/domain`` for the conformance suite."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest

AGENT_ROOT = Path(__file__).resolve().parents[2]
DOMAINS = sorted(
    p.name for p in (AGENT_ROOT / "domain").iterdir() if p.is_dir() and (p / "__init__.py").exists()
)


@pytest.fixture(params=DOMAINS)
def domain_id(request) -> str:
    """One parametrized run per domain found on disk."""
    return request.param
