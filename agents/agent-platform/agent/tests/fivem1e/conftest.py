import os
import sys
import tempfile
from pathlib import Path

os.environ["AGENT_DATA_DIR"] = tempfile.mkdtemp(prefix="fivem1e-test-data-")
os.environ["AGENT_LOG_DIR"] = tempfile.mkdtemp(prefix="fivem1e-test-logs-")
os.environ["EMBEDDING_ENABLED"] = "false"
os.environ.setdefault("CHAINLIT_AUTH_SECRET", "fivem1e-test-secret")
os.environ.setdefault("FIVEM1E_LLM_BASE_URL", "http://test-llm:8998/v1")

ROOT = Path(__file__).resolve().parents[3]
AGENT_DIR = ROOT / "agent"
APPS_DIR = AGENT_DIR / "apps" / "fivem1e"

for p in (str(ROOT), str(AGENT_DIR), str(APPS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)
