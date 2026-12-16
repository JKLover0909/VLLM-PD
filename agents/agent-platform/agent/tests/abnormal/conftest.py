import os
import sys
import tempfile
from pathlib import Path

os.environ["AGENT_DATA_DIR"] = tempfile.mkdtemp(prefix="abnormal-test-data-")
os.environ["AGENT_LOG_DIR"] = tempfile.mkdtemp(prefix="abnormal-test-logs-")

ROOT = Path(__file__).resolve().parents[3]
AGENT_DIR = ROOT / "agent"
APPS_DIR = AGENT_DIR / "apps" / "abnormal"

for p in (str(ROOT), str(AGENT_DIR), str(APPS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ["EMBEDDING_ENABLED"] = "false"
