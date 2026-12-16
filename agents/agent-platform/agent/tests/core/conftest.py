import os
os.environ["EMBEDDING_ENABLED"] = "false"   # unit tests never call an embedding server
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
