"""Optional local embedding server: API shape with a fake encoder; torch never imported."""
import ast
import sys
from pathlib import Path

from fastapi.testclient import TestClient

AGENT = Path(__file__).resolve().parents[2]
APPS = AGENT / "apps"
if str(APPS) not in sys.path:
    sys.path.insert(0, str(APPS))

import embedding_server as es  # noqa: E402

HEAVY = ("torch", "sentence_transformers")


class FakeEncoder:
    def __init__(self):
        self.calls = []

    def encode(self, texts):
        self.calls.append(list(texts))
        return [[float(len(t)), 1.0] for t in texts]


def _client(enc=None):
    enc = enc or FakeEncoder()
    return TestClient(es.create_app(lambda: enc)), enc


def test_import_does_not_load_torch():
    assert not any(m in sys.modules for m in HEAVY)
    assert es.app is not None


def test_no_module_level_heavy_import_anywhere():
    bad = []
    for p in list(AGENT.glob("agent_core/**/*.py")) + list(AGENT.glob("domain/**/*.py")) \
            + list(APPS.glob("*.py")) + list(APPS.glob("*/*.py")):
        for node in ast.parse(p.read_text(encoding="utf-8")).body:
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            if any(n.split(".")[0] in HEAVY for n in names):
                bad.append(str(p))
    assert bad == []


def test_health_and_embeddings():
    client, enc = _client()
    with client as c:
        assert c.get("/health").json() == {"status": "ok", "model": "bge-m3"}
        r = c.post("/v1/embeddings", json={"model": "bge-m3", "input": ["ab", "c"]})
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "list" and body["model"] == "bge-m3"
    assert [d["index"] for d in body["data"]] == [0, 1]
    assert body["data"][0]["embedding"] == [2.0, 1.0]
    assert enc.calls == [["ab", "c"]]


def test_string_input_is_one_item():
    client, enc = _client()
    with client as c:
        r = c.post("/v1/embeddings", json={"input": "xin chào"})
    assert len(r.json()["data"]) == 1 and enc.calls == [["xin chào"]]


def test_bad_inputs():
    client, _ = _client()
    with client as c:
        assert c.post("/v1/embeddings", json={"input": []}).status_code == 400
        assert c.post("/v1/embeddings", json={"input": ["a"] * (es.MAX_INPUTS + 1)}).status_code == 413


def test_encoder_failure_is_500():
    class Broken:
        def encode(self, texts):
            raise RuntimeError("cuda oom")
    client, _ = _client(Broken())
    with client as c:
        assert c.post("/v1/embeddings", json={"input": ["a"]}).status_code == 500


ROOT = AGENT.parent


def test_run_script_and_unit():
    import subprocess
    script = ROOT / "scripts" / "run_embedding.sh"
    assert subprocess.run(["bash", "-n", str(script)]).returncode == 0
    s = script.read_text(encoding="utf-8")
    assert ".venv-embedding" in s and "embedding_server:app" in s and "127.0.0.1" in s
    unit = (ROOT / "scripts" / "systemd" / "msm-embedding.service").read_text(encoding="utf-8")
    assert "embedding_server:app --host 127.0.0.1 --port 8733" in unit and "Restart=always" in unit
    assert "msm-embedding" not in (ROOT / "scripts" / "systemd" / "msm-agent.service").read_text(encoding="utf-8")


def test_ops_doc_and_gitignore():
    doc = (ROOT / "docs" / "operations" / "20_Embedding_Service.md").read_text(encoding="utf-8")
    for s in ("## Kiểm tra sức khỏe", "## Log", "## Dự phòng BM25", "/health",
              "bge-m3-embedding", "EMBEDDING_COOLDOWN_S", "192.168.10.188:8733"):
        assert s in doc, s
    gi = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "agent/.venv-embedding/" in gi and "agent/eval/msm/results/retrieval_latest.json" in gi
