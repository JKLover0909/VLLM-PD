"""Fake MsmClient cho unit test — không gọi mạng."""
from __future__ import annotations

import threading
from copy import deepcopy


class FakeClient:
    def __init__(self, tables: dict[str, list[dict]], username: str = "admin"):
        self.tables = tables
        self.username = username
        self.writes: list[tuple[str, str, dict]] = []

    def rows(self, api_id: str, params: dict | None = None) -> list[dict]:
        rows = list(self.tables.get(api_id, []))
        for key, want in (params or {}).items():
            if key in ("page", "perPage"):
                continue
            if key.endswith("__eq"):
                field = key[:-4]
                rows = [r for r in rows if r.get(field) == want]
            elif key.endswith("__icontains"):
                field = key[:-11]
                rows = [r for r in rows if str(want).lower() in str(r.get(field) or "").lower()]
            elif "__" not in key:
                rows = [r for r in rows if r.get(key) == want]
        return rows

    def write(self, api_id: str, payload: dict, verb: str = "update") -> dict:
        self.writes.append((api_id, verb, payload))
        return {"requestId": "fake"}

    def upload(self, name: str, data: bytes, mime: str) -> str:
        return f"https://files.test/{name}"

    def verify(self) -> None:
        return None


class FakeServiceClient(FakeClient):
    """FakeClient with pagination, failure injection and a call counter (thread-safe)."""

    def __init__(self, tables: dict[str, list[dict]], username: str = "admin", *,
                 totals: dict[str, int] | None = None,
                 fail: dict[str, Exception] | None = None,
                 no_pagination: bool = False):
        super().__init__(tables, username)
        self.totals = dict(totals or {})
        self.fail = dict(fail or {})
        self.no_pagination = no_pagination
        self.calls = 0
        self._calls_lock = threading.Lock()

    def get(self, api_id: str, params: dict | None = None) -> dict:
        key = api_id
        if params and params.get("machineId"):
            key = f"{api_id}|{params['machineId']}"
        if key in self.fail:
            raise self.fail[key]
        if api_id in self.fail:
            raise self.fail[api_id]
        with self._calls_lock:
            self.calls += 1
        rows = FakeClient.rows(self, api_id, params)
        pagination = None if self.no_pagination else {"totalRecords": self.totals.get(api_id, len(rows))}
        return {"rows": rows, "pagination": pagination}


class FakeLLM:
    """LLM giả: trả lần lượt các message trong `script`, ghi lại đúng request đã nhận."""

    def __init__(self, script: list[dict]):
        self.script = deepcopy(script)
        self.calls: list[dict] = []
        self.i = 0

    def chat(self, messages, tools=None, tool_choice=None, **kwargs):
        self.calls.append({"messages": deepcopy(messages),
                           "tools": [t["function"]["name"] for t in tools or []],
                           **kwargs})
        if self.i >= len(self.script):
            raise AssertionError("FakeLLM hết script")
        item = self.script[self.i]
        self.i += 1
        return deepcopy(item)


class BlockingFakeLLM:
    """FakeLLM chặn ở lần chat đầu để test khoá theo thread (ThreadBusy)."""

    def __init__(self, script: list[dict], started: threading.Event, release: threading.Event):
        self.inner = FakeLLM(script)
        self.started = started
        self.release = release

    def chat(self, messages, tools=None, tool_choice=None):
        self.started.set()
        if not self.release.wait(timeout=10):
            raise AssertionError("BlockingFakeLLM: release không được set")
        return self.inner.chat(messages, tools, tool_choice)


class StubKB:
    """KB giả cho test grounding: trả bản sao `hits` (tối đa k) hoặc ném `raises`; ghi lại câu hỏi."""

    def __init__(self, hits=None, raises=None):
        self.hits = list(hits or [])
        self.raises = raises
        self.queries: list[str] = []

    def search(self, query, k=5):
        self.queries.append(query)
        if self.raises is not None:
            raise self.raises
        return deepcopy(self.hits[:k])


class FakeEmbeddingProvider:
    """Embedding giả, không gọi mạng: mỗi chiều = số lần các từ của một nhóm khái niệm xuất hiện (+0.01)."""

    def __init__(self, concepts, model="fake-embed", raises=None, query_raises=None):
        self.concepts = [[w.lower() for w in group] for group in concepts]
        self.model = model
        self.raises = raises
        self.query_raises = query_raises
        self.text_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    def _vec(self, text):
        t = text.lower()
        return [float(sum(t.count(w) for w in group)) for group in self.concepts] + [0.01]

    def embed_texts(self, texts):
        self.text_calls.append(list(texts))
        if self.raises is not None:
            raise self.raises
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        self.query_calls.append(text)
        if self.query_raises is not None:
            raise self.query_raises
        return self._vec(text)
