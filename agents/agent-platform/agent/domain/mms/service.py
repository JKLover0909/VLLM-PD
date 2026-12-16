"""Conversation service for the MMS Agent (read-only, no database access besides checkpoints)."""
from __future__ import annotations

import queue
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import requests
from agent_core.audit.trace import log
from agent_core.config import paths_for
from agent_core.llm import LLMBusy
from langgraph.checkpoint.sqlite import SqliteSaver

from .client import MmsViewClient
from .graph.build import build_graph
from .llm import LLMClient
from .prompts import normalize_language
from .streaming import Cancelled, set_cancel

_STREAM_END = object()
MSG_INTERNAL = "Đã xảy ra lỗi khi xử lý câu hỏi, vui lòng thử lại sau."
MSG_LLM_DOWN = "Không kết nối được máy chủ LLM, vui lòng thử lại sau."


class ThreadBusy(RuntimeError):
    """One thread already has a turn in flight."""

    def __init__(self, thread_id: str):
        super().__init__(f"Hội thoại {thread_id} đang xử lý câu trước.")
        self.thread_id = thread_id


class MmsService:
    def __init__(
        self,
        view_client: MmsViewClient | None = None,
        llm: LLMClient | None = None,
        db_path: Path | None = None,
    ):
        self.view_client = view_client or MmsViewClient()
        self.llm = llm or LLMClient()
        self._db_path = Path(db_path) if db_path is not None else paths_for("mms").agent_db
        self._cache_lock = threading.Lock()
        self._thread_locks: dict[str, threading.Lock] = {}
        self._cancels: dict[str, threading.Event] = {}
        self._graph = None
        self._checkpointer = None
        self._checkpointer_cm = None
        self.checkpointer = None

    def _ensure_checkpointer(self):
        """Create the SqliteSaver from ``db_path`` lazily, once; the connection stays open via the context manager."""
        if self._checkpointer is None:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            cm = SqliteSaver.from_conn_string(str(self._db_path))
            self._checkpointer = cm.__enter__()
            self._checkpointer_cm = cm
            self.checkpointer = self._checkpointer
        return self._checkpointer

    def get_graph(self):
        with self._cache_lock:
            if self._graph is None:
                self._graph = build_graph(
                    client=self.view_client,
                    llm=self.llm,
                    checkpointer=self._ensure_checkpointer(),
                )
            return self._graph

    @staticmethod
    def _cfg(thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}}

    def _lock(self, thread_id: str) -> threading.Lock:
        with self._cache_lock:
            return self._thread_locks.setdefault(thread_id, threading.Lock())

    @contextmanager
    def _guard(self, thread_id: str):
        lock = self._lock(thread_id)
        if not lock.acquire(blocking=False):
            raise ThreadBusy(thread_id)
        try:
            yield
        finally:
            lock.release()

    @staticmethod
    def _out(thread_id: str, values: dict) -> dict[str, Any]:
        return {
            "thread_id": thread_id,
            "answer": values.get("answer") or "",
            "steps": values.get("steps") or [],
            "tool_calls": values.get("tool_calls") or [],
        }

    def _ask_unlocked(
        self, thread_id: str, message: str, ui_language: str | None = None
    ) -> dict[str, Any]:
        graph = self.get_graph()
        result = graph.invoke(
            {
                "messages": [{"role": "user", "content": message}],
                "ui_language": normalize_language(ui_language),
            },
            config=self._cfg(thread_id),
        )
        return self._out(thread_id, result)

    def ask(
        self, thread_id: str, message: str, ui_language: str | None = None
    ) -> dict[str, Any]:
        with self._guard(thread_id):
            return self._ask_unlocked(thread_id, message, ui_language)

    def ask_stream(
        self, thread_id: str, message: str, ui_language: str | None = None
    ) -> Iterator[dict]:
        lang = normalize_language(ui_language)
        lock = self._lock(thread_id)
        if not lock.acquire(blocking=False):
            raise ThreadBusy(thread_id)

        events: queue.Queue = queue.Queue()
        cancel = threading.Event()
        with self._cache_lock:
            self._cancels[thread_id] = cancel

        def fail(code: str, text: str, exc: BaseException | None) -> None:
            if exc is not None:
                log("mms.ask.error", thread_id=thread_id, code=code, error=repr(exc)[:300])
            events.put({"type": "error", "code": code, "message": text})

        def work() -> None:
            set_cancel(cancel)
            try:
                graph = self.get_graph()
                cfg = self._cfg(thread_id)
                for event in graph.stream(
                    {
                        "messages": [{"role": "user", "content": message}],
                        "ui_language": lang,
                    },
                    config=cfg,
                    stream_mode="custom",
                ):
                    events.put(event)
                out = self._out(thread_id, graph.get_state(cfg).values)
                events.put({"type": "done", "result": out})
            except Cancelled:
                fail("CANCELLED", "Đã dừng theo yêu cầu", None)
            except LLMBusy as exc:
                fail("LLM_BUSY", str(exc), exc)
            except ThreadBusy as exc:
                fail("THREAD_BUSY", str(exc), exc)
            except (requests.ConnectionError, requests.Timeout) as exc:
                fail("LLM_DOWN", MSG_LLM_DOWN, exc)
            except Exception as exc:  # noqa: BLE001
                fail("INTERNAL", MSG_INTERNAL, exc)
            finally:
                set_cancel(None)
                with self._cache_lock:
                    if self._cancels.get(thread_id) is cancel:
                        self._cancels.pop(thread_id, None)
                lock.release()
                events.put(_STREAM_END)

        threading.Thread(target=work, name=f"mms-ask-{thread_id}", daemon=True).start()

        def iterator() -> Iterator[dict]:
            while True:
                item = events.get()
                if item is _STREAM_END:
                    return
                yield item

        return iterator()

    def stop(self, thread_id: str) -> None:
        with self._cache_lock:
            cancel = self._cancels.get(thread_id)
        if cancel is not None:
            cancel.set()
