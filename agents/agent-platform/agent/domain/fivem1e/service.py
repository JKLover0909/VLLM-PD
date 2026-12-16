"""Conversation service for the 5M1E Agent (read-only, no database)."""
from __future__ import annotations

import queue
import requests
import sqlite3
import threading
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

from agent_core.audit.trace import log
from agent_core.context_budget import select_context
from agent_core.context_builder import summarize, summary_prefix
from agent_core.llm import LLMBusy
from agent_core.transcript import TranscriptStore
from langgraph.checkpoint.sqlite import SqliteSaver

from . import config

from .client import Fivem1eApiError, Fivem1eAuthError, Fivem1eClient
from .context import SUMMARY_SYSTEM
from . import views
from .ctx_store import CtxStore
from .graph import build_graph
from .graph.state import Ctx
from .guards import FALLBACK_NO_DATA
from .kb_guide import GuideKB
from .llm import LLMClient
from .streaming import Cancelled, cancelled, set_cancel

_STREAM_END = object()
MAX_GRAPHS = 32
MSG_INTERNAL = "Đã xảy ra lỗi khi xử lý câu hỏi, vui lòng thử lại sau."
MSG_LLM_DOWN = "Không kết nối được máy chủ LLM, vui lòng thử lại sau."
MSG_API = "Không đọc được dữ liệu báo cáo, vui lòng thử lại sau."
SUMMARY_EVENT = {"type": "plan", "label": "Đang tóm tắt hội thoại", "steps": ["tóm tắt hội thoại"]}


class ThreadBusy(RuntimeError):
    """One thread already has a turn in flight."""

    def __init__(self, thread_id: str):
        super().__init__(f"Hội thoại {thread_id} đang xử lý câu trước.")
        self.thread_id = thread_id


class Fivem1eService:
    def __init__(
        self,
        llm: LLMClient | None = None,
        db_path: Path | None = None,
        checkpointer: Any | None = None,
    ):
        self.llm = llm or LLMClient()
        self._kb = GuideKB()
        self._cache_lock = threading.Lock()
        self._thread_locks: dict[str, threading.Lock] = {}
        self._cancels: dict[str, threading.Event] = {}
        self._graphs: OrderedDict[str, Any] = OrderedDict()
        self._conn = None
        injected_checkpointer = checkpointer is not None
        if checkpointer is None:
            path = Path(db_path or config.AGENT_DB)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(
                str(path), check_same_thread=False, timeout=30
            )
            checkpointer = SqliteSaver(self._conn)
        self.checkpointer = checkpointer
        store_path = (
            ":memory:"
            if (injected_checkpointer and db_path is None)
            else Path(db_path or config.AGENT_DB)
        )
        self._transcript = TranscriptStore(store_path)
        self._ctx = CtxStore(store_path)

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

    def get_graph_for_client(self, client: Fivem1eClient):
        key = getattr(client, "token", "") or getattr(client, "username", "") or "default"
        with self._cache_lock:
            if key in self._graphs:
                self._graphs.move_to_end(key)
            else:
                self._graphs[key] = build_graph(
                    client=client, llm=self.llm, checkpointer=self.checkpointer, kb=self._kb
                )
                while len(self._graphs) > MAX_GRAPHS:
                    self._graphs.popitem(last=False)
            return self._graphs[key]

    def _seed(self, graph, thread_id: str) -> list[dict] | None:
        """Checkpointed history of a thread that has no transcript rows yet."""
        if self._transcript.has_rows(thread_id):
            return None
        history = graph.get_state(self._cfg(thread_id)).values.get("history") or []
        seed = [
            {"role": m["role"], "content": m.get("content") or ""}
            for m in history
            if m.get("role") in ("user", "assistant")
        ]
        return seed or None

    def _build_ctx(self, thread_id: str, notify: Callable[[], None] | None = None) -> Ctx:
        try:
            if not self._transcript.has_rows(thread_id):
                return Ctx()
            ctx_start_id, summary, upto = self._ctx.get(thread_id)
            rows = self._transcript.messages_tail(
                thread_id, after_id=max(ctx_start_id, upto), limit=400
            )
            kept, dropped = select_context(
                rows,
                config.HISTORY_BUDGET_TOKENS,
                {"role": "system", "content": summary} if summary else None,
            )
            if dropped:
                try:
                    result = summarize(
                        dropped,
                        summary,
                        budget_tokens=config.HISTORY_BUDGET_TOKENS,
                        min_drop_tokens=config.SUMMARY_MIN_DROP_TOKENS,
                        system_prompt=SUMMARY_SYSTEM,
                        chat=self._summary_chat if notify is None else self._notified(notify),
                    )
                    if result is not None:
                        summary, upto = result
                        self._ctx.set_summary(thread_id, summary, upto)
                except Cancelled:
                    raise
                except Exception as exc:  # noqa: BLE001 - a failed summary never blocks the answer
                    log("fivem1e.context.summary_failed", thread_id=thread_id, error=str(exc)[:200])
            return Ctx(
                ctx=[{"role": m["role"], "content": m["content"]} for m in kept],
                ctx_prefix=summary_prefix(summary),
            )
        except Cancelled:
            raise
        except Exception as exc:  # noqa: BLE001 - a failed context never blocks the answer
            log("fivem1e.context.build_failed", thread_id=thread_id, error=str(exc)[:200])
            return Ctx()

    def _summary_chat(self, messages: list[dict]) -> str:
        if cancelled():
            raise Cancelled()
        msg = self.llm.chat(
            messages,
            max_tokens=config.SUMMARY_MAX_TOKENS,
            gate_timeout_s=1.0,
        )
        return msg.get("content") or ""

    def _notified(self, notify: Callable[[], None]) -> Callable[[list[dict]], str]:
        def chat(messages: list[dict]) -> str:
            notify()  # the summary LLM call can take seconds: tell the client first
            return self._summary_chat(messages)
        return chat

    def _record(self, thread_id: str, message: str, out: dict, seed: list[dict] | None) -> None:
        if out["answer"] == FALLBACK_NO_DATA:
            return
        try:
            self._transcript.append_turn(
                thread_id,
                user_text=message,
                answer=out["answer"],
                steps=out["steps"],
                seed=seed,
            )
        except Exception as exc:  # noqa: BLE001 - a failed transcript write never blocks the answer
            log("fivem1e.transcript.append_failed", thread_id=thread_id, error=str(exc)[:200])

    def _ask_unlocked(
        self,
        client: Fivem1eClient,
        thread_id: str,
        message: str,
        *,
        views_delivered: bool = False,
    ) -> dict[str, Any]:
        graph = self.get_graph_for_client(client)
        cfg = self._cfg(thread_id)
        seed = self._seed(graph, thread_id)
        ctx = self._build_ctx(thread_id)
        ctx.views_delivered = views_delivered
        turn_views = views.start_turn()
        try:
            result = graph.invoke(
                {"messages": [{"role": "user", "content": message}]},
                config=cfg,
                context=ctx,
                durability="exit",
            )
        finally:
            views.end_turn()
        out = {
            "answer": result.get("answer") or "",
            "tool_calls": result.get("tool_calls") or [],
            "steps": result.get("steps") or [],
            "pills": result.get("pills") or [],
            "views": turn_views,
            "artifact": None,
        }
        self._record(thread_id, message, out, seed)
        return out

    def ask(
        self,
        client: Fivem1eClient,
        thread_id: str,
        message: str,
        *,
        _locked: bool = False,
        views_delivered: bool = False,
    ) -> dict[str, Any]:
        if _locked:
            return self._ask_unlocked(client, thread_id, message, views_delivered=views_delivered)
        with self._guard(thread_id):
            return self._ask_unlocked(client, thread_id, message, views_delivered=views_delivered)

    def ask_stream(
        self,
        client: Fivem1eClient,
        thread_id: str,
        message: str,
        *,
        views_delivered: bool = False,
    ) -> Iterator[dict]:
        lock = self._lock(thread_id)
        if not lock.acquire(blocking=False):
            raise ThreadBusy(thread_id)

        events: queue.Queue = queue.Queue()
        cancel = threading.Event()
        with self._cache_lock:
            self._cancels[thread_id] = cancel

        def fail(code: str, message: str, exc: BaseException | None) -> None:
            if exc is not None:
                # Server log only; repr may hold upstream text (LLM or 5M1E response body).
                log("fivem1e.ask.error", thread_id=thread_id, code=code, error=repr(exc)[:300])
            events.put({"type": "error", "code": code, "message": message})

        def work() -> None:
            set_cancel(cancel)
            turn_views = views.start_turn()
            try:
                graph = self.get_graph_for_client(client)
                cfg = self._cfg(thread_id)
                seed = self._seed(graph, thread_id)
                ctx = self._build_ctx(thread_id, notify=lambda: events.put(dict(SUMMARY_EVENT)))
                ctx.views_delivered = views_delivered
                for event in graph.stream(
                    {"messages": [{"role": "user", "content": message}]},
                    config=cfg,
                    context=ctx,
                    stream_mode="custom",
                    durability="exit",
                ):
                    events.put(event)
                st = graph.get_state(cfg).values
                out = {
                    "answer": st.get("answer") or "",
                    "tool_calls": st.get("tool_calls") or [],
                    "steps": st.get("steps") or [],
                    "pills": st.get("pills") or [],
                    "views": turn_views,
                    "artifact": None,
                }
                self._record(thread_id, message, out, seed)
                events.put({"type": "done", "result": out})
            except Cancelled:
                fail("CANCELLED", "Đã dừng theo yêu cầu", None)
            except Fivem1eAuthError as exc:
                fail("AUTH", str(exc), exc)
            except Fivem1eApiError as exc:
                fail("API", MSG_API, exc)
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
                views.end_turn()
                with self._cache_lock:
                    if self._cancels.get(thread_id) is cancel:
                        self._cancels.pop(thread_id, None)
                lock.release()
                events.put(_STREAM_END)

        threading.Thread(target=work, name=f"fivem1e-ask-{thread_id}", daemon=True).start()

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
