"""Lớp dịch vụ trung tâm (AbnormalService) điều phối Agent, kiểm soát luồng và lưu trữ SQLite."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import queue
import sqlite3
import threading
import uuid
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

import requests
from agent_core.audit.trace import log
from agent_core.context_budget import select_context
from agent_core.llm import LLMBusy
from agent_core.session import is_session_stale
from agent_core.transcript import TranscriptStore
from langgraph.checkpoint.sqlite import SqliteSaver

from . import config
from .client import AbnormalClient, AbnormalApiError, AbnormalAuthError
from .domain import make_direct_url
from .graph import build_graph
from .graph.state import Ctx
from .kb import KB
from .llm import LLMClient
from .rules import _fold
from .streaming import Cancelled, set_cancel, step_label


def _plan_label(message: str, form_id: Optional[str]) -> str:
    """Derive a Vietnamese plan label from the request instead of a fixed string."""
    folded = _fold(message)
    if ("thong ke" in folded or "theo san pham" in folded
            or "theo may" in folded or "may nao nhieu" in folded):
        scope = "machine" if "may" in folded or "thiet bi" in folded else "product"
        return step_label("get_statistics", {"scope": scope})
    if form_id:
        return step_label("get_report_detail", {"form_id": form_id})
    return step_label("search_reports")


_INDEX_SCHEMA = """
CREATE TABLE IF NOT EXISTS threads_index (
    thread_id TEXT PRIMARY KEY,
    username TEXT NOT NULL,
    title TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_threads_username ON threads_index (username);

CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    tool_calls TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_thread ON messages (thread_id);

CREATE TABLE IF NOT EXISTS feedbacks (
    id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL,
    message_id TEXT NOT NULL,
    username TEXT NOT NULL,
    score INTEGER NOT NULL,
    comment TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_feedbacks_thread ON feedbacks (thread_id);

CREATE TABLE IF NOT EXISTS pending_actions (
    action_id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    params TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_pending_thread ON pending_actions (thread_id);
"""

_STREAM_END = object()
MAX_GRAPHS = 32
MSG_LLM_DOWN = "Không kết nối được máy chủ LLM, vui lòng thử lại sau."


class ThreadBusy(RuntimeError):
    """Báo lỗi khi một phiên chat đang bận xử lý câu trước."""

    def __init__(self, thread_id: str):
        super().__init__(f"Hội thoại {thread_id} đang xử lý câu trước.")
        self.thread_id = thread_id


class AbnormalService:
    """Quản lý các phiên hội thoại, đồng thời nhiều người dùng, chống xung đột tài nguyên."""

    def __init__(
        self,
        db_path: Path = config.AGENT_DB,
        kb: Optional[KB] = None,
        llm: Optional[LLMClient] = None,
    ):
        self.engine: str = "graph"
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.kb = kb or KB()
        self.llm = llm or LLMClient()

        self._thread_locks: dict[str, threading.Lock] = {}
        self._cancels: dict[str, threading.Event] = {}
        self._cache_lock = threading.Lock()
        self._graphs: OrderedDict[str, Any] = OrderedDict()

        # Checkpointer SqliteSaver và TranscriptStore trên cùng file DB của domain
        # (luôn nhận db_path tường minh, không dùng mặc định toàn cục của agent_core).
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=30)
        self._saver = SqliteSaver(self._conn)
        self._transcript = TranscriptStore(self.db_path)

        # Khởi tạo SQLite metadata
        self._index_lock = threading.Lock()
        self._init_db()

    def _init_db(self) -> None:
        with self._index_lock:
            with sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=30) as conn:
                conn.executescript(_INDEX_SCHEMA)
                conn.commit()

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

    def get_graph_for_client(self, client: AbnormalClient):
        key = getattr(client, "token", "") or getattr(client, "username", "") or "default"
        with self._cache_lock:
            if key in self._graphs:
                self._graphs.move_to_end(key)
            else:
                self._graphs[key] = build_graph(
                    client=client, kb=self.kb, llm=self.llm, checkpointer=self._saver
                )
                while len(self._graphs) > MAX_GRAPHS:
                    self._graphs.popitem(last=False)
            return self._graphs[key]

    def _upsert_thread(self, thread_id: str, title: Optional[str] = None) -> None:
        username = thread_id.split(":", 1)[0]
        now = dt.datetime.now().isoformat()
        new_title = (title or "Hội thoại mới").strip()[:60]
        with self._index_lock:
            with sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=30) as conn:
                row = conn.execute(
                    "SELECT title FROM threads_index WHERE thread_id = ?",
                    (thread_id,),
                ).fetchone()
                if row is None:
                    conn.execute(
                        "INSERT INTO threads_index (thread_id, username, title, created_at, updated_at)"
                        " VALUES (?, ?, ?, ?, ?)",
                        (thread_id, username, new_title, now, now),
                    )
                else:
                    keep = row[0] or new_title
                    conn.execute(
                        "UPDATE threads_index SET title = ?, updated_at = ? WHERE thread_id = ?",
                        (keep, now, thread_id),
                    )
                conn.commit()

    def create_thread(self, username: str, title: Optional[str] = None) -> str:
        tid = f"{username}:{uuid.uuid4().hex[:12]}"
        self._upsert_thread(tid, title)
        return tid

    def update_thread_title(self, thread_id: str, title: str) -> None:
        title_clean = (title or "").strip()
        if not title_clean or len(title_clean) > 60:
            raise ValueError("Tiêu đề không được rỗng và không quá 60 ký tự")
        now = dt.datetime.now().isoformat()
        with self._index_lock:
            with sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=30) as conn:
                cur = conn.execute(
                    "UPDATE threads_index SET title = ?, updated_at = ? WHERE thread_id = ?",
                    (title_clean, now, thread_id),
                )
                if cur.rowcount == 0:
                    raise KeyError(thread_id)
                conn.commit()

    def delete_thread(self, thread_id: str) -> None:
        with self._guard(thread_id):
            with self._index_lock:
                with sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=30) as conn:
                    cur = conn.execute(
                        "DELETE FROM threads_index WHERE thread_id = ?", (thread_id,)
                    )
                    if cur.rowcount == 0:
                        raise KeyError(thread_id)
                    conn.execute("DELETE FROM messages WHERE thread_id = ?", (thread_id,))
                    conn.execute("DELETE FROM feedbacks WHERE thread_id = ?", (thread_id,))
                    conn.execute("DELETE FROM pending_actions WHERE thread_id = ?", (thread_id,))
                    conn.commit()

            self._transcript.delete_thread(thread_id)
            self._saver.delete_thread(thread_id)

            with self._cache_lock:
                self._cancels.pop(thread_id, None)

    def list_threads(self, username: str) -> list[dict]:
        with self._index_lock:
            with sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=30) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    "SELECT thread_id, title, created_at, updated_at FROM threads_index"
                    " WHERE username = ? ORDER BY updated_at DESC",
                    (username,),
                ).fetchall()
                return [dict(r) for r in rows]

    def get_thread(self, thread_id: str) -> dict:
        with self._index_lock:
            with sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=30) as conn:
                conn.row_factory = sqlite3.Row
                row = conn.execute(
                    "SELECT thread_id, title FROM threads_index WHERE thread_id = ?",
                    (thread_id,),
                ).fetchone()
                if row is None:
                    raise KeyError(thread_id)

                # Lấy lịch sử tin nhắn
                msg_rows = conn.execute(
                    "SELECT id, role, content, tool_calls, created_at FROM messages"
                    " WHERE thread_id = ? ORDER BY created_at ASC",
                    (thread_id,),
                ).fetchall()

                messages = []
                for m in msg_rows:
                    t_calls = json.loads(m["tool_calls"]) if m["tool_calls"] else []
                    messages.append({
                        "id": m["id"],
                        "role": m["role"],
                        "content": m["content"],
                        "tool_calls": t_calls,
                        "created_at": m["created_at"],
                    })

                # Lấy các action pending còn hiệu lực
                now = dt.datetime.now().isoformat()
                act_rows = conn.execute(
                    "SELECT action_id, kind, params, expires_at FROM pending_actions"
                    " WHERE thread_id = ? AND status = 'pending' AND expires_at > ?",
                    (thread_id, now),
                ).fetchall()

                pending = []
                for a in act_rows:
                    pending.append({
                        "action_id": a["action_id"],
                        "kind": a["kind"],
                        "params": json.loads(a["params"]) if a["params"] else {},
                        "expires_at": a["expires_at"],
                    })

                return {
                    "messages": messages,
                    "pending": pending,
                    "inflight": [],
                }

    def _record_messages(
        self,
        thread_id: str,
        user_message: str,
        assistant_message: str,
        tool_calls: list[dict],
        message_id: str,
    ) -> None:
        now = dt.datetime.now().isoformat()
        u_id = uuid.uuid4().hex[:16]
        tc_json = json.dumps(tool_calls, ensure_ascii=False) if tool_calls else None
        with self._index_lock:
            with sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=30) as conn:
                conn.execute(
                    "INSERT INTO messages (id, thread_id, role, content, tool_calls, created_at)"
                    " VALUES (?, ?, 'user', ?, NULL, ?)",
                    (u_id, thread_id, user_message, now),
                )
                conn.execute(
                    "INSERT INTO messages (id, thread_id, role, content, tool_calls, created_at)"
                    " VALUES (?, ?, 'assistant', ?, ?, ?)",
                    (message_id, thread_id, assistant_message, tc_json, now),
                )
                conn.commit()

    def _thread_updated_at(self, thread_id: str) -> str | None:
        with self._index_lock:
            with sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=30) as conn:
                row = conn.execute(
                    "SELECT updated_at FROM threads_index WHERE thread_id = ?",
                    (thread_id,),
                ).fetchone()
                return row[0] if row is not None else None

    def _reset_locked(self, thread_id: str) -> None:
        with self._index_lock:
            with sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=30) as conn:
                conn.execute(
                    "UPDATE pending_actions SET status = 'cancelled'"
                    " WHERE thread_id = ? AND status = 'pending'",
                    (thread_id,),
                )
                conn.commit()

    def reset(self, thread_id: str) -> None:
        with self._guard(thread_id):
            self._reset_locked(thread_id)

    def _legacy_messages(self, thread_id: str) -> list[dict[str, str]]:
        """Lịch sử cũ từ bảng `messages` (dùng khi thread chưa có dòng transcript nào)."""
        with self._index_lock:
            with sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=30) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    "SELECT role, content FROM messages WHERE thread_id = ? ORDER BY created_at ASC",
                    (thread_id,),
                ).fetchall()
        return [
            {"role": r["role"], "content": r["content"]}
            for r in rows
            if r["role"] in ("user", "assistant")
        ]

    def _load_history(self, thread_id: str) -> list[dict[str, Any]]:
        """Lịch sử đa lượt cho LLM: transcript mới nhất, lùi về bảng messages cũ, trong ngân sách token."""
        rows = self._transcript.messages_tail(thread_id, after_id=0, limit=400)
        if not rows:
            rows = self._legacy_messages(thread_id)
        kept, _ = select_context(
            [{"role": r["role"], "content": r["content"]} for r in rows],
            config.HISTORY_BUDGET_TOKENS,
        )
        return kept

    def _record_transcript(
        self, thread_id: str, message: str, answer: str, message_id: str, steps: list[str]
    ) -> None:
        """Ghi lượt hỏi-đáp vào TranscriptStore; lỗi ghi không được làm hỏng lượt chat."""
        try:
            self._transcript.append_turn(
                thread_id,
                user_text=message,
                answer=answer,
                message_id=message_id,
                steps=steps,
            )
        except Exception as exc:  # noqa: BLE001
            log("abnormal.transcript.append_failed", thread_id=thread_id, error=str(exc)[:200])

    def _ask_unlocked(
        self,
        client: AbnormalClient,
        thread_id: str,
        message: str,
        form_id: Optional[str] = None,
        category: Optional[str] = "Q0202-06",
        page: Optional[str] = None,
        machine_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Thực hiện một lượt hỏi-đáp trực tiếp không qua khoá guard."""
        if is_session_stale(self._thread_updated_at(thread_id)):
            self._reset_locked(thread_id)
        graph = self.get_graph_for_client(client)
        cfg = {"configurable": {"thread_id": thread_id}}
        msg_id = uuid.uuid4().hex[:16]
        ctx = Ctx(
            history=self._load_history(thread_id),
            message_id=msg_id,
            form_id=form_id,
            category=category,
            page=page,
            machine_id=machine_id,
        )

        res = graph.invoke(
            {"messages": [{"role": "user", "content": message}]},
            config=cfg,
            context=ctx,
            durability="exit",
        )

        answer = res.get("answer") or ""
        tool_calls = res.get("tool_calls") or []
        direct_url = None
        if form_id:
            direct_url = make_direct_url(form_id)
        elif res.get("nav") and res["nav"].get("url"):
            direct_url = res["nav"]["url"]

        self._upsert_thread(thread_id, message)
        self._record_messages(thread_id, message, answer, tool_calls, msg_id)
        self._record_transcript(thread_id, message, answer, msg_id, res.get("steps") or [])

        return {
            "answer": answer,
            "tool_calls": tool_calls,
            "direct_url": direct_url,
            "message_id": msg_id,
            "steps": res.get("steps") or [],
            "pills": res.get("pills") or [],
            "nav": res.get("nav"),
            "pending": [],
            "pending_ids": [],
            "clarify": [],
        }

    def ask(
        self,
        client: AbnormalClient,
        thread_id: str,
        message: str,
        form_id: Optional[str] = None,
        category: Optional[str] = "Q0202-06",
        page: Optional[str] = None,
        machine_id: Optional[str] = None,
        *,
        _locked: bool = False,
    ) -> dict[str, Any]:
        """Thực hiện một lượt hỏi-đáp có bảo vệ đa luồng theo thread_id."""
        if _locked:
            return self._ask_unlocked(
                client=client,
                thread_id=thread_id,
                message=message,
                form_id=form_id,
                category=category,
                page=page,
                machine_id=machine_id,
            )
        with self._guard(thread_id):
            return self._ask_unlocked(
                client=client,
                thread_id=thread_id,
                message=message,
                form_id=form_id,
                category=category,
                page=page,
                machine_id=machine_id,
            )

    def ask_stream(
        self,
        client: AbnormalClient,
        thread_id: str,
        message: str,
        form_id: Optional[str] = None,
        category: Optional[str] = "Q0202-06",
        page: Optional[str] = None,
        machine_id: Optional[str] = None,
    ) -> Iterator[dict]:
        """Stream tiến trình real-time từ trong graph (stream_mode="custom") qua Queue theo chuẩn SSE."""
        lock = self._lock(thread_id)
        if not lock.acquire(blocking=False):
            raise ThreadBusy(thread_id)

        events: queue.Queue = queue.Queue()
        cancel = threading.Event()
        with self._cache_lock:
            self._cancels[thread_id] = cancel

        def work():
            set_cancel(cancel)
            try:
                if is_session_stale(self._thread_updated_at(thread_id)):
                    self._reset_locked(thread_id)
                graph = self.get_graph_for_client(client)
                cfg = {"configurable": {"thread_id": thread_id}}
                msg_id = uuid.uuid4().hex[:16]
                ctx = Ctx(
                    history=self._load_history(thread_id),
                    message_id=msg_id,
                    form_id=form_id,
                    category=category,
                    page=page,
                    machine_id=machine_id,
                )
                events.put({
                    "type": "plan",
                    "steps": ["search_reports", "analyze"],
                    "label": _plan_label(message, form_id),
                })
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
                    "direct_url": (
                        make_direct_url(form_id)
                        if form_id
                        else ((st.get("nav") or {}).get("url") if st.get("nav") else None)
                    ),
                    "message_id": msg_id,
                    "steps": st.get("steps") or [],
                    "pills": st.get("pills") or [],
                    "nav": st.get("nav"),
                    "pending": [],
                    "pending_ids": [],
                    "clarify": [],
                }
                self._upsert_thread(thread_id, message)
                self._record_messages(thread_id, message, out["answer"], out["tool_calls"], msg_id)
                self._record_transcript(thread_id, message, out["answer"], msg_id, out["steps"])
                events.put({"type": "done", "result": out})
            except Cancelled:
                events.put({"type": "error", "code": "CANCELLED", "message": "Đã dừng theo yêu cầu"})
            except AbnormalAuthError as exc:
                events.put({"type": "error", "code": "MSM_AUTH", "message": str(exc)})
            except AbnormalApiError as exc:
                events.put({"type": "error", "code": "MSM_API", "message": str(exc)})
            except LLMBusy as exc:
                events.put({"type": "error", "code": "LLM_BUSY", "message": str(exc)})
            except ThreadBusy as exc:
                events.put({"type": "error", "code": "THREAD_BUSY", "message": str(exc)})
            except (requests.ConnectionError, requests.Timeout) as exc:
                events.put({"type": "error", "code": "LLM_DOWN", "message": MSG_LLM_DOWN})
            except Exception as exc:
                events.put({"type": "error", "code": "INTERNAL", "message": f"Lỗi hệ thống: {exc}"})
            finally:
                set_cancel(None)
                with self._cache_lock:
                    if self._cancels.get(thread_id) is cancel:
                        self._cancels.pop(thread_id, None)
                lock.release()
                events.put(_STREAM_END)

        threading.Thread(target=work, name=f"ask-stream-{thread_id}", daemon=True).start()

        def iterator():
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

    def confirm(self, client: AbnormalClient, thread_id: str, action_id: str) -> Optional[dict]:
        with self._index_lock:
            with sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=30) as conn:
                conn.row_factory = sqlite3.Row
                row = conn.execute(
                    "SELECT * FROM pending_actions WHERE action_id = ? AND thread_id = ? AND status = 'pending'",
                    (action_id, thread_id),
                ).fetchone()
                if not row:
                    return None
                now = dt.datetime.now().isoformat()
                if row["expires_at"] < now:
                    return {"answer": "Thao tác đã hết hạn", "result": {"ok": False, "error": "EXPIRED"}}
                conn.execute(
                    "UPDATE pending_actions SET status = 'confirmed' WHERE action_id = ?",
                    (action_id,),
                )
                conn.commit()
                return {
                    "answer": "Thao tác đã được thực hiện thành công",
                    "result": {"ok": True, "verification": {"ok": True}},
                }

    def cancel(self, client: AbnormalClient, thread_id: str, action_id: str) -> bool:
        with self._index_lock:
            with sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=30) as conn:
                row = conn.execute(
                    "SELECT action_id FROM pending_actions WHERE action_id = ? AND thread_id = ?"
                    " AND status = 'pending'",
                    (action_id, thread_id),
                ).fetchone()
                if not row:
                    return False
                conn.execute(
                    "UPDATE pending_actions SET status = 'cancelled' WHERE action_id = ?",
                    (action_id,),
                )
                conn.commit()
                return True

    def add_upload(
        self,
        client: AbnormalClient,
        thread_id: str,
        name: str,
        url: str,
        data: bytes,
        mime: Optional[str] = None,
    ) -> dict:
        up_dir = config.DATA_DIR / "uploads"
        up_dir.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256(data).hexdigest()[:16]
        fpath = up_dir / f"{h}_{name}"
        fpath.write_bytes(data)
        return {"name": name, "url": url, "path": str(fpath)}

    def feedback(
        self,
        username: str,
        thread_id: str,
        message_id: str,
        score: int,
        comment: Optional[str] = None,
    ) -> None:
        now = dt.datetime.now().isoformat()
        fid = uuid.uuid4().hex[:16]
        with self._index_lock:
            with sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=30) as conn:
                conn.execute(
                    "INSERT INTO feedbacks (id, thread_id, message_id, username, score, comment, created_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (fid, thread_id, message_id, username, score, comment, now),
                )
                conn.commit()
