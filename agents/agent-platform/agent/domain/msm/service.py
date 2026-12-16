"""Lớp duy nhất server/eval gọi để chạy agent — engine graph hoặc legacy."""
from __future__ import annotations

import datetime as dt
import hashlib
import queue
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

from agent_core.context_budget import select_context
from agent_core.context_builder import summarize, summary_prefix
from agent_core.planning.spec import PlannerSpec
from agent_core.safety.gate import expires_at
from agent_core.session import is_session_stale
from agent_core.transcript import TranscriptStore

from . import actions, config, rules, forms, streaming
from .agent import Agent
from .client import MsmApiError, MsmAuthError
from .feedback import FeedbackStore
from .graph.build import build_graph
from .graph.state import Ctx, dump_tb, load_tb
from .guards import sanitize_screen_param
from .llm import LLM, LLMBusy
from .planner import SPEC
from .tools import Toolbox
from .tools.lookup import departments, match_department, match_person
from .trace import log

_SUMMARY_SYSTEM = "Tóm tắt các lượt sau thành ghi chú sự kiện: máy nào, việc gì, kết quả, việc còn treo"

def _pending_cards_note(tb: Toolbox, exclude_action_id: str | None = None) -> str:
    """Format pending cards note at turn start (design 5.9).

    At most 5 valid cards, newest first by created, formatted:
    [Thẻ đang chờ xác nhận]
    - <id[:8]>: <summary> (tạo HH:MM)
    """
    now = rules.now()
    valid_cards = []
    for action_id, pa in (tb.pending or {}).items():
        if exclude_action_id and action_id == exclude_action_id:
            continue
        try:
            exp_str = expires_at(pa.created)
            if dt.datetime.fromisoformat(exp_str) <= now:
                continue
        except (TypeError, ValueError):
            pass
        valid_cards.append(pa)

    if not valid_cards:
        return ""

    valid_cards.sort(key=lambda p: str(p.created or ""), reverse=True)
    valid_cards = valid_cards[:5]

    card_parts = []
    for pa in valid_cards:
        try:
            created_dt = dt.datetime.fromisoformat(str(pa.created))
            time_str = created_dt.strftime("%H:%M")
        except Exception:
            time_str = str(pa.created)[11:16] if len(str(pa.created)) >= 16 else str(pa.created)
        card_parts.append(f"- {pa.id[:8]}: {pa.summary} (tạo {time_str})")
    cards_str = "; ".join(card_parts)
    return (
        f"[Ghi chú hệ thống, không phải yêu cầu của người dùng. Thẻ đang chờ xác nhận: "
        f"{cards_str}. Câu hỏi bên dưới là yêu cầu mới và độc lập; chỉ liên quan đến các thẻ trên nếu người dùng nói rõ.]"
    )


_STREAM_END = object()

_INDEX_SCHEMA = """
CREATE TABLE IF NOT EXISTS threads_index (
    thread_id TEXT PRIMARY KEY,
    username TEXT NOT NULL,
    title TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    ctx_start_id INTEGER DEFAULT 0,
    summary TEXT,
    summary_upto_id INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS threads_index_username ON threads_index (username);
"""


class ThreadBusy(RuntimeError):
    """Hội thoại đang xử lý câu trước (khoá không chờ)."""

    def __init__(self, thread_id: str):
        super().__init__(f"Hội thoại {thread_id} đang xử lý câu trước")
        self.thread_id = thread_id


class AgentService:
    """Giữ state hội thoại bền trong SQLite (graph) hoặc trong bộ nhớ (legacy).

    Cache Toolbox + LLM theo thread_id để giữ cache users()/machine_ids() như phiên cũ.
    Mỗi thread_id có một khoá riêng, KHÔNG chờ: request thứ hai vào cùng hội thoại nhận ThreadBusy;
    khác hội thoại chạy song song.
    """

    def __init__(self, engine: str = config.AGENT_ENGINE, db_path: Path = config.AGENT_DB,
                 kb=None, llm_factory=LLM, planner: PlannerSpec | None = None):
        if engine not in ("graph", "legacy"):
            raise ValueError(f"AGENT_ENGINE không hợp lệ: {engine}")
        self.engine = engine
        self.kb = kb
        self.llm_factory = llm_factory
        self._planner = planner or SPEC
        self._slots: dict[str, tuple[Toolbox, LLM]] = {}
        self._agents: dict[str, Agent] = {}
        self._thread_locks: dict[str, threading.Lock] = {}
        self._cancels: dict[str, threading.Event] = {}
        self._last_active: dict[str, str] = {}
        self._cache_lock = threading.Lock()
        self._index = None
        self._index_lock = threading.Lock()
        self._feedback_store: FeedbackStore | None = None
        self._transcript: TranscriptStore | None = None
        self._graph = None
        self._conn = None
        self._saver: SqliteSaver | None = None
        if engine == "graph":
            db_path = Path(db_path)
            db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(db_path), check_same_thread=False, timeout=30)
            self._saver = SqliteSaver(self._conn)
            self._graph = build_graph(self._saver, planner=self._planner)
            self._index = sqlite3.connect(str(db_path), check_same_thread=False, timeout=30)
            self._index.row_factory = sqlite3.Row
            with self._index_lock:
                self._index.executescript(_INDEX_SCHEMA)
                cols = {row["name"] for row in self._index.execute("PRAGMA table_info(threads_index)").fetchall()}
                if "ctx_start_id" not in cols:
                    self._index.execute("ALTER TABLE threads_index ADD COLUMN ctx_start_id INTEGER DEFAULT 0")
                if "summary" not in cols:
                    self._index.execute("ALTER TABLE threads_index ADD COLUMN summary TEXT")
                if "summary_upto_id" not in cols:
                    self._index.execute("ALTER TABLE threads_index ADD COLUMN summary_upto_id INTEGER DEFAULT 0")
                self._index.commit()
            self._transcript = TranscriptStore(db_path)

    def _append_transcript(
        self,
        thread_id: str,
        *,
        user_text: str,
        answer: str,
        message_id: str = "",
        steps: list[str] | None = None,
        seed: list[dict] | None = None,
    ) -> None:
        if self._transcript is None:
            return
        try:
            self._transcript.append_turn(
                thread_id,
                user_text=user_text,
                answer=answer,
                message_id=message_id,
                steps=steps,
                seed=seed,
            )
        except Exception as exc:  # noqa: BLE001
            log("transcript.append_failed", thread_id=thread_id, error=repr(exc)[:300])

    # ---------------- helpers
    @staticmethod
    def _cfg(thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": 80}

    def _lock(self, thread_id: str) -> threading.Lock:
        with self._cache_lock:
            return self._thread_locks.setdefault(thread_id, threading.Lock())

    @contextmanager
    def _guard(self, thread_id: str):
        """Khoá theo hội thoại, không chờ — câu thứ hai nhận 409/ThreadBusy thay vì xếp hàng."""
        lock = self._lock(thread_id)
        if not lock.acquire(blocking=False):
            raise ThreadBusy(thread_id)
        try:
            yield
        finally:
            lock.release()

    def _slot(self, thread_id: str, client) -> tuple[Toolbox, LLM]:
        with self._cache_lock:
            slot = self._slots.get(thread_id)
            if slot is None:
                tb = Toolbox(client, self.kb)
                llm = self.llm_factory()
                tb.llm = llm
                slot = (tb, llm)
                self._slots[thread_id] = slot
            tb, llm = slot
        tb.c = client
        tb.llm = llm
        return tb, llm

    def _agent(self, thread_id: str, client) -> Agent:
        with self._cache_lock:
            ag = self._agents.get(thread_id)
            if ag is None:
                ag = Agent(Toolbox(client, self.kb), self.llm_factory())
                self._agents[thread_id] = ag
            ag.tb.c = client
        return ag

    def _build_ctx(
        self,
        tb: Toolbox,
        thread_id: str,
        inp: dict,
        allow_summary: bool,
        events: queue.Queue | None = None,
    ) -> Ctx:
        llm = tb.llm or self.llm_factory()
        try:
            ctx_start_id = 0
            summary = None
            summary_upto_id = 0
            if self._index is not None:
                with self._index_lock:
                    row = self._index.execute(
                        "SELECT ctx_start_id, summary, summary_upto_id FROM threads_index WHERE thread_id=?",
                        (thread_id,),
                    ).fetchone()
                    if row is not None:
                        ctx_start_id = row["ctx_start_id"] or 0
                        summary = row["summary"]
                        summary_upto_id = row["summary_upto_id"] or 0

            after_id = max(ctx_start_id, summary_upto_id)
            rows = (
                self._transcript.messages_tail(thread_id, after_id=after_id, limit=400)
                if self._transcript is not None
                else []
            )

            # Transcript gap repair via state["answers"]
            cfg = self._cfg(thread_id)
            st_values = self._graph.get_state(cfg).values if self._graph is not None else {}
            answers = st_values.get("answers") or {}
            if answers:
                last_mid, last_ans = next(reversed(answers.items()))
                asst_rows = [r for r in rows if r.get("role") == "assistant"]
                newest_asst_mid = asst_rows[-1].get("message_id") if asst_rows else None
                if last_mid != newest_asst_mid:
                    already_stored = (
                        self._transcript.has_message(thread_id, last_mid)
                        if self._transcript is not None
                        else False
                    )
                    if not already_stored:
                        rows.append({"role": "user", "content": last_ans.get("question") or ""})
                        rows.append({"role": "assistant", "content": last_ans.get("answer") or "", "message_id": last_mid})
                        log("context.transcript_gap", thread_id=thread_id, message_id=last_mid)

            summary_obj = {"role": "system", "content": summary} if summary else None
            kept, dropped = select_context(rows, config.history_budget(), summary_obj)

            if allow_summary and dropped:
                def _summary_chat(msgs: list[dict]) -> str:
                    if events is not None:
                        events.put({"type": "step", "label": "Đang tóm tắt hội thoại"})
                    if streaming.cancelled():
                        raise streaming.Cancelled()
                    s_msg = llm.chat(
                        msgs,
                        max_tokens=config.AGENT_CONTEXT_SUMMARY_MAX_TOKENS,
                        gate_timeout_s=1.0,
                    )
                    return s_msg.get("content") or ""

                try:
                    result = summarize(
                        dropped,
                        summary,
                        budget_tokens=config.history_budget(),
                        min_drop_tokens=config.AGENT_CONTEXT_SUMMARY_MIN_DROP_TOKENS,
                        system_prompt=_SUMMARY_SYSTEM,
                        chat=_summary_chat,
                    )
                    if result is not None:
                        new_sum_text, new_summary_upto_id = result
                        if self._index is not None:
                            with self._index_lock:
                                self._index.execute(
                                    "UPDATE threads_index SET summary=?, summary_upto_id=? WHERE thread_id=?",
                                    (new_sum_text, new_summary_upto_id, thread_id),
                                )
                                self._index.commit()
                        summary = new_sum_text
                except streaming.Cancelled:
                    raise
                except Exception as exc:
                    log("context.summary_failed", thread_id=thread_id, error=str(exc)[:200])

            prefix = summary_prefix(summary)

            if (self._transcript is None or not self._transcript.has_rows(thread_id)) and ctx_start_id == 0:
                turns = None
            else:
                turns = kept

            exclude_action_id = inp.get("action_id") if inp.get("type") == "confirm" else None
            note = _pending_cards_note(tb, exclude_action_id=exclude_action_id)
            return Ctx(tb, llm, ctx=turns, ctx_prefix=prefix, ctx_note=note, planner=self._planner)

        except streaming.Cancelled:
            raise
        except Exception as e:
            log("context.build_failed", thread_id=thread_id, error=str(e)[:200])
            return Ctx(tb, llm, ctx=None, ctx_prefix=[], ctx_note="", planner=self._planner)

    def _invoke(self, tb: Toolbox, llm: LLM, thread_id: str, inp: dict,
                durability: str = "exit", build_ctx: bool = True) -> dict:
        cfg = self._cfg(thread_id)
        load_tb(tb, self._graph.get_state(cfg).values)   # state là nguồn sự thật, không tin cache
        tb.llm = llm
        if build_ctx:
            allow_summary = (inp.get("type") == "ask")
            ctx_obj = self._build_ctx(tb, thread_id, inp, allow_summary=allow_summary)
        else:
            ctx_obj = Ctx(tb, llm, planner=self._planner)
        return self._graph.invoke({"input": inp}, config=cfg, context=ctx_obj,
                                  durability=durability)

    # ---------------- index hội thoại
    def _upsert_thread(self, thread_id: str, title: str | None = None) -> None:
        if self._index is None:
            return
        username = thread_id.split(":", 1)[0]
        now = rules.now().isoformat(timespec="seconds")
        new_title = (title or "").strip()[:60]
        with self._index_lock:
            row = self._index.execute("SELECT title FROM threads_index WHERE thread_id=?",
                                      (thread_id,)).fetchone()
            if row is None:
                self._index.execute(
                    "INSERT INTO threads_index (thread_id, username, title, created_at, updated_at)"
                    " VALUES (?, ?, ?, ?, ?)", (thread_id, username, new_title, now, now))
            else:
                keep = row["title"] or new_title
                self._index.execute(
                    "UPDATE threads_index SET title=?, updated_at=? WHERE thread_id=?",
                    (keep, now, thread_id))
            self._index.commit()

    def create_thread(self, username: str, title: str | None = None) -> str:
        thread_id = f"{username}:{uuid.uuid4().hex[:12]}"
        self._upsert_thread(thread_id, title)
        return thread_id

    def list_threads(self, username: str) -> list[dict]:
        if self._index is None:                       # legacy: không có index bền, không lỗi
            return []
        with self._index_lock:
            rows = self._index.execute(
                "SELECT thread_id, title, created_at, updated_at FROM threads_index"
                " WHERE username=? ORDER BY updated_at DESC, rowid DESC", (username,)).fetchall()
        return [dict(r) for r in rows]

    def get_thread(self, thread_id: str) -> dict:
        if self._index is None:                       # legacy: đọc từ bộ nhớ
            ag = self._agents.get(thread_id)
            if ag is None:
                raise KeyError(thread_id)
            return {"messages": [dict(m) for m in ag.history],
                    "pending": [pa.preview() for pa in ag.tb.pending.values()],
                    "inflight": [pa.preview() for pa in ag.tb.inflight.values()]}
        with self._index_lock:
            row = self._index.execute("SELECT thread_id FROM threads_index WHERE thread_id=?",
                                      (thread_id,)).fetchone()
        if row is None:
            raise KeyError(thread_id)
        st = self._graph.get_state(self._cfg(thread_id)).values
        messages = None
        if self._transcript is not None:
            rows = self._transcript.messages(thread_id)
            if rows:
                messages = rows
        if messages is None:
            messages = [dict(m) for m in st.get("history") or []]
        return {"messages": messages,
                "pending": [d["preview"] for d in (st.get("pending") or {}).values()],
                "inflight": [d["preview"] for d in (st.get("inflight") or {}).values()]}

    def rename_thread(self, thread_id: str, title: str) -> None:
        title_clean = (title or "").strip()
        if not title_clean or len(title_clean) > 60:
            raise ValueError("Tiêu đề không được rỗng và không quá 60 ký tự")
        if self._index is None:
            with self._cache_lock:
                if thread_id not in self._agents:
                    raise KeyError(thread_id)
            return
        now = rules.now().isoformat(timespec="seconds")
        with self._index_lock:
            cur = self._index.execute(
                "UPDATE threads_index SET title=?, updated_at=? WHERE thread_id=?",
                (title_clean, now, thread_id),
            )
            if cur.rowcount == 0:
                raise KeyError(thread_id)
            self._index.commit()

    def delete_thread(self, thread_id: str) -> None:
        with self._guard(thread_id):
            if self._index is not None:
                with self._index_lock:
                    cur = self._index.execute(
                        "DELETE FROM threads_index WHERE thread_id=?", (thread_id,)
                    )
                    if cur.rowcount == 0:
                        raise KeyError(thread_id)
                    self._index.commit()
            else:
                with self._cache_lock:
                    if thread_id not in self._agents:
                        raise KeyError(thread_id)

            if self._saver is not None:
                self._saver.delete_thread(thread_id)

            if self._transcript is not None:
                self._transcript.delete_thread(thread_id)

            with self._cache_lock:
                self._agents.pop(thread_id, None)
                self._slots.pop(thread_id, None)
                self._cancels.pop(thread_id, None)
                self._last_active.pop(thread_id, None)

            if self._feedback_store is None:
                self._feedback_store = FeedbackStore()
            self._feedback_store.delete_for_thread(thread_id)


    @staticmethod
    def _payload(st: dict) -> dict:
        """Kết quả một lượt hỏi (dùng chung cho ask và ask_stream). 002: thêm views/forms từ calls."""
        pending = st.get("pending") or {}
        ids = st.get("pending_ids") or []
        calls = st.get("calls") or []
        ui_action = next((c.get("ui_action") for c in calls if c.get("ui_action")), None) or st.get("ui_action")
        nav = None if ui_action else (st.get("nav") or next((c.get("nav") for c in calls if c.get("nav")), None))
        return {"answer": st.get("answer") or "", "tool_calls": calls,
                "pending_ids": ids,
                "pending": [pending[i]["preview"] for i in ids if i in pending],
                "message_id": st.get("message_id") or "",
                "views": [c["view"] for c in calls if c.get("view")],
                "forms": [c["form"] for c in calls if c.get("form")],
                "clarify": [c["clarify"] for c in calls if c.get("clarify")],
                "nav": nav,
                "ui_action": ui_action,
                "artifact": next((c.get("artifact") for c in calls if c.get("artifact")), None),
                "pills": st.get("pills") or [],
                "steps": st.get("steps") or []}

    # ---------------- 002 (khung; luồng C điền ask_stream, luồng D điền propose/revise)
    def ask_stream(self, client, thread_id: str, text: str, page: str | None = None,
                   machine_id: str | None = None):
        """Sinh sự kiện tiến trình rồi `{"type": "done", "result": <như ask>}`.

        Khoá thread lấy NGAY trong lời gọi (ThreadBusy/409 trước khi bắt đầu stream). Graph chạy
        trong luồng nền giữ khoá; iterator chỉ đọc queue — người đọc bỏ dở không làm kẹt khoá,
        graph vẫn chạy xong để checkpoint nhất quán.
        """
        if self.engine != "graph":
            # Legacy: không có custom stream, chạy trọn một lượt rồi trả đúng một sự kiện.
            return iter([{"type": "done",
                          "result": self.ask(client, thread_id, text, page, machine_id)}])

        lock = self._lock(thread_id)
        if not lock.acquire(blocking=False):
            raise ThreadBusy(thread_id)
        cancel = threading.Event()
        with self._cache_lock:
            self._cancels[thread_id] = cancel
        events: queue.Queue = queue.Queue()
        inp = {"type": "ask", "text": text, "page": page, "machine_id": machine_id}

        def work() -> None:
            try:
                streaming.set_cancel(cancel)
                seed = None
                if self._transcript is not None and not self._transcript.has_rows(thread_id):
                    seed = list(self._graph.get_state(self._cfg(thread_id)).values.get("history") or [])
                self._expire_if_stale(thread_id)
                tb, llm = self._slot(thread_id, client)
                cfg = self._cfg(thread_id)
                load_tb(tb, self._graph.get_state(cfg).values)   # state là nguồn sự thật
                tb.llm = llm
                ctx_obj = self._build_ctx(tb, thread_id, inp, allow_summary=True, events=events)
                for event in self._graph.stream({"input": inp}, config=cfg, context=ctx_obj,
                                                stream_mode="custom", durability="exit"):
                    events.put(event)
                st = self._graph.get_state(cfg).values
                self._upsert_thread(thread_id, text)
                self._append_transcript(
                    thread_id,
                    user_text=text,
                    answer=st.get("answer") or "",
                    message_id=st.get("message_id") or "",
                    steps=st.get("steps"),
                    seed=seed,
                )
                events.put({"type": "done", "result": self._payload(st)})
            except (streaming.Cancelled, LLMBusy, MsmAuthError, MsmApiError) as exc:
                events.put(self._error_event(exc))
            except Exception as exc:  # noqa: BLE001 — không ném lại sau khi đã bắt đầu stream
                log("stream.error", error=repr(exc)[:300])
                events.put({"type": "error", "code": "INTERNAL", "message": "Lỗi hệ thống"})
            finally:
                streaming.set_cancel(None)
                with self._cache_lock:
                    if self._cancels.get(thread_id) is cancel:
                        self._cancels.pop(thread_id, None)
                lock.release()
                events.put(_STREAM_END)

        threading.Thread(target=work, name=f"ask-stream-{thread_id}", daemon=True).start()

        def iterator():
            while True:
                event = events.get()
                if event is _STREAM_END:
                    return
                yield event

        return iterator()

    @staticmethod
    def _error_event(exc: Exception) -> dict:
        if isinstance(exc, streaming.Cancelled):
            code, message = "CANCELLED", "Đã dừng theo yêu cầu"
        elif isinstance(exc, LLMBusy):
            code, message = "LLM_BUSY", str(exc)
        elif isinstance(exc, MsmAuthError):       # trước MsmApiError (lớp con)
            code, message = "MSM_AUTH", str(exc)
        elif isinstance(exc, MsmApiError):
            code, message = "MSM_API", str(exc)
        else:                                     # phòng khi caller truyền lỗi khác
            code, message = "INTERNAL", "Lỗi hệ thống"
        return {"type": "error", "code": code, "message": message}

    def stop(self, thread_id: str) -> None:
        """Nút Dừng: bật cờ huỷ của lượt đang chạy (KHÔNG huỷ thao tác ghi đã xác nhận)."""
        with self._cache_lock:
            cancel = self._cancels.get(thread_id)
        if cancel is not None:
            cancel.set()
            log("stream.stop", thread_id=thread_id)

    def propose(self, client, thread_id: str, kind: str, values: dict) -> dict:
        """Form → thẻ chờ qua đúng propose_* (luồng D). Trả {"pending": preview} | {"errors": {...}}."""
        user = (client.username or "").strip().lower()
        if not user or not thread_id.lower().startswith(user + ":"):
            raise KeyError(thread_id)
        if self.engine != "graph":
            return {"error": "UNSUPPORTED", "message": "Form cần engine graph"}
        with self._guard(thread_id):
            self._expire_if_stale(thread_id)
            res = self._propose_locked(client, thread_id, kind, values)
            if "pending" in res:
                self._upsert_thread(thread_id)
            return res

    def revise(self, client, thread_id: str, action_id: str, values: dict) -> dict:
        """Sửa thẻ: soạn thẻ mới rồi mới huỷ thẻ cũ (luồng D)."""
        user = (client.username or "").strip().lower()
        if not user or not thread_id.lower().startswith(user + ":"):
            raise KeyError(thread_id)
        if self.engine != "graph":
            return {"error": "UNSUPPORTED", "message": "Form cần engine graph"}
        with self._guard(thread_id):
            self._expire_if_stale(thread_id)
            tb, _ = self._slot(thread_id, client)
            cfg = self._cfg(thread_id)
            st = self._graph.get_state(cfg).values
            load_tb(tb, st)
            old = tb.pending.get(action_id)
            if old is None:
                raise KeyError(action_id)
            init = forms.initial_from_card(old.preview())
            if init is None:
                return {"error": "NOT_EDITABLE", "message": "Thao tác này không sửa bằng form"}
            kind = init[0]
            mid = old.machine_id
            if kind == "create_machine" and str(values.get("machine_id") or "").strip():
                mid = str(values["machine_id"]).strip()
            res = self._propose_locked(client, thread_id, kind, {**values, "machine_id": mid}, old=old)
            if "pending" in res:
                tb.pending.pop(action_id, None)
                self._graph.update_state(cfg, dump_tb(tb), as_node="answer")
                log("action.revised", old=action_id, new=res["pending"]["action_id"])
                self._upsert_thread(thread_id)
            return res

    def _propose_locked(self, client, thread_id: str, kind: str, values: dict, old=None) -> dict:
        tb, _ = self._slot(thread_id, client)
        cfg = self._cfg(thread_id)
        st = self._graph.get_state(cfg).values
        load_tb(tb, st)
        if not old and values.get("machine_id") in (None, ""):
            return {"errors": forms.field_errors(kind, {"field": "machine_id", "message": "Mã máy là bắt buộc"})}
        try:
            tool, args = forms.to_tool_args(kind, values)
        except actions.ValidationError as e:
            return {"errors": forms.field_errors(kind, {"field": e.field, "message": str(e)})}
        tb.turn_loose_ids = set()
        tb.turn_clarify_options = set()
        out = tb.call(tool, args)
        if out.get("action_id"):
            attachment_keys = ("calib_attachment", "record_sheet", "judge_attachment")
            if (old is not None and any(old.params.get(k) for k in attachment_keys)
                    and args.get("attach_uploaded_as", "none") == "none" and not args.get("attach_uploaded")):
                for key in attachment_keys:
                    if old.params.get(key) and key in tb.pending[out["action_id"]].params:
                        tb.pending[out["action_id"]].params[key] = old.params[key]
                pa = tb.pending[out["action_id"]]
                pa.note_suffix = old.note_suffix
                try:
                    pa = actions.replan(tb.c, pa)
                except (actions.ValidationError, ValueError, MsmApiError) as e:
                    tb.pending.pop(out["action_id"], None)
                    if isinstance(e, MsmApiError):
                        return {"error": "API", "message": str(e)}
                    return {"errors": forms.field_errors(kind, {"field": getattr(e, "field", None), "message": str(e)})}
                tb.pending[pa.id] = pa
                out = pa.preview()
            machine_id = out.get("machineId")
            status_group = {"change_status", "activate"}
            for aid, other in list(tb.pending.items()):
                same_kind = other.kind == out["kind"] or (other.kind in status_group and out["kind"] in status_group)
                if aid != out["action_id"] and same_kind and other.machine_id == machine_id:
                    tb.pending.pop(aid)
                    log("action.superseded", old=aid, new=out["action_id"])
            history = list(st.get("history") or []) + [
                {"role": "user", "content": f"[form] {kind} {machine_id}"},
                {"role": "assistant", "content": f"[Form: thẻ {out['action_id']} chờ xác nhận]"}]
            self._graph.update_state(cfg, {**dump_tb(tb), "history": history}, as_node="answer")
            log("form.proposed", kind=kind, machine=machine_id, action_id=out["action_id"])
            return {"pending": out}
        if out.get("error") == "VALIDATION":
            return {"errors": forms.field_errors(kind, out)}
        if out.get("clarify") or out.get("error") == "NOT_FOUND":
            opts = (out.get("clarify") or {}).get("options") or []
            msg = str(out.get("message") or "Không tìm thấy thiết bị")
            if opts:
                msg = msg + " — " + ", ".join(opts)
            return {"errors": forms.field_errors(kind, {"field": "machine_id", "message": msg})}
        if out.get("error"):
            return {"error": out["error"], "message": out.get("message", "")}
        return {"error": "INTERNAL", "message": "Lỗi hệ thống"}

    def lookup(self, client, thread_id: str, kind: str, q: str) -> list[dict]:
        user = (client.username or "").strip().lower()
        if not user or not thread_id.lower().startswith(user + ":"):
            raise KeyError(thread_id)
        if self.engine != "graph":
            return []
        tb, _ = self._slot(thread_id, client)
        if kind == "departments":
            values = match_department(q, departments(tb)) if q else departments(tb)
            return [{"value": n, "label": n} for n in (values or departments(tb))][:20]
        if kind == "users":
            users = match_person(q, tb.users()) if q else tb.users()
            return [{"value": u["userName"], "label": f"{u['userName']} ({u.get('fullName') or ''})"}
                    for u in users][:20]
        raise ValueError(kind)

    # ---------------- API
    def ask(self, client, thread_id: str, text: str, page: str | None = None,
            machine_id: str | None = None) -> dict:
        with self._guard(thread_id):
            seed = None
            if self._transcript is not None and not self._transcript.has_rows(thread_id):
                seed = list(self._graph.get_state(self._cfg(thread_id)).values.get("history") or [])
            self._expire_if_stale(thread_id)
            if self.engine == "graph":
                tb, llm = self._slot(thread_id, client)
                st = self._invoke(tb, llm, thread_id,
                                  {"type": "ask", "text": text, "page": page, "machine_id": machine_id})
                self._upsert_thread(thread_id, text)
                self._append_transcript(
                    thread_id,
                    user_text=text,
                    answer=st.get("answer") or "",
                    message_id=st.get("message_id") or "",
                    steps=st.get("steps"),
                    seed=seed,
                )
                return self._payload(st)
            ag = self._agent(thread_id, client)
            msg = text
            safe_page = sanitize_screen_param(page)
            safe_mid = sanitize_screen_param(machine_id)
            if safe_mid:
                msg = f"[Màn hình hiện tại: {safe_page or '?'} — máy đang mở: {safe_mid}]\n{msg}"
            out = ag.ask(msg, screen_id=safe_mid)
            self._last_active[thread_id] = rules.now().isoformat(timespec="seconds")
            pending = [ag.tb.pending[i].preview() for i in out["pending_ids"] if i in ag.tb.pending]
            return {"answer": out["answer"], "tool_calls": out["tool_calls"],
                    "pending_ids": out["pending_ids"], "pending": pending,
                    "message_id": uuid.uuid4().hex,
                    "clarify": [c["clarify"] for c in out.get("tool_calls", []) if c.get("clarify")]}

    def add_upload(self, client, thread_id: str, name: str, url: str, data: bytes, mime: str) -> dict:
        if self.engine == "graph":
            path = Path(config.DATA_DIR) / "uploads" / f"{hashlib.sha256(data).hexdigest()}.bin"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            with self._guard(thread_id):
                self._expire_if_stale(thread_id)
                self._slot(thread_id, client)
                cfg = self._cfg(thread_id)
                uploads = list(self._graph.get_state(cfg).values.get("uploads") or [])
                uploads.append({"name": name, "url": url, "mime": mime or "", "age": 0, "path": str(path)})
                self._graph.update_state(cfg, {"uploads": uploads}, as_node="answer")
                self._upsert_thread(thread_id)
            log("upload.registered", name=name, url=url)
            return {"name": name, "url": url, "pending_uploads": len(uploads)}
        with self._guard(thread_id):
            self._expire_if_stale(thread_id)
            ag = self._agent(thread_id, client)
            out = ag.tb.add_upload(name, url, data, mime)
            self._last_active[thread_id] = rules.now().isoformat(timespec="seconds")
            return out

    def confirm(self, client, thread_id: str, action_id: str) -> dict | None:
        with self._guard(thread_id):
            seed = None
            if self._transcript is not None and not self._transcript.has_rows(thread_id):
                seed = list(self._graph.get_state(self._cfg(thread_id)).values.get("history") or [])
            self._expire_if_stale(thread_id)
            if self.engine == "graph":
                tb, llm = self._slot(thread_id, client)
                # durability="sync": checkpoint sau nút decision (thẻ đã sang inflight) TRƯỚC execute.
                st = self._invoke(tb, llm, thread_id, {"type": "confirm", "action_id": action_id},
                                  durability="sync")
                if st.get("result") is None:
                    return None
                self._upsert_thread(thread_id)
                self._append_transcript(
                    thread_id,
                    user_text="Xác nhận thao tác",
                    answer=st.get("answer") or "",
                    message_id=uuid.uuid4().hex,
                    steps=None,
                    seed=seed,
                )
                return {"answer": st.get("answer") or "", "result": st["result"],
                        "pending_ids": st.get("pending_ids") or []}
            ag = self._agent(thread_id, client)
            if action_id not in ag.tb.pending:
                return None
            out = ag.confirm(action_id)
            self._last_active[thread_id] = rules.now().isoformat(timespec="seconds")
            return {"answer": out["answer"], "result": out["result"], "pending_ids": out["pending_ids"]}

    def cancel(self, client, thread_id: str, action_id: str) -> bool:
        with self._guard(thread_id):
            self._expire_if_stale(thread_id)
            if self.engine == "graph":
                tb, llm = self._slot(thread_id, client)
                st = self._invoke(tb, llm, thread_id, {"type": "cancel", "action_id": action_id}, build_ctx=False)
                ok = st.get("result") is not None
                if ok:
                    self._upsert_thread(thread_id)
                return ok
            ag = self._agent(thread_id, client)
            if ag.tb.pending.pop(action_id, None) is None:
                return False
            log("action.cancelled", id=action_id, by=ag.tb.c.username)
            self._last_active[thread_id] = rules.now().isoformat(timespec="seconds")
            return True

    def pending(self, thread_id: str) -> list[dict]:
        if self.engine == "graph":
            st = self._graph.get_state(self._cfg(thread_id)).values
            return [d["preview"] for d in (st.get("pending") or {}).values()]
        ag = self._agents.get(thread_id)
        return [pa.preview() for pa in ag.tb.pending.values()] if ag else []

    def feedback(self, username: str, thread_id: str, message_id: str, score: int,
                 comment: str | None = None) -> int:
        username = (username or "").lower()
        if not thread_id.lower().startswith(f"{username}:"):
            raise KeyError(thread_id)
        rec = None
        if self.engine == "graph":
            st = self._graph.get_state(self._cfg(thread_id)).values
            rec = (st.get("answers") or {}).get(message_id)
        if rec is None:
            raise KeyError(message_id)
        if self._feedback_store is None:
            self._feedback_store = FeedbackStore()
        return self._feedback_store.add(username=username, thread_id=thread_id, message_id=message_id,
                                        score=score, comment=comment,
                                        question=rec.get("question", ""), answer=rec.get("answer", ""),
                                        tool_calls=rec.get("tool_calls") or [])

    def _thread_updated_at(self, thread_id: str) -> str | None:
        if self._index is not None:
            with self._index_lock:
                row = self._index.execute(
                    "SELECT updated_at FROM threads_index WHERE thread_id=?",
                    (thread_id,),
                ).fetchone()
            return row["updated_at"] if row is not None else None
        return self._last_active.get(thread_id)

    def _reset_locked(self, thread_id: str, cut_context: bool = False) -> None:
        if self.engine == "graph":
            self._graph.update_state(
                self._cfg(thread_id),
                {
                    "history": [],
                    "entities": [],
                    "uploads": [],
                    "active_set": [],
                    "active_age": 0,
                    "entity_age": 0,
                    "screen_entity": None,
                    "chat_entities": [],
                    "pending_intent": "",
                    "carried_intent": "",
                    "todo": [],
                },
                as_node="answer",
            )
            if cut_context:
                newest_id = 0
                if self._transcript is not None:
                    tail = self._transcript.messages_tail(thread_id, limit=1)
                    if tail:
                        newest_id = tail[-1].get("id") or 0
                if self._index is not None:
                    with self._index_lock:
                        self._index.execute(
                            "UPDATE threads_index SET ctx_start_id=?, summary=NULL, summary_upto_id=0 WHERE thread_id=?",
                            (newest_id, thread_id),
                        )
                        self._index.commit()
            return
        ag = self._agents.get(thread_id)
        if ag:
            ag.history = []
            ag.entities = []
            ag.tb.uploads = []
            ag.active_set = []
            ag.active_age = 0
            ag.entity_age = 0
            ag.screen_entity = None
            ag.chat_entities = []
            ag.pending_intent = ""
            ag.carried_intent = ""
            ag.last_targets = []
        self._last_active.pop(thread_id, None)

    def _expire_if_stale(self, thread_id: str) -> None:
        if is_session_stale(self._thread_updated_at(thread_id)):
            self._reset_locked(thread_id, cut_context=False)

    def reset(self, thread_id: str) -> None:
        with self._guard(thread_id):
            self._reset_locked(thread_id, cut_context=True)

