"""State bền + state theo lượt của graph, và cầu nối state ↔ Toolbox."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, TypedDict

from agent_core.planning.spec import PlannerSpec

from .. import actions
from ..llm import LLM
from ..tools import Toolbox


def _reads(old, new):
    """Reducer cho nhánh đọc song song (Send): gom kết quả; None = xoá (đầu lượt / sau gather)."""
    if new is None:
        return []
    return list(old or []) + list(new)


class State(TypedDict, total=False):
    # bền qua các lượt
    history: list[dict]
    entities: list[str]
    entity_age: int
    screen_entity: str | None
    chat_entities: list[str]
    active_set: list[str]               # máy của kết quả list gần nhất (006 Q-C)
    active_age: int
    pending_intent: str
    carried_intent: str
    uploads: list[dict]                 # {name,url,mime,age,path,fields?} — không có bytes
    pending: dict[str, dict]            # action_id → actions.to_dict(PendingAction)
    inflight: dict[str, dict]           # action_id → đã rời pending, đang ghi (không bao giờ quay lại pending)
    answers: dict[str, dict]            # message_id → {question, answer, tool_calls, ts} (50 mục gần nhất)
    todo: list[dict]                    # planner parts: bền qua lượt confirm/cancel, không reset

    # reset ở nút đầu mỗi lượt
    input: dict
    page: str | None                     # màn hình web đang mở (011): ground topic theo trang
    text: str
    linked: list[str]
    raw_linked: list[str]
    allow_context: bool
    targets: list[str]                  # máy đích suy ra từ bộ nhớ (006 Q-F)
    coref_ask: str                      # câu hỏi làm rõ, chặn docs/plan/LLM (006 Q-K)
    used_active: bool
    resolution_ids: list[str]
    msgs: list[dict]
    tools_mode: str                     # "all" | "read_only"
    step: int
    calls: list[dict]
    pending_ids: list[str]
    answer: str
    nudge_text: str
    retried: bool
    result: dict | None
    message_id: str
    reads: Annotated[list, _reads]        # 002 luồng B: kết quả nhánh read_one song song
    workflow: list
    plan_ran: bool
    plan_calls: int
    doc_grounded: bool
    has_docs: bool
    fallback: bool
    selected_tools: list[str] | None
    nav: dict | None                    # 012: điều hướng trang web / chi tiết máy
    ui_action: dict | None              # 017: hành động widget (đổi ngôn ngữ, back/reload)
    pills: list[str]                    # 014: gợi ý hành động 1 chạm tiếp theo
    steps: list[str]                    # 014: các bước tra cứu dữ liệu trung gian


@dataclass
class Ctx:
    tb: Toolbox
    llm: LLM
    ctx: list[dict] | None = None
    ctx_prefix: list[dict] = field(default_factory=list)
    ctx_note: str = ""
    planner: PlannerSpec | None = None


def load_tb(tb: Toolbox, st: dict) -> None:
    """Nạp file tải lên (đọc bytes từ đĩa) và thao tác chờ từ state vào toolbox."""
    tb.pending = {k: actions.from_dict(v) for k, v in (st.get("pending") or {}).items()}
    tb.inflight = {k: actions.from_dict(v) for k, v in (st.get("inflight") or {}).items()}
    uploads = []
    for u in st.get("uploads") or []:
        u = dict(u)
        if u.get("path"):
            p = Path(u["path"])
            if p.exists():
                u["data"] = p.read_bytes()
        uploads.append(u)
    tb.uploads = uploads


def dump_tb(tb: Toolbox) -> dict:
    """Phần state phải ghi lại sau khi nút đổi toolbox (không bao giờ ghi bytes)."""
    return {"uploads": [{k: v for k, v in u.items() if k != "data"} for u in tb.uploads],
            "pending": {k: actions.to_dict(pa) for k, pa in tb.pending.items()},
            "inflight": {k: actions.to_dict(pa) for k, pa in tb.inflight.items()}}
