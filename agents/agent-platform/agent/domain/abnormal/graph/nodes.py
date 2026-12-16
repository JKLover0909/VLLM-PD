"""Node và Guard logic cho LangGraph StateGraph của Abnormal Agent."""
from __future__ import annotations

import inspect
import json
import re
from typing import Any, Optional

from langgraph.runtime import Runtime

from agent_core.routing import CallSpec, cap_round, exchange

from ..client import AbnormalClient
from ..context import form_ids_from_output, resolve_turn
from ..guards import (
    ACTION_WORDS,
    NUDGE,
    NUDGE_ARBITRARY,
    has_doc_question,
    is_arbitrary_request,
)
from ..intents import plan_route
from ..kb import KB
from ..llm import LLMClient
from ..prompts import SYSTEM_PROMPT
from ..rules import _fold
from ..streaming import Cancelled, cancelled, emit, step_label
from ..tools.registry import TOOLS, get_llm_tools_schema
from ..tools.selection import select_tools
from .state import AgentState, Ctx

MAX_ITERATIONS = 6
MAX_CALLS_PER_ROUND = 6
FORM_ID_RE = re.compile(r"Q0202-(?:06|07)-\d{8}-\d{4}")
_NUDGES = (NUDGE, NUDGE_ARBITRARY)

TOO_MANY_CALLS = {
    "error": "TOO_MANY_CALLS",
    "message": "Mỗi lượt tối đa 6 lệnh gọi tool và không gọi lại cùng tham số.",
}
_STATS_WINDOWS = {"all": "tất cả", "1y": "1 năm", "1m": "1 tháng", "1w": "1 tuần"}


def _format_step(c: dict) -> str:
    tool = c.get("tool") or ""
    args = c.get("args") or {}
    if tool == "get_statistics":
        scope = "thiết bị" if args.get("scope") == "machine" else "sản phẩm"
        window = _STATS_WINDOWS.get(args.get("window"), "")
        return f"Thống kê báo cáo theo {scope}" + (f" ({window})" if window else "")
    if tool == "search_reports":
        fid = args.get("form_id")
        lid = args.get("lot_id")
        pid = args.get("product_id")
        if fid:
            return f"Tra cứu báo cáo {fid}"
        if lid:
            return f"Tra cứu báo cáo theo mã lot {lid}"
        if pid:
            return f"Tra cứu báo cáo mã hàng {pid}"
        return "Tìm kiếm danh sách báo cáo bất thường"
    if tool == "get_report_detail":
        fid = args.get("form_id", "")
        return f"Xem chi tiết phiếu {fid}".strip() if fid else "Xem chi tiết phiếu bất thường"
    if tool == "lookup_process":
        kw = args.get("keyword", "")
        return f"Tra cứu công đoạn {kw}".strip() if kw else "Tra cứu danh mục 64 công đoạn"
    if tool == "search_knowledge":
        q = args.get("query", "")
        return f"Tra cứu quy trình: {q}" if q else "Tra cứu tài liệu quy trình"
    if tool == "find_similar_cases":
        return "Tìm kiếm các case bất thường tương tự"
    if tool == "suggest_5whys_and_countermeasures":
        return "Gợi ý khung phân tích 5 Whys và đối sách"
    if tool == "navigate_page":
        p = args.get("target") or ""
        return f"Chuyển hướng màn hình {p}".strip()
    if tool == "get_daily_digest":
        return "Tổng hợp bản tin sự cố hôm nay"
    if tool == "get_stuck_reports":
        return "Rà soát các báo cáo tồn đọng bị kẹt"
    return f"Đang thực hiện {tool}"


def _build_pills(calls: list[dict], detected_form_id: Optional[str] = None) -> list[str]:
    tools_called = {c.get("tool") for c in calls}
    fid = detected_form_id
    if not fid:
        for c in calls:
            args = c.get("args") or {}
            if args.get("form_id"):
                fid = args["form_id"]
                break

    if fid:
        return [
            f"Tiến độ form {fid}",
            f"Thẩm quyền duyệt form {fid}",
            f"Hướng dẫn điền bước tiếp {fid}",
        ]

    if "search_knowledge" in tools_called:
        return [
            "Cách tạo mới báo cáo",
            "Phân quyền theo cấp bậc",
            "Danh mục 64 công đoạn",
        ]

    if "search_reports" in tools_called:
        return [
            "Báo cáo tồn đọng chưa hoàn thành",
            "Phân bố cấp độ bất thường S và A",
            "Quy trình 7 bước xử lý",
        ]

    return [
        "Bản tin sự cố hôm nay",
        "Báo cáo tồn đọng",
        "Quy trình 7 bước",
    ]


def _is_action_request(text: str) -> bool:
    t = _fold(text)
    return any(_fold(w) in t for w in ACTION_WORDS)


def _turn_user(msgs: list[dict[str, Any]]) -> str:
    """Câu hỏi hiện tại của lượt; bỏ qua các tin nhắn nudge của guard."""
    return next(
        (
            m.get("content") or ""
            for m in reversed(msgs)
            if m.get("role") == "user"
            and m.get("content") not in _NUDGES
            and not str(m.get("content") or "").startswith("[Hệ thống:")
        ),
        "",
    )


def _user_context_prefix(ctx: Ctx) -> str:
    """Tiền tố ngữ cảnh màn hình/form (trước đây ghép ở service, giờ dựa trên Ctx)."""
    if ctx.form_id:
        return f"[Context: Đang mở Form_Id {ctx.form_id}] "
    if ctx.page or ctx.machine_id:
        parts = []
        if ctx.page:
            parts.append(f"Màn hình: {ctx.page}")
        if ctx.machine_id:
            parts.append(f"Thiết bị: {ctx.machine_id}")
        return f"[{' — '.join(parts)}] "
    return ""


def _merge_entities(entities: list[str], executed: list[dict[str, Any]]) -> list[str]:
    """Bổ sung form_id trích từ kết quả tool vào danh sách thực thể (giữ thứ tự, không trùng)."""
    out = list(entities)
    known = set(out)
    for call in executed:
        for fid in form_ids_from_output(call.get("result")):
            if fid not in known:
                known.add(fid)
                out.append(fid)
    return out


def make_nodes(client: AbnormalClient, kb: KB, llm: LLMClient):
    all_tools_schema = get_llm_tools_schema()
    schema_map = {s["function"]["name"]: s for s in all_tools_schema}

    def _run_tool(name: Optional[str], args: dict[str, Any]) -> Any:
        tool_def = TOOLS.get(name or "")
        if not tool_def:
            return {"error": f"Tool '{name}' không tồn tại"}
        fn = tool_def["fn"]
        kwargs = dict(args)
        sig = inspect.signature(fn)
        if "client" in sig.parameters:
            kwargs["client"] = client
        if "kb" in sig.parameters:
            kwargs["kb"] = kb
        try:
            return fn(**kwargs)
        except Exception as e:
            return {"error": f"Lỗi khi thực thi tool '{name}': {str(e)}"}

    def _execute(calls: list[dict[str, Any]], msgs: list[dict[str, Any]], executed: list[dict[str, Any]]) -> Optional[dict]:
        """Chạy các tool call (phát tool_start/tool_end, bắt hủy), gắn tool message; trả nav bắt được."""
        captured_nav = None
        for tc in calls:
            fn_info = tc.get("function") or {}
            name = fn_info.get("name")
            call_id = tc.get("id") or f"call_{name}"
            raw_args = fn_info.get("arguments") or "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except Exception:
                args = {}

            label = step_label(name or "tool", args)
            emit({"type": "tool_start", "tool": name or "tool", "args": args, "label": label})
            tool_result = _run_tool(name, args)
            if isinstance(tool_result, dict) and "nav" in tool_result:
                captured_nav = tool_result["nav"]
            executed.append({"tool": name, "args": args, "result": tool_result})
            emit({"type": "tool_end", "tool": name or "tool", "output": tool_result, "label": label})

            msgs.append({
                "role": "tool",
                "tool_call_id": call_id,
                "name": name,
                "content": json.dumps(tool_result, ensure_ascii=False),
            })
        return captured_nav

    def context_node(state: AgentState, runtime: Runtime[Ctx]) -> dict[str, Any]:
        """Dựng context một lượt: system (+ KB), lịch sử trong ngân sách, câu hỏi hiện tại (+ hints),
        chạy trước các tool được định tuyến tất định và gắn kết quả qua exchange."""
        ctx = runtime.context or Ctx()
        incoming = list(state.get("messages") or [])
        raw_user = next((m.get("content") or "" for m in reversed(incoming) if m.get("role") == "user"), "")
        entities = list(state.get("entities") or [])

        resolved_ids, hints = resolve_turn(raw_user, entities, form_id_ctx=ctx.form_id)

        system_content = SYSTEM_PROMPT
        if raw_user and not is_arbitrary_request(raw_user):
            hits = kb.search(raw_user, k=2)
            if hits and hits[0].get("coverage", 0) >= 0.4:
                kb_str = "\n\n".join(f"[Nguồn: {h['source']} - {h['section']}]:\n{h['text']}" for h in hits)
                system_content += (
                    f"\n\n[Tài liệu nghiệp vụ liên quan]:\n{kb_str}\n\n"
                    "Hãy sử dụng thông tin trên để trả lời chính xác quy trình hoặc vị trí thao tác."
                )

        msgs: list[dict[str, Any]] = [{"role": "system", "content": system_content}]
        kept = [
            dict(m)
            for m in (ctx.history or [])
            if m.get("role") in ("user", "assistant") and (m.get("content") or "").strip()
        ]
        user_content = _user_context_prefix(ctx) + raw_user
        if hints:
            user_content = user_content + "\n" + "\n".join(hints)
        msgs += kept + [{"role": "user", "content": user_content}]

        executed: list[dict[str, Any]] = []
        plan = plan_route(raw_user, resolved_ids)
        if plan:
            ids = [f"call_route_{i}_{spec['tool']}" for i, spec in enumerate(plan)]
            contents: list[str] = []
            for spec, call_id in zip(plan, ids):
                spec_args = spec.get("args") or {}
                label = step_label(spec["tool"], spec_args)
                emit({"type": "tool_start", "tool": spec["tool"], "args": spec_args, "label": label})
                result = _run_tool(spec["tool"], dict(spec_args))
                contents.append(json.dumps(result, ensure_ascii=False))
                executed.append({"tool": spec["tool"], "args": spec_args, "result": result})
                emit({"type": "tool_end", "tool": spec["tool"], "output": result, "label": label})
            specs = [CallSpec(spec["tool"], dict(spec.get("args") or {})) for spec in plan]
            msgs += exchange(specs, ids, contents, batched=True, with_name=True)
            entities = _merge_entities(entities, executed)

        return {
            "messages": msgs,
            "answer": "",
            "nav": None,
            "steps": [],
            "pills": [],
            "error": None,
            "iterations": 0,
            "tool_calls": [],
            "executed_tools": executed,
            "entities": entities,
        }

    def llm_node(state: AgentState) -> dict[str, Any]:
        """Gọi LLM với Dynamic Tool Selection; nudge khi không gọi tool do guard_node phụ trách."""
        msgs = state.get("messages") or []
        emit({"type": "llm_wait", "step": state.get("iterations", 0)})

        last_user = _turn_user(msgs)
        m_form = FORM_ID_RE.findall(last_user)
        fid_context = m_form[0] if m_form else None

        active_tool_names = select_tools(last_user, form_id=fid_context)
        active_schemas = [schema_map[n] for n in active_tool_names if n in schema_map]

        resp = llm.chat(messages=msgs, tools=active_schemas)
        tool_calls = resp.get("tool_calls") or []
        content = resp.get("content") or ""

        assistant_msg: dict[str, Any] = {"role": "assistant"}
        if content:
            assistant_msg["content"] = content
        if tool_calls:
            assistant_msg["tool_calls"] = tool_calls

        return {
            "messages": list(msgs) + [assistant_msg],
            "tool_calls": tool_calls,
            "executed_tools": state.get("executed_tools") or [],
            "answer": content if not tool_calls else (state.get("answer") or ""),
        }

    def guard_node(state: AgentState) -> dict[str, Any]:
        """Nhắc LLM gọi tool khi lượt đầu chưa chạy tool nào mà câu hỏi mang ý định tra cứu.

        Nudge là tin nhắn `user` (Qwen chỉ nhận một system message ở đầu); mỗi lượt chỉ nhắc một lần.
        """
        if state.get("tool_calls"):
            # after_llm chạm MAX_ITERATIONS mà vẫn còn tool_calls: bỏ calls, trả lời những gì có.
            return {"tool_calls": []}

        msgs = list(state.get("messages") or [])
        last_user = _turn_user(msgs)
        already_nudged = any(m.get("role") == "user" and m.get("content") in _NUDGES for m in msgs)
        if (
            state.get("iterations", 0) == 0
            and not (state.get("executed_tools") or [])
            and not already_nudged
            and (is_arbitrary_request(last_user) or _is_action_request(last_user))
            and not has_doc_question(last_user)
        ):
            text = NUDGE_ARBITRARY if is_arbitrary_request(last_user) else NUDGE
            return {"messages": msgs + [{"role": "user", "content": text}]}
        return {"tool_calls": []}

    def tools_node(state: AgentState) -> dict[str, Any]:
        """Thực thi các tool calls do LLM yêu cầu, chặn lặp và quá giới hạn mỗi vòng qua cap_round."""
        tool_calls = state.get("tool_calls") or []
        msgs = list(state.get("messages") or [])
        executed = list(state.get("executed_tools") or [])
        iters = state.get("iterations", 0) + 1
        captured_nav = state.get("nav")

        seen = {
            CallSpec(str(c.get("tool") or ""), dict(c.get("args") or {})).key()
            for c in executed
            if not (isinstance(c.get("result"), dict) and "error" in c["result"])
        }
        run_calls, refused = cap_round(tool_calls, seen=seen, limit=MAX_CALLS_PER_ROUND)
        refused_ids = {id(tc) for tc in refused}
        for tc in tool_calls:
            if id(tc) in refused_ids:
                fn_info = tc.get("function") or {}
                name = fn_info.get("name")
                msgs.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id") or f"call_{name}",
                    "name": name,
                    "content": json.dumps(TOO_MANY_CALLS, ensure_ascii=False),
                })
                continue
            captured_nav = _execute([tc], msgs, executed) or captured_nav

        entities = _merge_entities(list(state.get("entities") or []), executed)

        return {
            "messages": msgs,
            "tool_calls": [],
            "executed_tools": executed,
            "nav": captured_nav,
            "iterations": iters,
            "entities": entities,
        }

    def answer_node(state: AgentState, runtime: Runtime[Ctx]) -> dict[str, Any]:
        """Tạo câu trả lời cuối cùng, định dạng steps và pills, phát sự kiện answer."""
        if cancelled():
            raise Cancelled()
        ctx = runtime.context or Ctx()
        executed = state.get("executed_tools") or []
        answer_text = state.get("answer") or ""

        matches = FORM_ID_RE.findall(answer_text)
        fid = matches[0] if matches else None

        steps = [_format_step(c) for c in executed]
        pills = _build_pills(executed, detected_form_id=fid)

        emit({
            "type": "answer",
            "text": answer_text,
            "message_id": ctx.message_id,
            "steps": steps,
            "pills": pills,
            "nav": state.get("nav"),
            "tool_calls": executed,
        })

        return {
            "answer": answer_text,
            "steps": steps,
            "pills": pills,
            "nav": state.get("nav"),
            "tool_calls": executed,
        }

    return context_node, llm_node, guard_node, tools_node, answer_node
