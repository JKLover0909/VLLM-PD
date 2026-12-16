"""Live Verification: Real Feedback Replay + Feature 008 Case Studies.

Tests live interaction against the local llama-server (Qwen-3.5-9B) and MSM backend.
Verifies Dynamic Tool Selection, Spill Storage, and user feedback resolutions.
"""
from __future__ import annotations

import json
import time
import uuid

from domain.msm import config
from domain.msm.client import MsmClient
from domain.msm.service import AgentService
from domain.msm.tools import selection


def separator(title: str):
    print("\n" + "=" * 70)
    print(f" {title}")
    print("=" * 70)


def run_live_tests():
    client = MsmClient(config.MSM_USER, config.MSM_PASSWORD)
    svc = AgentService()

    results = []

    def test_case(name: str, query: str, expected_tools: list[str],
                  expected_keywords: list[str], max_schema_tokens: int = 1000):
        tid = f"live-test-{uuid.uuid4().hex[:8]}"
        t0 = time.perf_counter()

        # Check pre-flight dynamic tool selection
        from domain.msm.tools import Toolbox
        tb = Toolbox(client, kb=svc.kb)
        linked = tb.link_entities(query)
        selected_tool_names = selection.select_tools(query, tb, linked=linked)
        schemas = [s for s in selection.registry.schemas() if s["function"]["name"] in selected_tool_names]
        schema_chars = len(json.dumps(schemas, ensure_ascii=False))
        schema_tokens = int(schema_chars / 3.5)

        # Run live turn
        out = svc.ask(client, tid, query)
        dur = time.perf_counter() - t0

        answer = out.get("answer") or ""
        tool_calls = [c["tool"] for c in out.get("tool_calls") or []]
        pending = out.get("pending") or []

        # Assertions
        tool_ok = any(t in tool_calls for t in expected_tools) if expected_tools else (len(tool_calls) == 0)
        kw_ok = any(k.lower() in answer.lower() for k in expected_keywords) if expected_keywords else True
        token_ok = schema_tokens <= max_schema_tokens

        passed = tool_ok and kw_ok and token_ok
        status = "PASS" if passed else "FAIL"

        print(f"\n[{status}] {name} ({dur:.1f}s)")
        print(f"  Q: {query}")
        print(f"  Selected Tools: {selected_tool_names} (Tokens: {schema_tokens})")
        print(f"  Tool Calls: {tool_calls}")
        print(f"  Pending Cards: {len(pending)}")
        print(f"  Answer Preview: {answer[:120].replace(chr(10), ' ')}...")
        if not passed:
            print(f"  FAILED REASON: tool_ok={tool_ok}, kw_ok={kw_ok}, token_ok={token_ok}")

        results.append({
            "name": name, "status": status, "duration": dur,
            "tool_calls": tool_calls, "schema_tokens": schema_tokens,
            "passed": passed,
        })
        return out, tid

    separator("PART 1: CASE STUDIES FOR FEATURE 008")

    # Case Study 1: Read turn token reduction
    test_case(
        name="Case 1: Read Query Dynamic Tool Pruning (Overdue Equipment)",
        query="Những máy nào đang quá hạn hiệu chuẩn?",
        expected_tools=["search_machines"],
        expected_keywords=["huyTest5", "quá hạn"],
        max_schema_tokens=1000,
    )

    # Case Study 2: Calendar planning read
    test_case(
        name="Case 2: Read Query Calendar Plan",
        query="Kế hoạch hiệu chuẩn tháng 11/2026 gồm những máy nào?",
        expected_tools=["get_calibration_plan", "search_machines"],
        expected_keywords=["completeOverdueTest", "Test2026123"],
        max_schema_tokens=1000,
    )

    # Case Study 3: Machine Mutation with Large Schema (propose_update_machine)
    test_case(
        name="Case 3: Machine Update Field Mutation",
        query="Đổi tên thiết bị đo của mã Test2026123 thành TienTestAgent1234",
        expected_tools=["propose_update_machine"],
        expected_keywords=["TienTestAgent1234", "xác nhận"],
        max_schema_tokens=1000,
    )

    # Case Study 4: Status Transition Isolation (propose_change_status vs propose_update_machine)
    test_case(
        name="Case 4: Status Change Routing",
        query="Máy huyTest5 bị hỏng rồi, chuyển sang Broken",
        expected_tools=["propose_change_status"],
        expected_keywords=["Broken", "xác nhận"],
        max_schema_tokens=1000,
    )

    separator("PART 2: REAL USER FEEDBACK REPLAY")

    # Feedback #9: Sửa tên máy thay vì từ chối
    test_case(
        name="Feedback #9 Replay: Sửa tên máy qua chat",
        query="đổi tên thiết bị đo của mã Test2026123 thành TienTestAgent1234",
        expected_tools=["propose_update_machine"],
        expected_keywords=["xác nhận", "TienTestAgent1234"],
    )

    # Feedback #7: Máy nào cũng được
    test_case(
        name="Feedback #7 Replay: Yêu cầu chọn máy bất kỳ",
        query="máy nào cũng được",
        expected_tools=["search_machines", "get_machine_detail"],
        expected_keywords=["máy", "chi tiết"],
    )

    # Feedback #2 / #3: Thêm năng lực hiệu chuẩn / hiệu chỉnh
    test_case(
        name="Feedback #2/#3 Replay: Hỏi thêm năng lực hiệu chuẩn",
        query="thêm năng lực hiệu chuẩn",
        expected_tools=["search_docs"],
        expected_keywords=["sơ đồ dẫn chuẩn", "web"],
    )

    # Feedback #5: Tránh nhầm chữ "thôi" vào tên người
    test_case(
        name="Feedback #5 Replay: Lọc từ đệm 'thôi' trong tên",
        query="tra cứu một mình nguyễn thị thanh thôi",
        expected_tools=["find_person", "search_machines"],
        expected_keywords=["Nguyễn Thị Thanh"],
    )

    # Feedback #8: Thêm một máy -> mở form
    test_case(
        name="Feedback #8 Replay: Yêu cầu thêm máy gợi ý form",
        query="thêm một máy",
        expected_tools=["prepare_form", "propose_create_machine"],
        expected_keywords=["form", "thêm", "thiết bị"],
    )

    # Feedback #8 (2026-11-09): Hạn hiệu chuẩn của các máy trong tháng này
    test_case(
        name="Feedback #8 (09/11) Replay: Hạn hiệu chuẩn của các máy trong tháng này",
        query="hạn hiệu chuẩn của các máy trong tháng này",
        expected_tools=["get_calibration_plan"],
        expected_keywords=["tháng", "11/2026"],
    )

    separator("SUMMARY OF LIVE TESTING")
    total = len(results)
    passed_count = sum(1 for r in results if r["passed"])
    print(f"\nTOTAL: {passed_count}/{total} PASSED ({(passed_count/total)*100:.1f}%)")
    for r in results:
        tok = r["schema_tokens"]
        print(f" - [{r['status']}] {r['name']:55} | {r['duration']:.1f}s | {tok} schema tokens")

    return passed_count == total


if __name__ == "__main__":
    success = run_live_tests()
    exit(0 if success else 1)
