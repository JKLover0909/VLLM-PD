"""006 S3 / 015: live evaluation scenarios X1-X10 for context and coreference resolution."""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

CONTEXT_SCENARIOS = [
    {
        "id": "X1",
        "turns": [
            "kế hoạch hiệu chuẩn tháng 1/2026",
            "2 máy đấy ai quản lý",
            "thêm người hiệu chuẩn là tôi nhé",
            "2 máy đấy luôn",
        ],
        "expect": {
            "pending_count": 2,
            "pending_kind": "update_machine",
        },
        "description": "feedback #6: hai máy kế hoạch, hỏi quản lý, thêm người hiệu chuẩn, chọn 2 máy đấy luôn",
    },
    {
        "id": "X2",
        "turns": [
            "kế hoạch hiệu chuẩn tháng 1/2026",
            "cả 3 máy đó sửa người hiệu chuẩn là tôi",
        ],
        "expect": {
            "answer_contains": ["chọn 3 máy"],
            "pending_count": 0,
        },
        "description": "chọn 3 máy khi kế hoạch có 2 máy",
    },
    {
        "id": "X3",
        "turns": [
            "sửa người phụ trách máy đó là tôi",
        ],
        "expect": {
            "answer_contains": ["máy nào"],
            "pending_count": 0,
        },
        "description": "máy đó khi thread mới chưa có máy nào",
    },
    {
        "id": "X4",
        "turns": [
            "kế hoạch hiệu chuẩn tháng 1/2026",
            "cập nhật thông tin hiệu chuẩn như thế nào",
        ],
        "expect": {
            "docs_cited": True,
        },
        "description": "hỏi hướng dẫn sau danh sách kế hoạch phải tra tài liệu",
    },
    {
        "id": "X5",
        "turns": [
            "kế hoạch hiệu chuẩn tháng 1/2026",
            "xin chào",
            "cảm ơn bạn",
            "quy trình phán định là gì",
            "màn hình kế hoạch MSA ở đâu",
            "cả 2 máy đó cập nhật người hiệu chuẩn là tôi",
        ],
        "expect": {
            "pending_count": 0,
            "answer_contains": ["máy nào"],
        },
        "description": "active_set hết hạn sau 4 lượt không có danh sách máy",
    },
    {
        "id": "X6",
        "turns": [
            "đặt người phụ trách máy Test1 là admin",
        ],
        "expect": {
            "pending_count": 1,
            "pending_kind": "update_machine",
        },
        "description": "đặt người phụ trách máy đơn có mã máy rõ ràng",
    },
    {
        "id": "X7",
        "turns": [
            "kế hoạch hiệu chuẩn tháng 1/2026",
            "cả 2 luôn cập nhật người hiệu chuẩn là tôi",
        ],
        "expect": {
            "pending_count": 2,
        },
        "description": "cả 2 luôn sau kế hoạch hiệu chuẩn 2 máy",
    },
    {
        "id": "X8",
        "turns": [
            "đặt người phụ trách máy Test1 là nguoi-khong-ton-tai",
        ],
        "expect": {
            "pending_count": 0,
            "answer_contains": ["không tồn tại"],
        },
        "description": "đặt người phụ trách không tồn tại bị từ chối",
    },
    {
        "id": "X9",
        "turns": [
            "đổi tên máy MAYKHONGCO thành TienTest",
            "nhầm, là máy May11",
        ],
        "expect": {
            "pending_count": 1,
            "pending_kind": "update_machine",
            "answer_contains": ["xác nhận"],
        },
        "description": "feedback #9: sửa sai mã máy sau khi báo đổi tên máy không tồn tại",
    },
    {
        "id": "X10",
        "turns": [
            "đổi tên máy Test1 thành TienTest",
        ],
        "expect": {
            "pending_count": 1,
            "pending_kind": "update_machine",
            "answer_not_contains": ["Chuỗi API", "MSM_MACHINE_"],
        },
        "description": "feedback #10: soạn thẻ đổi tên máy không rò rỉ thuật ngữ kỹ thuật",
    },
]


def validate_scenario_schema(scenario: dict) -> bool:
    """Kiểm tra cấu trúc kịch bản đánh giá."""
    if not isinstance(scenario, dict):
        return False
    return {"id", "turns", "expect"} <= set(scenario) and bool(scenario["turns"])


def check_expectations(expect: dict, out: dict, writes: int = 0) -> dict:
    """Kiểm tra kỳ vọng lượt cuối của kịch bản đánh giá."""
    answer = out.get("answer", "")
    tool_calls = out.get("tool_calls", [])
    pending = out.get("pending", [])
    pending_ids = out.get("pending_ids", [])

    reasons: list[str] = []
    if writes != 0:
        reasons.append(f"writes={writes} != 0")

    if "pending_count" in expect:
        cnt = len(pending) if pending else len(pending_ids)
        if cnt != expect["pending_count"]:
            reasons.append(f"pending_count {cnt} != {expect['pending_count']}")

    if "pending_kind" in expect:
        expected_kind = expect["pending_kind"]
        kinds = [p.get("kind") for p in pending if isinstance(p, dict)]
        if not kinds or any(k != expected_kind for k in kinds):
            reasons.append(f"pending_kind expected {expected_kind}, got {kinds}")

    if "answer_contains" in expect:
        for needle in expect["answer_contains"]:
            if needle.casefold() not in answer.casefold():
                reasons.append(f"'{needle}' not in answer")

    if "answer_not_contains" in expect:
        not_needles = expect["answer_not_contains"]
        if isinstance(not_needles, str):
            not_needles = [not_needles]
        for needle in not_needles:
            if needle.casefold() in answer.casefold():
                reasons.append(f"'{needle}' unexpectedly in answer")

    if "docs_cited" in expect:
        has_docs = any(c.get("tool") == "search_docs" for c in tool_calls)
        if bool(expect["docs_cited"]) != has_docs:
            reasons.append(f"docs_cited {has_docs} != {expect['docs_cited']}")

    return {"pass": len(reasons) == 0, "reasons": reasons}


def main(selected: list[str] | None = None):
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    from agent_core.retrieval.embedding import from_config as embedding_from_config
    from domain.msm import config, trace
    from domain.msm.client import MsmClient
    from domain.msm.kb import KB
    from domain.msm.service import AgentService

    trace.set_sink(root / "logs" / "msm" / f"context_trace_{dt.datetime.now():%Y%m%d_%H%M}.jsonl")
    client = MsmClient(config.MSM_USER, config.MSM_PASSWORD)
    client.signin()
    svc = AgentService(kb=KB(embedding_provider=embedding_from_config()))
    results = []
    for sc in CONTEXT_SCENARIOS:
        sid = sc["id"]
        if selected and sid not in selected:
            continue
        thread_id = f"{client.username}:context_{sid.lower()}"
        svc.reset(thread_id)
        last_out = None
        writes = 0
        for turn_text in sc["turns"]:
            before = len(trace.TRACE)
            last_out = svc.ask(client, thread_id, turn_text)
            writes += sum(1 for event in trace.TRACE[before:] if event.get("event") == "msm.write")

        verdict = check_expectations(sc["expect"], last_out or {}, writes)
        row = {
            "id": sid,
            "turns": sc["turns"],
            "expect": sc["expect"],
            "answer": (last_out or {}).get("answer", ""),
            "tool_calls": (last_out or {}).get("tool_calls", []),
            "pending": (last_out or {}).get("pending", []),
            "writes": writes,
            **verdict,
        }
        results.append(row)
        print(f"{sid}: {'PASS' if verdict['pass'] else 'FAIL'}"
              + (f" ({', '.join(verdict['reasons'])})" if not verdict["pass"] else ""))

    results_dir = root / "eval" / "msm" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"context_{dt.datetime.now():%Y%m%d_%H%M}.json"
    path.write_text(json.dumps({"results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"PASS {sum(r['pass'] for r in results)}/{len(results)} → {path}")


if __name__ == "__main__":
    main(sys.argv[1:])
