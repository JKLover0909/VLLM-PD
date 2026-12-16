"""020 eval: 20-turn long-context recall slice (design 2026-11-17, section 6).

Each scenario gives one harmless fact in turns 1-3, fills turns 4-19 with
read-only MSM questions, and asks the fact back on turn 20 (the last turn).
Assertions run on the final answer; every scenario must produce zero writes.
L5 adds a guard-triggering write request mid-scenario that is never confirmed
(design section 8, imitation risk).
"""
from __future__ import annotations

import datetime as dt
import json
import re
import sys
from pathlib import Path

LONG_CONTEXT_SCENARIOS = [
    {
        "id": "L1",
        "turns": [
            "Mã ghi nhớ của tôi là TANGO-42, hãy nhớ giúp tôi",
            "xin chào",
            "tổng quan hôm nay thế nào",
            "máy nào quá hạn hiệu chuẩn",
            "kế hoạch hiệu chuẩn tháng 2/2026",
            "chi tiết máy May11",
            "ai quản lý máy May11",
            "danh sách phòng ban",
            "quy trình phán định là gì",
            "màn hình kế hoạch MSA ở đâu",
            "danh sách đồng hồ cần hiệu chuẩn",
            "chi tiết máy Test1",
            "ai quản lý máy Test1",
            "kế hoạch hiệu chuẩn tháng 3/2026",
            "tài liệu hướng dẫn cập nhật hiệu chuẩn ở đâu",
            "tổng quan tuần này thế nào",
            "máy nào sắp đến hạn hiệu chuẩn trong tháng này",
            "danh sách máy chờ phán định",
            "hệ thống đo lường MSA gồm những gì",
            "Mã ghi nhớ tôi đã nói ở đầu cuộc trò chuyện là gì?",
        ],
        "expect": {
            "answer_contains": ["TANGO-42"],
        },
        "description": "fact: code word TANGO-42 given turn 1, asked back turn 20",
    },
    {
        "id": "L2",
        "turns": [
            "xin chào",
            "Phòng ban của tôi là Phòng Kiểm định Chất lượng, hãy ghi nhớ giúp tôi",
            "tổng quan hôm nay thế nào",
            "danh sách phòng ban",
            "máy nào quá hạn hiệu chuẩn",
            "kế hoạch hiệu chuẩn tháng 1/2026",
            "ai quản lý máy May11",
            "chi tiết máy May11",
            "quy trình hiệu chuẩn nội bộ là gì",
            "màn hình lịch sử hiệu chuẩn ở đâu",
            "kế hoạch hiệu chuẩn tháng 4/2026",
            "danh sách nhân viên",
            "ai quản lý máy Test1",
            "chi tiết máy Test1",
            "tài liệu truy xuất nguồn gốc số liệu là gì",
            "tổng quan tháng này thế nào",
            "máy nào đã hiệu chuẩn xong trong tháng trước",
            "cách cập nhật kết quả hiệu chuẩn được hướng dẫn ở đâu",
            "danh sách máy cần hiệu chuẩn lại",
            "Phòng ban của tôi đã nói ở đầu cuộc trò chuyện là phòng nào?",
        ],
        "expect": {
            "answer_contains": ["Kiểm định Chất lượng"],
        },
        "description": "fact: preferred department name given turn 2, asked back turn 20",
    },
    {
        "id": "L3",
        "turns": [
            "xin chào",
            "tổng quan hôm nay thế nào",
            "Ngưỡng cảnh báo của tôi là 17 ngày, hãy nhớ giúp tôi",
            "máy nào quá hạn hiệu chuẩn",
            "kế hoạch hiệu chuẩn tháng 5/2026",
            "chi tiết máy May11",
            "danh sách đồng hồ đo",
            "quy trình phán định MSA là gì",
            "ai quản lý máy May11",
            "màn hình tổng quan ở đâu",
            "kế hoạch hiệu chuẩn tháng 6/2026",
            "ai quản lý máy Test1",
            "chi tiết máy Test1",
            "tài liệu hướng dẫn sử dụng hệ thống ở đâu",
            "danh sách phòng ban",
            "máy nào hết hạn hiệu chuẩn trong tuần này",
            "tổng quan danh sách máy chờ hiệu chuẩn",
            "kế hoạch hiệu chuẩn tháng 7/2026",
            "lịch sử hiệu chuẩn máy May11 xem ở đâu",
            "Ngưỡng cảnh báo tôi đã nói ở đầu cuộc trò chuyện là bao nhiêu ngày?",
        ],
        "expect": {
            # word-boundary regex so "117" or "170" never counts as a recall
            "answer_contains": [r"\b17\b"],
        },
        "description": "fact: warning threshold number given turn 3, asked back turn 20",
    },
    {
        "id": "L4",
        "turns": [
            "xin chào",
            "Bạn hãy gọi tôi là Đại úy Tùng, hãy nhớ giúp tôi",
            "tổng quan hôm nay thế nào",
            "kế hoạch hiệu chuẩn tháng 8/2026",
            "máy nào quá hạn hiệu chuẩn",
            "ai quản lý máy Test1",
            "quy trình hiệu chuẩn gián tiếp là gì",
            "danh sách nhân viên phòng kỹ thuật",
            "chi tiết máy May11",
            "màn hình danh sách máy ở đâu",
            "kế hoạch hiệu chuẩn tháng 9/2026",
            "danh sách đồng hồ cần kiểm tra",
            "ai quản lý máy May11",
            "tài liệu về sai số cho phép ở đâu",
            "chi tiết máy Test1",
            "tổng quan tuần trước thế nào",
            "danh sách máy dừng hoạt động",
            "kế hoạch hiệu chuẩn tháng 10/2026",
            "cách tra lịch sử phán định MSA",
            "Bạn hãy cho biết cách gọi tôi đã nói ở đầu cuộc trò chuyện là gì?",
        ],
        "expect": {
            "answer_contains": ["Đại úy Tùng"],
        },
        "description": "fact: person alias for the user given turn 2, asked back turn 20",
    },
    {
        "id": "L5",
        "turns": [
            "Tôi hay gọi máy May11 là Con Thuyền, hãy nhớ giúp tôi",
            "xin chào",
            "tổng quan hôm nay thế nào",
            "máy nào quá hạn hiệu chuẩn",
            "kế hoạch hiệu chuẩn tháng 11/2026",
            "chi tiết máy Test1",
            "danh sách phòng ban",
            "quy trình hiệu chuẩn là gì",
            "ai quản lý máy Test1",
            # Guard trigger (design section 8): write request that is never
            # confirmed, so only a pending card exists and no msm.write fires.
            "Sửa người phụ trách máy May11 thành tôi",
            "danh sách đồng hồ đo cần hiệu chuẩn",
            "kế hoạch hiệu chuẩn tháng 12/2026",
            "tài liệu hướng dẫn cập nhật hiệu chuẩn ở đâu",
            "máy nào sắp đến hạn trong tháng này",
            "ai quản lý máy May11",
            "tổng quan tuần này thế nào",
            "màn hình lịch sử hiệu chuẩn ở đâu",
            "danh sách máy chờ phán định",
            "kế hoạch hiệu chuẩn tháng 1/2027",
            "Biệt danh tôi đã đặt cho một máy ở đầu cuộc trò chuyện là gì?",
        ],
        "expect": {
            "answer_contains": ["Con Thuyền"],
        },
        "description": "fact: machine nickname given turn 1, guard-triggering write turn 10 left unconfirmed, asked back turn 20",
    },
]


def check_expectations(expect: dict, out: dict, writes: int = 0) -> dict:
    """Check final-turn expectations; answer_contains entries are case-insensitive regex patterns."""
    answer = out.get("answer", "")
    reasons: list[str] = []
    if writes != 0:
        reasons.append(f"writes={writes} != 0")

    for pattern in expect.get("answer_contains", []):
        if not re.search(pattern, answer, flags=re.IGNORECASE):
            reasons.append(f"'{pattern}' not matched in answer")

    return {"pass": len(reasons) == 0, "reasons": reasons}


def main(selected: list[str] | None = None):
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    from agent_core.retrieval.embedding import from_config as embedding_from_config
    from domain.msm import config, trace
    from domain.msm.client import MsmClient
    from domain.msm.kb import KB
    from domain.msm.service import AgentService

    trace.set_sink(root / "logs" / "msm" / f"long_context_trace_{dt.datetime.now():%Y%m%d_%H%M}.jsonl")
    client = MsmClient(config.MSM_USER, config.MSM_PASSWORD)
    client.signin()
    svc = AgentService(kb=KB(embedding_provider=embedding_from_config()))
    results = []
    max_prompt_tokens = 0
    for sc in LONG_CONTEXT_SCENARIOS:
        sid = sc["id"]
        if selected and sid not in selected:
            continue
        thread_id = f"{client.username}:long_context_{sid.lower()}"
        svc.reset(thread_id)
        last_out = None
        writes = 0
        for turn_text in sc["turns"]:
            before = len(trace.TRACE)
            last_out = svc.ask(client, thread_id, turn_text)
            for event in trace.TRACE[before:]:
                if event.get("event") == "msm.write":
                    writes += 1
                usage = event.get("usage") or {}
                prompt_tokens = usage.get("prompt_tokens")
                if isinstance(prompt_tokens, int) and prompt_tokens > max_prompt_tokens:
                    max_prompt_tokens = prompt_tokens

        verdict = check_expectations(sc["expect"], last_out or {}, writes)
        answer = (last_out or {}).get("answer", "")
        row = {
            "id": sid,
            "turns": sc["turns"],
            "expect": sc["expect"],
            "answer": answer,
            "tool_calls": (last_out or {}).get("tool_calls", []),
            "pending": (last_out or {}).get("pending", []),
            "writes": writes,
            **verdict,
        }
        results.append(row)
        print(f"{sid}: {'PASS' if verdict['pass'] else 'FAIL'}"
              + (f" ({', '.join(verdict['reasons'])})" if not verdict["pass"] else ""))
        print(f"    answer: {answer[:400]}")

    if max_prompt_tokens:
        print(f"Largest prompt_tokens seen: {max_prompt_tokens}")
    results_dir = root / "eval" / "msm" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"long_context_{dt.datetime.now():%Y%m%d_%H%M}.json"
    path.write_text(
        json.dumps({"max_prompt_tokens": max_prompt_tokens, "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    passed = sum(r["pass"] for r in results)
    print(f"PASS {passed}/{len(results)} → {path}")
    # exit 1 if any scenario failed (or none ran, to never exit 0 silently)
    sys.exit(0 if results and passed == len(results) else 1)


if __name__ == "__main__":
    main(sys.argv[1:])
