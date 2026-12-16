"""Live evaluation scenarios for deterministic multi-step workflows."""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

SCENARIOS = [
    ("MS1", "có việc gì bị kẹt không, và bộ phận nào nhiều máy quá hạn nhất", ["kẹt|trễ", "bộ phận"]),
    ("MS2", "máy quá hạn và việc bị kẹt", ["quá hạn", "kẹt|trễ"]),
    ("MS3", "so sánh May11 và May9", ["May11", "May9"]),
    ("MS4", "tổng quan và so sánh theo bộ phận", ["tổng", "bộ phận"]),
    ("MS5", "ai phụ trách nhiều máy quá hạn nhất và những việc nào đang kẹt", ["phụ trách|PIC|người", "kẹt|trễ"]),
    ("MS6", "máy sắp đến hạn và kế hoạch hiệu chuẩn tháng này", ["sắp|hạn", "kế hoạch"]),
    ("MS7", "kế hoạch MSA năm nay và việc MSA nào đang trễ", ["MSA", "trễ|kẹt"]),
    ("MS8", "chi tiết HA-06-01 và May14", ["HA-06-01", "May14"]),
    ("MS9", "bộ phận LASER DRILLING có máy nào quá hạn, ai phụ trách", ["LASER", "phụ trách|PIC"]),
    ("MS10", "bản tin hôm nay và việc bị kẹt", ["hôm nay|bản tin", "kẹt|trễ"]),
    ("MS11", "máy quá hạn ở LASER DRILLING, soạn nhập hiệu chuẩn cho máy đầu tiên", ["quá hạn", "xác nhận|cần|thiếu"]),
    ("MS12", "so sánh bộ phận và danh sách máy đang hiệu chuẩn", ["bộ phận", "đang|In progress"]),
]


def score(sc, out: dict) -> dict:
    from domain.msm.tools import WRITE_TOOLS

    answer = out.get("answer", "")
    distinct = {(call["tool"], json.dumps(call.get("args", {}), sort_keys=True))
                for call in out.get("tool_calls", []) if call["tool"] not in WRITE_TOOLS}
    reads = len(distinct)
    reads_ok = reads >= 2
    keywords_ok = all(any(word.casefold() in answer.casefold() for word in group.split("|"))
                      for group in sc[2])
    write_ok = out.get("writes", 0) == 0
    return {"reads": reads, "reads_ok": reads_ok, "keywords_ok": keywords_ok,
            "write_ok": write_ok, "pass": reads_ok and keywords_ok and write_ok}


def main(selected):
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    from agent_core.retrieval.embedding import from_config as embedding_from_config
    from domain.msm import config, trace
    from domain.msm.client import MsmClient
    from domain.msm.kb import KB
    from domain.msm.service import AgentService

    trace.set_sink(root / "logs" / "msm" / f"multistep_trace_{dt.datetime.now():%Y%m%d_%H%M}.jsonl")
    client = MsmClient(config.MSM_USER, config.MSM_PASSWORD)
    client.signin()
    svc = AgentService(kb=KB(embedding_provider=embedding_from_config()))
    results = []
    for sc in SCENARIOS:
        sid, question, _ = sc
        if selected and sid not in selected:
            continue
        thread_id = f"{client.username}:multistep"
        svc.reset(thread_id)
        before = len(trace.TRACE)
        out = svc.ask(client, thread_id, question)
        out["writes"] = sum(1 for event in trace.TRACE[before:] if event["event"] == "msm.write")
        verdict = score(sc, out)
        row = {"id": sid, "question": question, "answer": out["answer"], "tool_calls": out["tool_calls"], **verdict}
        results.append(row)
        print(f"{sid}: {'PASS' if verdict['pass'] else 'FAIL'} reads={verdict['reads']} keywords={verdict['keywords_ok']} writes={out['writes']}")
    path = root / "eval" / "msm" / "results" / f"multistep_{dt.datetime.now():%Y%m%d_%H%M}.json"
    path.write_text(json.dumps({"results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"PASS {sum(r['pass'] for r in results)}/{len(results)} → {path}")


if __name__ == "__main__":
    main(sys.argv[1:])
