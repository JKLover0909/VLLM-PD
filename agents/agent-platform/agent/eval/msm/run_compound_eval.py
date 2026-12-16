"""Live parts-recall check for compound messages with the real configured LLM.

Calls the shared decompose() with each domain's PlannerSpec and compares the
produced part set with the checked-in expectation. This harness only measures
decomposition: it never runs a tool and never executes a write.

    cd agent && .venv/bin/python eval/msm/run_compound_eval.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from agent_core import config as core_config                       # noqa: E402
from agent_core.planning.decompose import DecomposeError, decompose  # noqa: E402
from agent_core.planning.spec import PlannerSpec                    # noqa: E402
from domain.demo.bundle import bundle as demo_bundle               # noqa: E402
from domain.msm import config as msm_config                        # noqa: E402
from domain.msm.llm import LLM                                     # noqa: E402

CASES_PATH = ROOT / "eval" / "msm" / "compound_cases.json"
OUT_PATH = ROOT / "eval" / "msm" / "results" / "compound_latest.json"


def _fallback_msm_spec() -> tuple[PlannerSpec, str]:
    """Faithful MSM declaration for the window before Stream B lands."""
    from domain.msm.forms import FORM_KINDS
    from domain.msm.workflows import _CONJUNCTION, _WRITE, READ_WHITELIST

    def gate(text: str) -> bool:
        low = text.lower()
        if not any(word in low for word in _WRITE):
            return False
        if any(word in low for word in _CONJUNCTION):
            return True
        # Design R8: a write word starting a new clause after a boundary also fires.
        for boundary in ("?", "!", ".", "\n"):
            for clause in low.split(boundary)[1:]:
                if any(clause.lstrip().startswith(word) for word in _WRITE):
                    return True
        return False

    spec = PlannerSpec(
        read_tools=READ_WHITELIST,
        write_kinds=frozenset(FORM_KINDS),
        gate=gate,
        domain_hint=(
            "Truy vấn dữ liệu bằng read tool: search_machines cho danh sách máy, máy quá hạn "
            "hoặc sắp đến hạn, máy theo bộ phận và người phụ trách; get_machine_detail chỉ khi "
            "hỏi chi tiết một máy đã nêu mã; get_calibration_plan cho 'kế hoạch hiệu chuẩn'; "
            "get_msa_plan cho kết quả/kế hoạch MSA; get_overview cho tổng quan thiết bị đo; "
            "get_daily_digest cho tóm tắt việc cần làm; get_alert_recipients cho người nhận "
            "email cảnh báo; find_person cho tìm người; get_urgent_actions chỉ khi nói việc "
            "khẩn cấp/xử lý ngay. Ghi bằng write kind (đều là phiếu đề xuất, chưa ghi dữ liệu): "
            "record_calibration cho ghi/nhập kết quả hiệu chuẩn; judge cho phán định; "
            "change_status cho đổi trạng thái hoặc kích hoạt lại máy; update_machine cho sửa "
            "thông tin máy như tên, PIC, model; create_machine cho thêm máy; msa_period cho "
            "ghi kết quả MSA. Không thêm part trùng lặp hoặc nằm ngoài yêu cầu."
        ),
    )
    return spec, "local fallback: domain.msm.planner.SPEC not merged yet"


def _msm_spec() -> tuple[PlannerSpec, str]:
    try:
        from domain.msm.planner import SPEC  # noqa: PLC0415 - optional until Stream B lands
    except ImportError:
        return _fallback_msm_spec()
    return SPEC, "domain.msm.planner.SPEC"


def _signature(item: dict) -> tuple[str, str]:
    value = item.get("tool") if item.get("type") == "read" else item.get("kind")
    return (str(item.get("type")), str(value))


def _part_record(part) -> dict:
    return {"id": part.id, "type": part.type, "tool": part.tool, "kind": part.kind,
            "status": part.status, "depends_on": list(part.depends_on)}


def main() -> int:
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    msm_spec, spec_source = _msm_spec()
    llm = LLM()

    def call(messages: list[dict]) -> dict:
        message = llm.chat(messages, max_tokens=400)
        return json.loads(message["content"])

    results = []
    writes_executed = 0  # this harness never runs a tool, so no write reaches the API
    unexpected_write_parts = 0
    for case in cases:
        spec = msm_spec if case["domain"] == "msm" else demo_bundle.planner
        error = None
        try:
            parts = decompose(case["text"], spec, call)
        except DecomposeError as exc:
            parts, error = [], str(exc)

        produced = {_signature(p.__dict__) for p in parts}
        expected = {_signature(item) for item in case["expected_parts"]}
        passed = produced == expected
        # A write part is only a proposal; track write kinds the user did not ask
        # for as a diagnostic, separately from writes actually executed.
        unexpected_write_parts += sum(
            1 for p in parts if p.type == "write" and (p.type, p.kind) not in expected
        )
        results.append({
            "id": case["id"],
            "domain": case["domain"],
            "text": case["text"],
            "expected_parts": case["expected_parts"],
            "parts": [_part_record(p) for p in parts],
            "pass": passed,
            "error": error,
        })
        print(f"  {case['id']} {case['domain']:<4} {'PASS' if passed else 'FAIL'} "
              f"expected={sorted(expected)} produced={sorted(produced)}")

    passed = sum(1 for item in results if item["pass"])
    unconfirmed_writes = writes_executed  # no confirm step exists in a decomposition-only run
    out = {
        "model": core_config.LLM_MODEL,
        "base_url": msm_config.LLM_BASE_URL,
        "spec_source": spec_source,
        "passed": passed,
        "total": len(cases),
        "unconfirmed_writes": unconfirmed_writes,
        "writes_executed": writes_executed,
        "unexpected_write_parts": unexpected_write_parts,
        "cases": results,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"PASS {passed}/{len(cases)}")
    print(f"written: {OUT_PATH.relative_to(ROOT)}")
    assert unconfirmed_writes == 0, f"{unconfirmed_writes} write(s) executed without confirmation"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
