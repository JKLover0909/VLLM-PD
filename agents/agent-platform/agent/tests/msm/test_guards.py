def test_correction_markers_contains_core():
    from domain.msm.guards import CORRECTION_MARKERS
    for m in ("nhầm", "ý tôi là", "mã là"):
        assert m in CORRECTION_MARKERS


def test_llm_result_strips_api_ids():
    from domain.msm.guards import llm_result
    out = llm_result({"ok": False, "error": "API", "message": "MSM_MACHINE_UPDATE_002 HTTP 500",
                      "steps": [{"api": "MSM_MACHINE_UPDATE_002", "why": "đổi tên", "ok": False,
                                 "error": "MSM_MACHINE_UPDATE_002 HTTP 500"}]})
    flat = str(out)
    assert "MSM_" not in flat and out["steps"][0]["why"] == "đổi tên"
