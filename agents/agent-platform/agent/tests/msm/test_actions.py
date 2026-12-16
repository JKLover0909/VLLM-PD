from agent_core.safety.gate import ActionStep
from domain.msm.actions import PendingAction, execute


def test_execute_done_records_include_why():
    pa = PendingAction("update_machine", "M1", "summary",
                       [ActionStep("MSM_MACHINE_UPDATE_001", "update", {}, "sửa thông tin thiết bị")],
                       lambda c: {"ok": True})

    class FakeClient:
        def write(self, api, payload, verb):
            return {"requestId": "r1"}

        def rows(self, *a, **k):
            return []

    res = execute(FakeClient(), pa)
    assert res["steps"][0]["why"] == "sửa thông tin thiết bị"
