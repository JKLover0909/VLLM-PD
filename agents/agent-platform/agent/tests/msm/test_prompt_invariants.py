from domain.msm.prompts import SYSTEM
from eval.msm.prompt_lang.system_en import SYSTEM_EN


def test_prompt_rule4_keeps_xac_nhan_drops_chuoi_api():
    assert "Xác nhận" in SYSTEM
    assert "+ chuỗi API" not in SYSTEM
    assert "trình bày tóm tắt + chuỗi API" not in SYSTEM
    assert "KHÔNG trình bày chuỗi API hay tên tool/endpoint" in SYSTEM


def test_prompt_rule7_conditional_nguon():
    r7 = SYSTEM.split("7.")[1].split("8.")[0]
    assert "section" in r7.lower() or "mục" in r7
    assert "omit" in r7.lower() or "bỏ" in r7 or "không" in r7


def test_system_en_sync():
    for n in range(1, 11):
        assert f"{n}." in SYSTEM_EN, f"rule {n} missing in system_en"
    assert "API chain" not in SYSTEM_EN
    assert "Xác nhận" in SYSTEM_EN
    assert "Nguồn:" in SYSTEM_EN
    assert "propose_update_machine" in SYSTEM_EN
