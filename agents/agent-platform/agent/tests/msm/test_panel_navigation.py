import json
import subprocess

from panel_bundle import panel_bundle, panel_functions


def test_panel_navigation_contract():
    content = panel_bundle()
    assert "function navigateToUrl" in content
    assert "function navigateToMachine" in content
    start = content.index("function navigateToUrl")
    end = content.index("\n}", start)
    assert "location.assign" not in content[start:end]
    assert "msm-agent:navigate" in content
    assert "cancelable: true" in content
    assert "machineData" in content
    assert "d.nav" in content
    assert "navigateToMachine(mid)" in content or "navigateToMachine(" in content


def test_panel_machine_tokenizer_negative_lookahead():
    content = panel_bundle()
    # Verify MID_RE contains negative lookahead
    assert "ISO|TCVN|IEC|ASTM|IEEE" in content

    functions = panel_functions()

    # Test parser behavior in Node.js
    script = f"""
    {functions}
    // Test negative lookahead exclusion
    const textStandard = "Tiêu chuẩn ISO-9001 và cổng RS-232, bộ nhớ 16GB";
    const resStandard = inline(textStandard);
    const hasIsoLink = resStandard.includes('data-mid="ISO-9001"');
    const hasRsLink = resStandard.includes('data-mid="RS-232"');
    const hasGbLink = resStandard.includes('data-mid="16GB"');

    // Test positive machine matches
    const textMachine = "Máy May11, thiết bị CAL-01, MM-102 và AGENT-T01";
    const resMachine = inline(textMachine);
    const hasMayLink = resMachine.includes('data-mid="May11"');
    const hasCalLink = resMachine.includes('data-mid="CAL-01"');
    const hasMmLink = resMachine.includes('data-mid="MM-102"');
    const hasAgentLink = resMachine.includes('data-mid="AGENT-T01"');

    console.log(JSON.stringify({{
        hasIsoLink, hasRsLink, hasGbLink,
        hasMayLink, hasCalLink, hasMmLink, hasAgentLink
    }}));
    """
    proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
    out = json.loads(proc.stdout)
    assert out["hasIsoLink"] is False
    assert out["hasRsLink"] is False
    assert out["hasGbLink"] is False
    assert out["hasMayLink"] is True
    assert out["hasCalLink"] is True
    assert out["hasMmLink"] is True
    assert out["hasAgentLink"] is True


def test_panel_table_equipment_column_linking():
    content = panel_bundle()
    functions = panel_functions()

    script = f"""
    {functions}
    const tableMd = `
| STT | Mã thiết bị | Tên thiết bị |
| --- | --- | --- |
| 1 | CAL-2023 | Thước cặp điện tử |
| 2 | N/A | Chưa xác định |
| 3 | MM-99 | Đồng hồ so |
`;
    const html = md(tableMd);
    const hasCalLink = html.includes('data-mid="CAL-2023"');
    const hasMmLink = html.includes('data-mid="MM-99"');
    const hasNaLink = html.includes('data-mid="N/A"');

    console.log(JSON.stringify({{ hasCalLink, hasMmLink, hasNaLink }}));
    """
    proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
    out = json.loads(proc.stdout)
    assert out["hasCalLink"] is True
    assert out["hasMmLink"] is True
    assert out["hasNaLink"] is False
