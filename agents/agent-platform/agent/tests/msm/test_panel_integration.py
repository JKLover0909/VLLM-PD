"""Automated integration tests for msm-agent-panel.js.

Verifies:
1. Animated typing pulse and dynamic turn status progression (SC4).
2. GFM Table parsing into .tbl-wrap with machine links (SC1).
3. Form Autocomplete Dropdown and Visual Diff Highlighting (SC2).
4. Window geometry controls (Expand 760px, Reset) and mobile drawer (SC3).
"""
import json
from pathlib import Path
import subprocess

from panel_bundle import panel_bundle, panel_functions

DEMO_HTML = Path(__file__).resolve().parents[2] / "web" / "msm" / "demo.html"


def test_typing_pulse_and_status_states():
    """Verify animated typing pulse CSS and status state progression (SC4)."""
    content = panel_bundle()
    # 1. CSS animations and classes
    assert ".typing .dots" in content
    assert ".typing .dot" in content
    assert "@keyframes pulseDot" in content
    assert "animation: pulseDot" in content

    # 2. Dynamic status progression text in JS
    assert "Đang phân tích câu hỏi…" in content
    assert "Đang tra cứu dữ liệu…" in content
    assert "Đang tổng hợp câu trả lời…" in content


def test_gfm_table_rendering_integration():
    """Verify markdown table parsing and linkification via simulated JS runtime (SC1)."""
    content = panel_bundle()
    functions = panel_functions()

    js_code = f"""
    {functions}
    const sample = "| Mã máy | Tên máy | Hạn |\\n|---|---|---|\\n| May11 | Máy Test 11 | 2026-11-30 |\\n| AGENT-T01 | Thước cặp | 2026-12-18 |";
    const rendered = md(sample);
    console.log(JSON.stringify({{
        hasWrap: rendered.includes('<div class="tbl-wrap">'),
        hasTable: rendered.includes('<table>'),
        hasThead: rendered.includes('<thead><tr><th>Mã máy</th>'),
        hasMay11Link: rendered.includes('<span class="m-link" data-mid="May11">May11</span>'),
        hasAgentLink: rendered.includes('<span class="m-link" data-mid="AGENT-T01">AGENT-T01</span>')
    }}));
    """
    res = subprocess.run(["node", "-e", js_code], capture_output=True, text=True, check=True)
    out = json.loads(res.stdout.strip())
    assert out["hasWrap"] is True
    assert out["hasTable"] is True
    assert out["hasThead"] is True
    assert out["hasMay11Link"] is True
    assert out["hasAgentLink"] is True


def test_visual_diff_and_autocomplete_integration():
    """Verify visual diff tracking (.modified) and autocomplete (.lk-menu) in CSS and JS (SC2)."""
    content = panel_bundle()
    # Visual diff
    assert ".form-field input.modified" in content
    assert "initMap" in content
    assert "classList.add('modified')" in content
    assert "classList.remove('modified')" in content

    # Fixed dropdown menu
    assert ".lk-menu" in content
    assert "position: fixed" in content or "position:fixed" in content
    assert "getBoundingClientRect" in content
    assert "updateMenuPos" in content


def test_window_controls_and_mobile_drawer_integration():
    """Verify Expand 760px, Reset 'Bắt đầu lại', and Mobile Drawer (SC3)."""
    content = panel_bundle()
    # Window controls
    assert ".panel.expanded" in content
    assert "toggleExpand" in content
    assert "resetChat" in content
    assert "Bắt đầu lại" in content

    # Mobile drawer media query
    assert "@media (max-width: 480px)" in content
    assert "height: 90vh" in content or "height: calc(100vh" in content
    assert "border-radius: 16px 16px 0 0" in content


def test_panel_tsv_export_and_clipboard():
    """Verify tableToTsv TSV output and copyText clipboard helper with HTTP fallback."""
    content = panel_bundle()
    # Static structure: helpers defined, click delegation wired with check-icon feedback
    assert "function tableToTsv" in content
    assert "async function copyText" in content
    assert "navigator.clipboard?.writeText" in content
    assert "execCommand('copy')" in content
    assert "closest('.btn-tbl-copy')" in content
    assert "copyBtn.innerHTML = ICON_CHECK" in content
    assert "copyBtn.innerHTML = ICON_COPY" in content

    functions = panel_functions()

    js_code = f"""
    {functions}
    const mkCell = (t) => ({{ textContent: t }});
    const mkTr = (...cells) => ({{ querySelectorAll: (sel) => (sel === 'td' ? cells.map(mkCell) : []) }});
    const mockTbl = {{
      querySelectorAll: (sel) => {{
        if (sel === 'thead th') return [mkCell('Mã máy'), mkCell('Tên máy')];
        if (sel === 'tbody tr') return [mkTr(' May11 ', 'Máy Test 11'), mkTr('AGENT-T01', 'Thước cặp')];
        return [];
      }}
    }};
    const tsv = tableToTsv(mockTbl);
    console.log(JSON.stringify({{
      headerRow: tsv.split('\\n')[0],
      firstDataRow: tsv.split('\\n')[1],
      lastDataRow: tsv.split('\\n')[2],
      lineCount: tsv.split('\\n').length,
      tabSeparated: tsv.split('\\n').every((line) => line.includes('\\t')),
      copyTextIsFn: typeof copyText === 'function'
    }}));
    """
    res = subprocess.run(["node", "-e", js_code], capture_output=True, text=True, check=True)
    out = json.loads(res.stdout.strip())
    assert out["headerRow"] == "Mã máy\tTên máy"
    assert out["firstDataRow"] == "May11\tMáy Test 11"
    assert out["lastDataRow"] == "AGENT-T01\tThước cặp"
    assert out["lineCount"] == 3
    assert out["tabSeparated"] is True
    assert out["copyTextIsFn"] is True


def test_panel_smart_input_and_streaming():
    """Verify unified smart input container, auto-resizing, and streaming typewriter renderer."""
    content = panel_bundle()
    # 1. Smart input container
    assert ".input-card" in content
    assert ".input-card:focus-within" in content
    assert "autoResize" in content
    assert "Math.min(this.$ta.scrollHeight, 120)" in content

    # 2. Streaming text and blinking cursor
    assert "async streamAnswer" in content
    assert ".cursor" in content
    assert "@keyframes blinkCursor" in content
    assert "words.length" in content

