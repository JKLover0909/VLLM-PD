"""Offline structural and asset tests for the MSM panel bundle (base + subclass)."""
from pathlib import Path
import re

from panel_bundle import BASE_JS, PANEL_JS, panel_bundle, panel_functions

DEMO_HTML = Path(__file__).resolve().parents[2] / "web" / "msm" / "demo.html"


def test_panel_asset_size():
    content = panel_bundle()
    size_bytes = len(content.encode("utf-8"))
    # Ceiling applies to the served bundle (base + MSM subclass); the shared base is
    # amortised across domains, so the old 46,000-byte single-file limit is raised.
    assert size_bytes <= 69000, f"msm panel bundle size {size_bytes} exceeds 69,000 bytes ceiling"
    assert len(PANEL_JS.read_text("utf-8").encode("utf-8")) <= 19000, "MSM subclass must stay small"


def test_panel_no_external_assets():
    content = panel_bundle()
    demo = DEMO_HTML.read_text("utf-8")
    for text in (content, demo):
        assert "googleapis.com" not in text
        assert "cdnjs.cloudflare.com" not in text
        assert "unpkg.com" not in text


def test_panel_no_decorative_emoji():
    content = panel_bundle()
    # Verify no decorative emoji glyphs per constitution and project style
    EMOJI_PATTERN = re.compile(r"[\U0001F300-\U0001F6FF\U0001F900-\U0001F9FF\u26F6\u21BB]")
    assert not EMOJI_PATTERN.search(content)


def test_panel_table_tokenizer_structure():
    content = panel_bundle()
    assert ".tbl-wrap" in content
    assert "<table" in content
    assert ".m-link" in content


def test_panel_window_controls():
    content = panel_bundle()
    assert ".panel.expanded" in content
    assert "min(760px, calc(100vw - 32px))" in content
    assert "toggleExpand" in content
    assert "resetChat" in content
    assert "<svg" in content
    assert "btn-reset" in content
    assert "btn-expand" in content
    assert "btn-close" in content
    assert ".hdr-actions" in content
    assert ".hdr-btn" in content
    assert "ICON_CHAT" in content
    assert "ICON_CLOSE" in content
    assert "ICON_EXPAND" in content
    assert "ICON_COMPRESS" in content
    assert "ICON_RESET" in content
    assert "@media (max-width: 480px)" in content
    assert "border-radius: 16px 16px 0 0" in content


def test_panel_autocomplete_and_diff():
    content = panel_bundle()
    assert ".modified" in content
    assert ".lk-menu" in content
    assert "position: fixed" in content or "position:fixed" in content
    assert "getBoundingClientRect" in content


def test_panel_table_tokenizer_variations():
    import subprocess
    import json

    functions = panel_functions()

    cases = [
        # 1. Standard table
        "| Col 1 | Col 2 |\n|---|---|\n| Val 1 | Val 2 |",
        # 2. Alignment delimiter
        "| A | B | C |\n|:---|:---:|---:|\n| 1 | 2 | 3 |",
        # 3. Escaped pipe
        "| Escaped \\| pipe | Next |\n|---|---|\n| data \\| 1 | data 2 |",
        # 4. Unpadded table
        "Col 1 | Col 2\n---|---\nVal 1 | Val 2",
        # 5. Non-table block with pipe
        "Option A | Option B without delimiter",
        # 6. Machine linkification
        "May11 and AGENT-007 and MSAP Model and TEST1 and Test2",
        # 7. Code tags not linkified
        "`May11` in code and May11 outside",
        # 8. Guard against infinite loop
        "Line 1\n\n| H1 | H2 |\n|---|---|\n| D1 | D2 |\n\nLine 2",
    ]

    node_script = f"""
{functions}
const cases = {json.dumps(cases)};
console.log(JSON.stringify(cases.map(c => md(c))));
"""
    res = subprocess.run(["node"], input=node_script, capture_output=True, text=True, check=True)
    results = json.loads(res.stdout)

    # 1. Standard table contains .tbl-wrap with copy button, <table>, <thead>, <th>, <tbody>, <td>
    assert '<div class="tbl-wrap"><div class="tbl-bar"><span class="tbl-lbl">Dữ liệu bảng</span><button class="btn-tbl-copy" title="Sao chép bảng (Excel/TSV)" aria-label="Sao chép"><svg' in results[0]
    assert '</button></div><div class="tbl-body"><table><thead><tr><th>Col 1</th><th>Col 2</th></tr></thead><tbody><tr><td>Val 1</td><td>Val 2</td></tr></tbody></table></div></div>' in results[0]
    # 2. Alignment delimiter
    assert "<th>A</th><th>B</th><th>C</th>" in results[1]
    assert "<td>1</td><td>2</td><td>3</td>" in results[1]
    # 3. Escaped pipe preserved without splitting
    assert "<th>Escaped | pipe</th>" in results[2]
    assert "<td>data | 1</td>" in results[2]
    # 4. Unpadded table
    assert '<div class="tbl-wrap"><div class="tbl-bar"><span class="tbl-lbl">Dữ liệu bảng</span><button class="btn-tbl-copy"' in results[3]
    assert '</button></div><div class="tbl-body"><table>' in results[3]
    assert "<th>Col 1</th><th>Col 2</th>" in results[3]
    # 5. Non-table line remains paragraph
    assert '<div class="tbl-wrap">' not in results[4]
    assert "<p>Option A | Option B without delimiter</p>" in results[4]
    # 6. Machine linkification
    assert '<span class="m-link" data-mid="May11">May11</span>' in results[5]
    assert '<span class="m-link" data-mid="AGENT-007">AGENT-007</span>' in results[5]
    assert '<span class="m-link" data-mid="MSAP Model">MSAP Model</span>' in results[5]
    assert '<span class="m-link" data-mid="TEST1">TEST1</span>' in results[5]
    assert '<span class="m-link" data-mid="Test2">Test2</span>' in results[5]
    # 7. Code tags not linkified
    assert "<code>May11</code> in code and <span class=\"m-link\" data-mid=\"May11\">May11</span> outside" in results[6]
    # 8. Infinite loop guard / mixed content
    assert "<p>Line 1</p>" in results[7]
    assert '<div class="tbl-wrap"><div class="tbl-bar"><span class="tbl-lbl">Dữ liệu bảng</span><button class="btn-tbl-copy"' in results[7]
    assert '</button></div><div class="tbl-body"><table>' in results[7]
    assert "<p>Line 2</p>" in results[7]


def test_panel_window_controls_behavior():
    import subprocess
    import json

    content = panel_bundle()
    node_script = f"""
const code = {json.dumps(content)};
global.window = {{
  MSM_AGENT_API: "http://localhost:8700/agent",
  addEventListener: () => {{}},
  dispatchEvent: () => {{}}
}};
global.document = {{
  cookie: "token=valid_test_token",
  body: {{ appendChild: () => {{}} }},
  querySelector: () => null,
  createElement: (tag) => ({{
    className: "",
    innerHTML: "",
    appendChild: () => {{}},
    classList: {{ add: () => {{}}, remove: () => {{}} }}
  }})
}};
global.location = {{ pathname: "/", search: "" }};
global.sessionStorage = {{ getItem: () => "valid_test_token", setItem: () => {{}}, removeItem: () => {{}} }};
global.CustomEvent = class {{ constructor(name, detail) {{ this.name = name; this.detail = detail; }} }};
global.HTMLElement = class {{
  attachShadow() {{ return {{}}; }}
}};
global.customElements = {{ get: () => null, define: (name, cls) => {{ global[cls.name] = cls; }} }};

(0, eval)(code.replace(/import\\.meta\\.url/g, '"http://localhost/panel.js"'));

const p = new global.MsmAgentPanel();
const classListSet = new Set();
const panelEl = {{
  classList: {{
    toggle: (c, val) => {{
      if (val === undefined) {{
        if (classListSet.has(c)) {{ classListSet.delete(c); return false; }}
        else {{ classListSet.add(c); return true; }}
      }}
      if (val) classListSet.add(c); else classListSet.delete(c);
      return val;
    }},
    contains: (c) => classListSet.has(c)
  }},
  addEventListener: () => {{}}
}};
const btnExpand = {{ innerHTML: "", title: "", setAttribute: (k, v) => {{ btnExpand[k] = v; }} }};
const fab = {{ classList: {{ toggle: (c, v) => {{ fab.open = v; }} }} }};
const fabIcon = {{ innerHTML: "" }};
const added = [];
const log = {{ innerHTML: "", childElementCount: 0, appendChild: (el) => added.push(el), querySelector: () => null }};

p.shadowRoot = {{
  innerHTML: "",
  querySelector: (s) => {{
    if (s === ".panel") return panelEl;
    if (s === ".btn-expand") return btnExpand;
    if (s === ".fab") return fab;
    if (s === ".fab-icon") return fabIcon;
    if (s === ".log") return log;
    if (s === "textarea") return {{ focus: () => {{}} }};
    if (s === ".ctx") return {{ textContent: "" }};
    if (s === ".chips") return {{ innerHTML: "", querySelectorAll: () => [] }};
    return {{ onclick: () => {{}}, addEventListener: () => {{}} }};
  }}
}};
p.$panel = panelEl;
p.$log = log;
p.$ta = {{ focus: () => {{}} }};

// 1. toggleExpand expands and compresses
p.toggleExpand();
const exp1 = panelEl.classList.contains("expanded") && btnExpand.title === "Thu gọn" && btnExpand.innerHTML.includes("polyline");
p.toggleExpand();
const exp2 = !panelEl.classList.contains("expanded") && btnExpand.title === "Mở rộng" && btnExpand.innerHTML.includes("polyline");

// 2. toggle open/close
p.toggle(true);
const open1 = fab.open && fabIcon.innerHTML.includes("<line");
p.toggle(false);
const open2 = !fab.open && fabIcon.innerHTML.includes("<path");

// 3. resetChat
p.resetChat();
const resetOk = log.innerHTML === "" && added.length > 0;

console.log(JSON.stringify({{ exp1, exp2, open1, open2, resetOk }}));
"""
    res = subprocess.run(["node"], input=node_script, capture_output=True, text=True, check=True)
    report = json.loads(res.stdout)
    assert report["exp1"] is True
    assert report["exp2"] is True
    assert report["open1"] is True
    assert report["open2"] is True
    assert report["resetOk"] is True


def test_panel_autocomplete_and_diff_behavior():
    import subprocess
    import json

    content = panel_bundle()
    node_script = f"""
const content = {json.dumps(content)};

global.window = {{
  MSM_AGENT_API: "http://localhost:8700/agent",
  addEventListener: (name, fn, cap) => {{
    global.window.listeners = global.window.listeners || {{}};
    global.window.listeners[name] = global.window.listeners[name] || [];
    global.window.listeners[name].push({{ fn, cap }});
  }},
  removeEventListener: (name, fn, cap) => {{
    if (global.window.listeners && global.window.listeners[name]) {{
      global.window.listeners[name] = global.window.listeners[name].filter(x => x.fn !== fn);
    }}
  }},
  dispatchEvent: () => {{}}
}};

function createEl(tag) {{
  const listeners = {{}};
  const classes = new Set();
  const el = {{
    tagName: tag.toUpperCase(),
    className: "",
    style: {{}},
    attributes: {{}},
    children: [],
    get classList() {{
      return {{
        add: (c) => classes.add(c),
        remove: (c) => classes.delete(c),
        contains: (c) => classes.has(c),
        toggle: (c, v) => (v ? classes.add(c) : classes.delete(c))
      }};
    }},
    setAttribute: (k, v) => {{ el.attributes[k] = v; }},
    getAttribute: (k) => el.attributes[k] || (k === "name" ? el.name : null),
    addEventListener: (type, fn, cap) => {{
      listeners[type] = listeners[type] || [];
      listeners[type].push({{ fn, cap }});
    }},
    removeEventListener: (type, fn) => {{
      if (listeners[type]) listeners[type] = listeners[type].filter(x => x.fn !== fn);
    }},
    dispatchEvent: (evt) => {{
      (listeners[evt.type || evt.name] || []).forEach(x => x.fn(evt));
    }},
    getBoundingClientRect: () => ({{ top: 100, bottom: 130, left: 50, right: 250, width: 200, height: 30 }}),
    remove: () => {{
      if (el.parent && el.parent.children) {{
        el.parent.children = el.parent.children.filter(c => c !== el);
      }}
    }},
    appendChild: (c) => {{
      c.parent = el;
      el.children.push(c);
      return c;
    }},
    contains: (target) => {{
      if (target === el) return true;
      return el.children.some(c => c.contains ? c.contains(target) : c === target);
    }},
    querySelector: (sel) => {{
      if (sel === ".lk-menu") return el.children.find(c => c.className === "lk-menu") || null;
      if (sel.startsWith("input[name=")) {{
        const name = sel.match(/name="([^"]+)"/)[1];
        return (el.inputs || []).find(i => i.name === name);
      }}
      if (sel === ".submit-btn") return el.submitBtn;
      if (sel === ".cancel-btn") return el.cancelBtn;
      return null;
    }},
    querySelectorAll: (sel) => {{
      if (sel === "input, select") return el.inputs || [];
      if (sel === ".form-err") return [];
      return [];
    }}
  }};
  return el;
}}

let lastDiv = null;
global.document = {{
  cookie: "token=valid_test_token",
  body: {{ appendChild: () => {{}} }},
  querySelector: () => null,
  createElement: (tag) => {{
    const el = createEl(tag);
    if (tag === "div") {{
      const inpDept = createEl("input");
      inpDept.name = "department_id";
      inpDept.value = "HR";
      inpDept.type = "text";
      const inpStatus = createEl("select");
      inpStatus.name = "status";
      inpStatus.value = "A";
      el.inputs = [inpDept, inpStatus];
      el.submitBtn = createEl("button");
      el.cancelBtn = createEl("button");
      lastDiv = el;
    }}
    return el;
  }}
}};
global.location = {{ pathname: "/", search: "" }};
global.sessionStorage = {{ getItem: () => "valid_test_token", setItem: () => {{}}, removeItem: () => {{}} }};
global.CustomEvent = class {{ constructor(name, detail) {{ this.name = name; this.detail = detail; }} }};
global.HTMLElement = class {{ attachShadow() {{ return {{}}; }} }};
global.customElements = {{ get: () => null, define: (name, cls) => {{ global[cls.name] = cls; }} }};

(0, eval)(content.replace(/import\\.meta\\.url/g, '"http://localhost/panel.js"'));

async function run() {{
  const p = new global.MsmAgentPanel();
  const shadowRoot = {{
    children: [],
    appendChild: (c) => {{ c.parent = shadowRoot; shadowRoot.children.push(c); return c; }},
    querySelector: (s) => {{
      if (s === ".lk-menu") return shadowRoot.children.find(c => c.className === "lk-menu") || null;
      return null;
    }}
  }};
  p.shadowRoot = shadowRoot;
  const panelEl = createEl("div");
  p.$panel = panelEl;
  p.$log = {{ appendChild: () => {{}}, scrollTop: 0, scrollHeight: 100 }};
  p.api = async (path, body) => {{
    if (path === "/lookup") return [{{ value: "IT", label: "IT Dept" }}];
    return {{}};
  }};

  p.form({{
    title: "Test Form",
    initial: {{ department_id: "HR", status: "A" }},
    fields: [
      {{ name: "department_id", label: "Department", source: "departments" }},
      {{ name: "status", label: "Status", type: "select", options: ["A", "B"] }}
    ]
  }});

  const inp = lastDiv.inputs[0];
  const hasModInitial = inp.classList.contains("modified");
  inp.value = "IT";
  inp.dispatchEvent({{ type: "input" }});
  const hasModChanged = inp.classList.contains("modified");
  inp.value = "HR";
  inp.dispatchEvent({{ type: "input" }});
  const hasModReset = inp.classList.contains("modified");

  // Autocomplete debounce:
  inp.value = "I";
  inp.dispatchEvent({{ type: "input" }});
  await new Promise(r => setTimeout(r, 300));

  const menu = p.shadowRoot.querySelector(".lk-menu");
  const menuOpened = menu !== null;
  const menuPosTop = menu ? menu.style.top : "";
  const menuPosLeft = menu ? menu.style.left : "";
  const menuPosWidth = menu ? menu.style.width : "";

  // Click item:
  const itemEl = menu ? menu.children[0] : null;
  if (itemEl && itemEl.onclick) itemEl.onclick({{ stopPropagation: () => {{}} }});
  const inpValAfterClick = inp.value;
  const modAfterClick = inp.classList.contains("modified");
  const menuClosedAfterClick = p.shadowRoot.querySelector(".lk-menu") === null;

  // Re-open and test Escape key:
  inp.value = "X";
  inp.dispatchEvent({{ type: "input" }});
  await new Promise(r => setTimeout(r, 300));
  const menuReopened = p.shadowRoot.querySelector(".lk-menu") !== null;
  inp.dispatchEvent({{ type: "keydown", key: "Escape" }});
  const menuClosedOnEsc = p.shadowRoot.querySelector(".lk-menu") === null;

  // Re-open and test scroll:
  inp.value = "Y";
  inp.dispatchEvent({{ type: "input" }});
  await new Promise(r => setTimeout(r, 300));
  panelEl.dispatchEvent({{ type: "scroll" }});
  const menuClosedOnScroll = p.shadowRoot.querySelector(".lk-menu") === null;

  // Re-open and test outside click:
  inp.value = "Z";
  inp.dispatchEvent({{ type: "input" }});
  await new Promise(r => setTimeout(r, 300));
  const winClickListeners = (global.window.listeners && global.window.listeners["click"]) || [];
  winClickListeners.forEach(l => l.fn({{ target: createEl("div"), composedPath: () => [] }}));
  const menuClosedOnOutsideClick = p.shadowRoot.querySelector(".lk-menu") === null;

  console.log(JSON.stringify({{
    hasModInitial,
    hasModChanged,
    hasModReset,
    menuOpened,
    menuPosTop,
    menuPosLeft,
    menuPosWidth,
    inpValAfterClick,
    modAfterClick,
    menuClosedAfterClick,
    menuReopened,
    menuClosedOnEsc,
    menuClosedOnScroll,
    menuClosedOnOutsideClick
  }}));
}}
run();
"""
    res = subprocess.run(["node"], input=node_script, capture_output=True, text=True, check=True)
    report = json.loads(res.stdout)
    assert report["hasModInitial"] is False
    assert report["hasModChanged"] is True
    assert report["hasModReset"] is False
    assert report["menuOpened"] is True
    assert report["menuPosTop"] == "132px"
    assert report["menuPosLeft"] == "50px"
    assert report["menuPosWidth"] == "200px"
    assert report["inpValAfterClick"] == "IT"
    assert report["modAfterClick"] == "true" or report["modAfterClick"] is True
    assert report["menuClosedAfterClick"] is True
    assert report["menuReopened"] is True
    assert report["menuClosedOnEsc"] is True
    assert report["menuClosedOnScroll"] is True
    assert report["menuClosedOnOutsideClick"] is True


def test_panel_input_bar_icons():
    """Input bar iconification: SVG icons, no plain-text labels, .btn-send with disabled state."""
    content = panel_bundle()
    # SVG icon constants exist
    assert "ICON_ATTACH" in content
    assert "ICON_SEND" in content
    assert "ICON_COPY" in content
    assert "ICON_CHECK" in content
    # Icons referenced in the form markup (template interpolation, not plain text)
    assert "${ICON_ATTACH}" in content
    assert "${ICON_SEND}" in content
    assert "${ICON_COPY}" in content
    # No plain text "Đính kèm"/"Gửi" labels left in the input bar markup
    assert ">Đính kèm<" not in content
    assert ">Gửi<" not in content
    # Iconified submit button with state management in send() (or morphs to stop button)
    assert "btn-send" in content
    assert "btnSend.innerHTML = ICON_STOP" in content or "btnSend.disabled = true" in content
    assert "btnSend.disabled = " in content
    # Table copy button CSS
    assert ".btn-tbl-copy" in content



def test_panel_pills_and_steps_behavior():
    import subprocess
    import json

    content = panel_bundle()
    node_script = f"""
const code = {json.dumps(content)};
global.window = {{
  MSM_AGENT_API: "http://localhost:8700/agent",
  addEventListener: () => {{}},
  dispatchEvent: () => {{}}
}};
const created = [];
global.document = {{
  cookie: "token=valid_test_token",
  body: {{ appendChild: () => {{}} }},
  querySelector: () => null,
  createElement: (tag) => {{ const el = {{ tag, className: "", innerHTML: "", appendChild: () => {{}} }}; created.push(el); return el; }}
}};
global.location = {{ pathname: "/", search: "" }};
global.sessionStorage = {{ getItem: () => "valid_test_token", setItem: () => {{}}, removeItem: () => {{}} }};
global.CustomEvent = class {{ constructor(name, detail) {{ this.name = name; this.detail = detail; }} }};
global.HTMLElement = class {{ attachShadow() {{ return {{}}; }} }};
global.customElements = {{ get: () => null, define: (name, cls) => {{ global[cls.name] = cls; }} }};

(0, eval)(code.replace(/import\\.meta\\.url/g, '"http://localhost/panel.js"'));

const p = new global.MsmAgentPanel();
const appended = [];
p.$log = {{ appendChild: (el) => appended.push(el), scrollTop: 0, scrollHeight: 0 }};

// 1. renderSteps builds <details class="steps"> with summary + list items
p.renderSteps(["Xem chi tiết thiết bị May11", "Tổng hợp số liệu tình trạng thiết bị hôm nay"]);
const stepsEl = appended[0];
const stepsOk = stepsEl && stepsEl.tag === "details" && stepsEl.className === "steps"
  && stepsEl.innerHTML.includes('<summary class="steps-sum">[Chi tiết xử lý]</summary>')
  && stepsEl.innerHTML.includes("<li>Xem chi tiết thiết bị May11</li>");

// 2. renderPills builds .pills with type="button"; click dispatches to send with data-p
p.renderPills(["Lịch sử hiệu chuẩn May11", "Kế hoạch hiệu chuẩn May11"]);
const pillsEl = appended[1];
let sent = null;
p.send = (t) => {{ sent = t; }};
const btn = {{ dataset: {{ p: "Lịch sử hiệu chuẩn May11" }}, closest: (s) => (s === ".pill" ? btn : null) }};
pillsEl.onclick({{ target: btn }});
const pillsOk = pillsEl && pillsEl.className === "pills"
  && pillsEl.innerHTML.includes('type="button" class="pill"')
  && sent === "Lịch sử hiệu chuẩn May11";

console.log(JSON.stringify({{ stepsOk, pillsOk }}));
"""
    res = subprocess.run(["node"], input=node_script, capture_output=True, text=True, check=True)
    report = json.loads(res.stdout)
    assert report["stepsOk"] is True
    assert report["pillsOk"] is True


def test_panel_session_id_behavior():
    """Per-page-load sessionId, injected into api()/uploadFiles(), rotated after /reset."""
    import subprocess
    import json

    content = panel_bundle()
    node_script = f"""
const content = {json.dumps(content)};
global.window = {{
  MSM_AGENT_API: "http://localhost:8700/agent",
  addEventListener: () => {{}},
  dispatchEvent: () => {{}}
}};
global.document = {{
  cookie: "token=valid_test_token",
  body: {{ appendChild: () => {{}} }},
  querySelector: () => null,
  createElement: () => ({{
    className: "",
    innerHTML: "",
    appendChild: () => {{}},
    classList: {{ add: () => {{}}, remove: () => {{}} }}
  }})
}};
global.location = {{ pathname: "/", search: "" }};
global.sessionStorage = {{ getItem: () => "valid_test_token", setItem: () => {{}}, removeItem: () => {{}} }};
global.CustomEvent = class {{ constructor(name, detail) {{ this.name = name; this.detail = detail; }} }};
global.HTMLElement = class {{ attachShadow() {{ return {{}}; }} }};
global.customElements = {{ get: () => null, define: (name, cls) => {{ global[cls.name] = cls; }} }};
const fetched = [];
global.fetch = async (url, opts) => {{ fetched.push({{ url, opts }}); return {{ status: 200, ok: true, json: async () => ({{}}) }}; }};
const fdInstances = [];
global.FormData = class {{ constructor() {{ this.pairs = []; fdInstances.push(this); }} append(k, v) {{ this.pairs.push([k, v]); }} }};

(0, eval)(content.replace(/import\\.meta\\.url/g, '"http://localhost/panel.js"'));

async function run() {{
  const p1 = new global.MsmAgentPanel();
  const p2 = new global.MsmAgentPanel();
  const distinct = p1.sessionId !== p2.sessionId;
  const shapeOk = /^[0-9a-f]{{12}}$/.test(p1.sessionId);

  p1.$log = {{ innerHTML: "", childElementCount: 0, appendChild: () => {{}}, querySelector: () => null, scrollTop: 0, scrollHeight: 0 }};
  p1.shadowRoot = {{ querySelector: () => null }};
  p1.$ta = {{ value: "", focus: () => {{}} }};

  await p1.api('/chat', {{ message: 'hi' }});
  const apiBody = JSON.parse(fetched[0].opts.body);
  const apiOk = apiBody.session_id === p1.sessionId && apiBody.message === 'hi';

  await p1.uploadFiles([{{ name: 'a.txt' }}]);
  const pairs = fdInstances[0] ? fdInstances[0].pairs : [];
  const uploadOk = pairs.some(([k, v]) => k === 'file' && v.name === 'a.txt')
    && pairs.some(([k, v]) => k === 'session_id' && v === p1.sessionId);

  const calls = [];
  p1.api = async (path, body) => {{ calls.push({{ path, body, sid: p1.sessionId }}); return {{}}; }};
  const before = p1.sessionId;
  p1.resetChat();
  const resetOk = calls.length === 1 && calls[0].path === '/reset'
    && calls[0].sid === before && p1.sessionId !== before;

  console.log(JSON.stringify({{ distinct, shapeOk, apiOk, uploadOk, resetOk }}));
}}
run();
"""
    res = subprocess.run(["node"], input=node_script, capture_output=True, text=True, check=True)
    report = json.loads(res.stdout)
    assert report["distinct"] is True
    assert report["shapeOk"] is True
    assert report["apiOk"] is True
    assert report["uploadOk"] is True
    assert report["resetOk"] is True
