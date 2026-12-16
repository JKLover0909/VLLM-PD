"""Wave A widget behavior: navigateToUrl validation, ui_action handlers, markers.

Each test loads the served bundle (base + MSM subclass) in a Node sandbox with a
small fake DOM, same subprocess style as test_panel_assets.py.
"""
import json
import subprocess

from panel_bundle import panel_bundle

FAKE_DOM = r"""
// --- fake DOM --------------------------------------------------------------
const state = { reload: 0, assign: 0, back: 0, created: [] };

function makeEl(tag) {
  const el = {
    tag,
    className: '',
    innerHTML: '',
    textContent: '',
    value: '',
    style: {},
    dataset: {},
    children: [],
    parent: null,
    classList: {
      add(c) {
        const parts = String(el.className || '').split(/\s+/).filter(Boolean);
        if (!parts.includes(c)) parts.push(c);
        el.className = parts.join(' ');
      },
      remove(c) {
        el.className = String(el.className || '').split(/\s+/).filter((x) => x && x !== c).join(' ');
      },
      contains(c) { return String(el.className || '').split(/\s+/).includes(c); },
      toggle(c, on) {
        const has = el.classList.contains(c);
        if (on === undefined ? !has : on) el.classList.add(c);
        else el.classList.remove(c);
      },
    },
    appendChild(child) { child.parent = el; el.children.push(child); return child; },
    append(child) { return el.appendChild(child); },
    remove() {
      if (el.parent) {
        const i = el.parent.children.indexOf(el);
        if (i >= 0) el.parent.children.splice(i, 1);
        el.parent = null;
      }
    },
    click() { if (el.onclick) el.onclick({ target: el, preventDefault() {}, stopPropagation() {} }); },
    querySelector(sel) {
      const want = sel && sel[0] === '.' ? sel.slice(1) : null;
      if (!want) return null;
      const scan = (node) => {
        for (const ch of node.children) {
          if (String(ch.className || '').split(/\s+/).includes(want)) return ch;
          const found = scan(ch);
          if (found) return found;
        }
        return null;
      };
      return scan(el);
    },
    querySelectorAll() { return []; },
    insertAdjacentElement() {},
    focus() {},
    scrollIntoView() {},
    getBoundingClientRect() { return { top: 0, left: 0, bottom: 0, width: 0 }; },
    addEventListener() {},
    removeEventListener() {},
    dispatchEvent() {},
  };
  Object.defineProperty(el, 'childElementCount', { get() { return el.children.length; } });
  return el;
}

const log = makeEl('div');

global.window = {
  MSM_AGENT_API: 'http://localhost:8700/agent',
  addEventListener: () => {},
  removeEventListener: () => {},
  dispatchEvent: () => {},
};
global.document = {
  body: makeEl('body'),
  documentElement: { lang: '' },
  querySelector: () => null,
  createElement: (tag) => { const el = makeEl(tag); state.created.push(el); return el; },
};
let __cookie_jar = Object.create(null);
Object.defineProperty(global.document, 'cookie', {
  configurable: true,
  get() { return Object.keys(__cookie_jar).map((k) => k + '=' + __cookie_jar[k]).join('; '); },
  set(v) { const m = String(v).match(/^([^=]+)=([^;]*)/); if (m) __cookie_jar[m[1]] = m[2]; },
});
global.location = {
  pathname: '/a',
  search: '?x=1',
  href: 'http://localhost/a?x=1',
  origin: 'http://localhost',
  reload: () => { state.reload += 1; },
  assign: () => { state.assign += 1; },
};
global.history = { back: () => { state.back += 1; } };
const __ss = Object.create(null);
__ss['msm_agent_token'] = 't';
global.sessionStorage = {
  getItem: (k) => (k in __ss ? __ss[k] : null),
  setItem: (k, v) => { __ss[k] = String(v); },
  removeItem: (k) => { delete __ss[k]; },
};
global.CustomEvent = class { constructor(name, detail) { this.name = name; this.detail = detail; } };
global.HTMLElement = class {
  attachShadow() {
    this.shadowRoot = { querySelector: () => null, appendChild() {}, querySelectorAll: () => [] };
    return this.shadowRoot;
  }
};
global.customElements = { get: () => null, define: (name, cls) => { global[cls.name] = cls; } };
"""


def _run(body, prelude=""):
    bundle = json.dumps(panel_bundle())
    script = (
        FAKE_DOM
        + "\n" + prelude + "\n"
        + f"(0, eval)({bundle}.replace(/import\\.meta\\.url/g, '\"http://localhost/panel.js\"'));\n"
        + body
    )
    proc = subprocess.run(["node"], input=script, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def _new_panel():
    return """
const p = new global.MsmAgentPanel();
p.$log = log;
"""

def _new_panel_stub():
    return """
const els = {};
function elFor(s) {
  if (!els[s]) els[s] = {
    innerHTML: '', textContent: '', value: '', title: '', style: {},
    classList: { add() {}, remove() {}, toggle() {}, contains() { return false; } },
    querySelector: () => null, querySelectorAll: () => [],
    addEventListener() {}, setAttribute() {}, appendChild() {}, focus() {},
  };
  return els[s];
}
const p = new global.MsmAgentPanel();
p.shadowRoot = { innerHTML: '', querySelector: elFor, querySelectorAll: () => [] };
p.connectedCallback();
"""


def test_navigate_to_url_same_url_is_noop():
    out = _run("""
navigateToUrl('/a?x=1');
console.log(JSON.stringify({
  anchors: state.created.filter((e) => e.tag === 'a').length,
  assign: state.assign,
}));
""")
    assert out["anchors"] == 0
    assert out["assign"] == 0


def test_navigate_to_url_query_only_uses_anchor():
    out = _run("""
navigateToUrl('/a?x=2');
const anchors = state.created.filter((e) => e.tag === 'a');
console.log(JSON.stringify({
  count: anchors.length,
  href: anchors.length ? anchors[0].href : null,
  assign: state.assign,
}));
""")
    assert out["count"] == 1
    assert out["href"] == "/a?x=2"
    assert out["assign"] == 0


def test_navigate_to_url_rejects_bad_urls():
    out = _run("""
for (const bad of ['javascript:alert(1)', '//evil.com/x', 'https://evil.com/x']) navigateToUrl(bad);
console.log(JSON.stringify({
  anchors: state.created.filter((e) => e.tag === 'a').length,
  assign: state.assign,
}));
""")
    assert out["anchors"] == 0
    assert out["assign"] == 0


def test_cross_origin_nav_opt_in_keeps_javascript_blocked():
    out = _run("""
allowCrossOriginNav();
navigateToUrl('http://192.86.0.226:1122/ABNORMAL/X?formid=1');
navigateToUrl('javascript:alert(1)');
const anchors = state.created.filter((e) => e.tag === 'a');
console.log(JSON.stringify({ count: anchors.length, href: anchors[0] && anchors[0].href }));
""")
    assert out["count"] == 1
    assert out["href"] == "http://192.86.0.226:1122/ABNORMAL/X?formid=1"

def test_language_action_sets_cookies_and_reloads():
    out = _run(_new_panel() + """
p.runUiAction({ type: 'language', lang: 'zh-Hans' });
const good = { jar: Object.assign({}, __cookie_jar), reload: state.reload };
__cookie_jar = Object.create(null);
state.reload = 0;
p.runUiAction({ type: 'language', lang: 'de' });
console.log(JSON.stringify({ good, bad: { jar: Object.assign({}, __cookie_jar), reload: state.reload } }));
""")
    assert out["good"]["jar"] == {"locale": "zh-Hans", "lang": "ch"}
    assert out["good"]["reload"] == 1
    assert out["bad"]["jar"] == {}
    assert out["bad"]["reload"] == 0


def test_language_cookie_readback_failure_shows_note():
    out = _run(
        _new_panel()
        + """
p.runUiAction({ type: 'language', lang: 'en' });
const sys = log.children.filter((el) => String(el.className).includes('sys'));
console.log(JSON.stringify({
  reload: state.reload,
  note: sys.length ? sys[sys.length - 1].innerHTML : '',
}));
""",
        prelude="""
Object.defineProperty(global.document, 'cookie', { configurable: true, get: () => '', set: () => {} });
""",
    )
    assert out["reload"] == 0
    assert "biểu tượng quả địa cầu" in out["note"]


def test_history_action_back_and_reload():
    out = _run(_new_panel() + """
p.runUiAction({ type: 'history', op: 'back' });
const afterBack = state.back;
p.runUiAction({ type: 'history', op: 'reload' });
const afterReload = state.reload;
p.runUiAction({ type: 'history', op: 'forward' });
p.runUiAction({ type: 'history', op: 'nope' });
console.log(JSON.stringify({ afterBack, afterReload, back: state.back, reload: state.reload }));
""")
    assert out["afterBack"] == 1
    assert out["afterReload"] == 1
    assert out["back"] == 1
    assert out["reload"] == 1


def test_confirm_card_when_unresolved_pending_card():
    out = _run(_new_panel() + """
function addPending() {
  const el = makeEl('div');
  el.classList.add('pending-open');
  log.appendChild(el);
}
addPending();
p.runUiAction({ type: 'history', op: 'reload' });
const blocked = state.reload;
const card = log.children[log.children.length - 1];
const row = card.children[0];
row.children[0].click();   // Xác nhận
const afterConfirm = state.reload;
addPending();
p.runUiAction({ type: 'history', op: 'reload' });
const card2 = log.children[log.children.length - 1];
card2.children[0].children[1].click();   // Huỷ
console.log(JSON.stringify({
  blocked,
  afterConfirm,
  afterCancel: state.reload,
  cardClass: card.className,
  okText: row.children[0].textContent,
  noText: row.children[1].textContent,
}));
""")
    assert out["blocked"] == 0
    assert out["afterConfirm"] == 1
    assert out["afterCancel"] == 1
    assert out["cardClass"] == "card"
    assert out["okText"] == "Xác nhận"
    assert out["noText"] == "Huỷ"


def test_unknown_ui_action_type_ignored():
    out = _run(_new_panel() + """
p.runUiAction({ type: 'bogus', lang: 'en' });
p.runUiAction({ type: 'language' });
p.runUiAction(null);
console.log(JSON.stringify({
  reload: state.reload,
  back: state.back,
  children: log.children.length,
}));
""")
    assert out["reload"] == 0
    assert out["back"] == 0
    assert out["children"] == 0


def test_post_reload_note_on_mismatch():
    out = _run(
        _new_panel()
        + """
p.$panel = makeEl('section');
p.$ta = { focus() {} };
sessionStorage.setItem('msm_lang_pending', JSON.stringify({ lang: 'ja', ts: Date.now() }));
p.toggle(true);
const first = log.children[0];
const sys = log.children.filter((el) => String(el.className).includes('sys'));
console.log(JSON.stringify({
  greeting: first ? first.className : '',
  note: sys.length ? sys[sys.length - 1].innerHTML : '',
  pending: sessionStorage.getItem('msm_lang_pending'),
}));
""",
        prelude="__cookie_jar = Object.create(null);",
    )
    assert out["greeting"] == "m a"
    assert "biểu tượng quả địa cầu" in out["note"]
    assert out["pending"] is None


def test_stale_pending_key_ignored():
    out = _run(
        _new_panel()
        + """
p.$panel = makeEl('section');
p.$ta = { focus() {} };
sessionStorage.setItem('msm_lang_pending', JSON.stringify({ lang: 'ja', ts: Date.now() - 601000 }));
p.toggle(true);
const sys = log.children.filter((el) => String(el.className).includes('sys'));
console.log(JSON.stringify({
  sysCount: sys.length,
  pending: sessionStorage.getItem('msm_lang_pending'),
}));
""",
        prelude="__cookie_jar = Object.create(null);",
    )
    assert out["sysCount"] == 0
    assert out["pending"] is None


def test_card_and_form_clear_pending_marker():
    out = _run("""
const el = makeEl('div');
markPending(el);
const added = el.classList.contains('pending-open');
clearPending(el);
console.log(JSON.stringify({ added, removed: !el.classList.contains('pending-open') }));
""")
    assert out["added"] is True
    assert out["removed"] is True


def test_pending_marker_points_wired():
    content = panel_bundle()
    # response hook dispatches ui_action before nav; base default is a no-op
    assert "if (d.ui_action) this.runUiAction(d.ui_action);" in content
    assert "runUiAction(_a) {}" in content
    # card() and form() create the marker; confirm, cancel and submit clear it
    assert content.count("markPending(div)") == 2
    assert content.count("clearPending(div)") >= 4

CTX_PRELUDE = r"""
const __ls = {};
window.addEventListener = (n, f) => { (__ls[n] = __ls[n] || []).push(f); };
window.dispatchEvent = (ev) => { (__ls[ev.name] || []).forEach((f) => f(ev)); return true; };
const __detail = { pathname: '/app/msm/msm-machine-detail',
  search: '?route-data=' + encodeURIComponent(JSON.stringify({ machineData: { machineId: 'Checkmay)2611' } })) };
global.location = { ...__detail, href: 'http://localhost/app/msm/msm-machine-detail', origin: 'http://localhost' };
global.history = {
  back: () => { state.back += 1; },
  pushState: (s, t, url) => {
    const i = url.indexOf('?');
    global.location.pathname = i < 0 ? url : url.slice(0, i);
    global.location.search = i < 0 ? '' : url.slice(i);
  },
  replaceState: () => {},
};
"""

def test_history_pushstate_refreshes_context_and_send_rechecks_it():
    out = _run(_new_panel_stub() + """
p.refreshContext();
const detail = { ctx: els['.ctx'].textContent, ph: els['textarea'].placeholder, mid: p.ctx.machineId };
history.pushState({}, '', '/app/msm/msm-machine-list');
const list = { ctx: els['.ctx'].textContent, ph: els['textarea'].placeholder,
  mid: p.ctx.machineId, hooked: !!history.__agentCtxHooked };
global.location = { pathname: '/app/msm/msm-machine-detail',
  search: '?route-data=' + encodeURIComponent(JSON.stringify({ machineData: { machineId: 'Checkmay)2611' } })) };
let sent = null;
p.api = async (path, body) => { sent = body; throw new Error('stop'); };
p.onChatError = () => {};
(async () => {
  await p.send('xin chào');
  console.log(JSON.stringify({ detail, list, sent: { machine_id: sent.machine_id, page: sent.page },
    ctxNow: p.ctx.machineId }));
})();
""", prelude=CTX_PRELUDE)
    assert out["detail"] == {"ctx": "• Checkmay)2611",
                             "ph": "Hỏi về Checkmay)2611 hoặc ra lệnh…", "mid": "Checkmay)2611"}
    assert out["list"] == {"ctx": "", "ph": "Nhập câu hỏi hoặc ra lệnh…", "mid": None, "hooked": True}
    assert out["sent"] == {"machine_id": "Checkmay)2611", "page": "msm-machine-detail"}
    assert out["ctxNow"] == "Checkmay)2611"


def test_reset_mutes_screen_machine_until_url_changes():
    out = _run(_new_panel_stub() + """
p.api = async () => ({});
p.refreshContext();
const before = p.ctx.machineId;
p.resetChat();
const afterReset = { mid: p.ctx.machineId, ctx: els['.ctx'].textContent };
history.pushState({}, '', '/app/msm/msm-machine-list');
const onList = p.ctx.machineId;
global.location.pathname = '/app/msm/msm-machine-detail';
global.location.search = '?route-data=' + encodeURIComponent(JSON.stringify({ machineData: { machineId: 'Checkmay)2611' } }));
p.refreshContext();
console.log(JSON.stringify({ before, afterReset, onList, back: p.ctx.machineId }));
""", prelude=CTX_PRELUDE)
    assert out["before"] == "Checkmay)2611"
    assert out["afterReset"] == {"mid": None, "ctx": ""}
    assert out["onList"] is None
    assert out["back"] == "Checkmay)2611"
