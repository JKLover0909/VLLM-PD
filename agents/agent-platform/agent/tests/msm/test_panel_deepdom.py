"""019 Wave C widget: highlight/point/notifications/menu_search adapter (node + fake DOM)."""
from panel_bundle import PANEL_JS
from test_panel_ui_actions import _run, _new_panel

FAKE = r"""
const RECT = { top: 10, left: 20, width: 100, height: 30, bottom: 40 };
function nd(tag, extra = {}) { const e = makeEl(tag); e.localName = tag; Object.assign(e, extra); return e; }
function sig(v) { return { v, get() { return this.v; } }; }
function withRect(e, r = RECT) { e.getBoundingClientRect = () => ({ ...r }); return e; }
function scrollable(e) { e.scrolls = 0; e.scrollIntoView = () => { e.scrolls += 1; }; return e; }
function shadowed(host, kids) { host.shadowRoot = { querySelectorAll: () => (typeof kids === 'function' ? kids() : kids) }; return host; }
function appbar(kids) { return shadowed(nd('m-appbar'), kids); }
function onPage(name) { location.pathname = '/app/msm-machine/' + name; }
let TOP = [];
document.querySelectorAll = () => TOP;
const clicks = [], timers = [];
window.addEventListener = (name, fn) => { if (name === 'click') clicks.push(fn); };
global.setTimeout = (fn, ms) => { timers.push({ fn, ms }); return timers.length; };
function notes() { return log.children.filter((e) => String(e.className).includes('sys')).map((e) => e.innerHTML); }
function boxes() { return document.body.children.filter((e) => String(e.style.cssText || '').includes('position:fixed')); }
function report(extra = {}) { console.log(JSON.stringify({ notes: notes(), boxes: boxes().length, ...extra })); }
function makeRow(data, index) { return scrollable(withRect(nd('m-advance-table-row', { data, index }))); }
const SCROLL_RECT = { top: 0, left: 0, width: 500, height: 100, bottom: 100 };
function makeTable(rows, rendered) {
  const body = nd('m-advance-table-body');
  const sc = withRect(nd('div'), SCROLL_RECT);
  Object.defineProperty(sc, 'scrollTop', { get: () => body.scrollTopSet, set: (v) => { body.scrollTopSet = v; } });
  body.getOuterScroller = () => sc;
  shadowed(body, rendered);
  const el = shadowed(nd('m-advance-table', { tableState: {
    filteredData: sig(rows),
    filteredToOriginalIndexMap: sig(new Map(rows.map((r, i) => [i, i]))),
  } }), [body]);
  el.body = body;
  el.sc = sc;
  return el;
}
function flushFirst() { const t = timers.shift(); if (t) t.fn(); }
function noti(open) {
  const n = nd('m-notification', { dropdownOpen: open, opens: 0, closes: 0 });
  n.handleDropdownOpen = function () { this.opens += 1; this.dropdownOpen = true; };
  n.handleDropdownClose = function () { this.closes += 1; this.dropdownOpen = false; };
  return n;
}
"""

def _t(body):
    return _run(_new_panel() + body, prelude=FAKE)

def test_widget_handles_wave_c_action_types():
    panel = PANEL_JS.read_text("utf-8")
    for t in ("highlight", "point", "notifications", "menu_search"):
        assert f"a.type === '{t}'" in panel

def test_deep_find_predicate_is_optional_and_filters():
    out = _t("""
const a = nd('m-lang'), b = nd('m-lang');
a.classList.add('x');
TOP = [appbar([a, b])];
report({ all: deepFind(document, 'm-lang').length,
         one: deepFind(document, 'm-lang', [], (e) => e.classList.contains('x')).length });
""")
    assert out["all"] == 2 and out["one"] == 1

def test_point_language_draws_ring():
    out = _t("""
TOP = [appbar([withRect(nd('m-lang'))])];
p.runUiAction({ type: 'point', target: 'language' });
report({ html: boxes()[0].innerHTML });
""")
    assert out["notes"] == [] and out["boxes"] == 1
    assert "outline:2px solid #13a89e" in out["html"]
    assert "left:20px" in out["html"] and "width:100px" in out["html"]

def test_point_notifications_uses_trigger_not_host():
    out = _t("""
const trg = withRect(nd('div'));
trg.classList.add('notification-trigger');
const host = shadowed(nd('m-notification-trigger'), [trg]);
TOP = [appbar([host])];
p.runUiAction({ type: 'point', target: 'notifications' });
report({ html: boxes()[0].innerHTML });
""")
    assert "left:20px" in out["html"]

def test_point_profile_avatar_and_menu_search_input():
    out = _t("""
const avatar = withRect(nd('m-avatar'), { top: 1, left: 2, width: 3, height: 4, bottom: 5 });
const pm = shadowed(nd('m-profile-menu'), [avatar]);
const input = withRect(nd('input'));
const ms = shadowed(nd('m-menu-search'), [input]);
TOP = [appbar([pm, ms])];
p.runUiAction({ type: 'point', target: 'profile' });
const profileRing = boxes()[0].innerHTML;
p.runUiAction({ type: 'point', target: 'menu_search' });
report({ profileRing, rings: boxes().length, searchRing: boxes()[0].innerHTML });
""")
    assert "left:2px" in out["profileRing"]
    assert out["rings"] == 1 and "left:20px" in out["searchRing"]

def test_point_export_button_only_on_table_pages():
    out = _t("""
const primary = withRect(nd('button'));
primary.classList.add('primary-button');
const arrow = withRect(nd('button'), { top: 300, left: 400, width: 20, height: 20, bottom: 320 });
arrow.classList.add('dropdown-button');
const split = shadowed(nd('m-split-button'), [primary, arrow]);
const toolbar = shadowed(nd('m-advance-table-toolbar'), [split]);
TOP = [toolbar];
p.runUiAction({ type: 'point', target: 'export' });
const html = boxes()[0].innerHTML;
TOP = [];
p.runUiAction({ type: 'point', target: 'export' });
report({ html });
""")
    assert "left:400px" in out["html"]
    assert len(out["notes"]) == 1 and "Không tìm thấy mũi tên xuất Excel" in out["notes"][0]

def test_point_unknown_and_missing_target_gives_guidance():
    out = _t("""
p.runUiAction({ type: 'point', target: 'logout' });
p.runUiAction({ type: 'point', target: 'language' });
report();
""")
    assert out["boxes"] == 0
    assert len(out["notes"]) == 1 and "Không tìm thấy nút ngôn ngữ" in out["notes"][0]

def test_overlay_removed_after_6s_and_on_next_click():
    out = _t("""
const lang = scrollable(withRect(nd('m-lang')));
TOP = [appbar([lang])];
p.runUiAction({ type: 'point', target: 'language' });
const afterDraw = boxes().length;
const ms = timers[timers.length - 1].ms;
timers[timers.length - 1].fn();
const afterTimer = boxes().length;
p.runUiAction({ type: 'point', target: 'language' });
const beforeClick = boxes().length;
clicks[clicks.length - 1]();
report({ afterDraw, ms, afterTimer, beforeClick, afterClick: boxes().length });
""")
    assert out["afterDraw"] == 1 and out["ms"] == 6000
    assert out["afterTimer"] == 0 and out["beforeClick"] == 1 and out["afterClick"] == 0

def test_new_overlay_replaces_previous():
    out = _t("""
TOP = [appbar([scrollable(withRect(nd('m-lang')))])];
p.runUiAction({ type: 'point', target: 'language' });
p.runUiAction({ type: 'point', target: 'language' });
report();
""")
    assert out["boxes"] == 1

def test_notifications_open_and_close():
    out = _t("""
const n = noti(false);
TOP = [appbar([withRect(n)])];
p.runUiAction({ type: 'notifications', op: 'open' });
const opened = { open: n.opens, state: n.dropdownOpen };
p.runUiAction({ type: 'notifications', op: 'close' });
report({ opened, closed: { close: n.closes, state: n.dropdownOpen } });
""")
    assert out["opened"] == {"open": 1, "state": True}
    assert out["closed"] == {"close": 1, "state": False}
    assert out["notes"] == []

def test_notifications_already_open_or_closed_is_honest_noop():
    out = _t("""
TOP = [appbar([noti(true)])];
p.runUiAction({ type: 'notifications', op: 'open' });
TOP = [appbar([noti(false)])];
p.runUiAction({ type: 'notifications', op: 'close' });
p.runUiAction({ type: 'notifications', op: 'mark_all_read' });
report();
""")
    assert len(out["notes"]) == 2
    assert "đã mở sẵn" in out["notes"][0] and "đã đóng sẵn" in out["notes"][1]

def test_notifications_missing_panel_gives_guidance():
    out = _t("""
TOP = [];
p.runUiAction({ type: 'notifications', op: 'open' });
report();
""")
    assert len(out["notes"]) == 1 and "Không tìm thấy bảng thông báo" in out["notes"][0]

def test_menu_search_sets_value_focus_and_dispatches_input():
    out = _t("""
const input = nd('input');
input.focus = () => { input.focused = true; };
input.dispatchEvent = (e) => { input.ev = { type: e.type, bubbles: e.bubbles }; return true; };
TOP = [appbar([shadowed(nd('m-menu-search'), [input])])];
p.runUiAction({ type: 'menu_search', text: 'kế hoạch tháng' });
report({ value: input.value, focused: !!input.focused, ev: input.ev });
""")
    assert out["value"] == "kế hoạch tháng"
    assert out["focused"] is True
    assert out["ev"] == {"type": "input", "bubbles": True}

def test_menu_search_text_validation():
    out = _t("""
const input = nd('input');
input.dispatchEvent = () => { input.called = true; return true; };
TOP = [appbar([shadowed(nd('m-menu-search'), [input])])];
p.runUiAction({ type: 'menu_search', text: '' });
p.runUiAction({ type: 'menu_search', text: 'x'.repeat(101) });
p.runUiAction({ type: 'menu_search', text: 5 });
report({ value: input.value, called: !!input.called });
""")
    assert out["value"] == "" and out["called"] is False and out["notes"] == []

def test_menu_search_missing_input_gives_guidance():
    out = _t("""
TOP = [];
p.runUiAction({ type: 'menu_search', text: 'abc' });
report();
""")
    assert len(out["notes"]) == 1 and "Không tìm thấy ô tìm kiếm menu" in out["notes"][0]

def test_highlight_marks_matching_row_case_insensitive():
    out = _t("""
onPage('msm-machine-list');
const data = { machineId: 'May11', name: 'Máy 11' };
const row = makeRow(data, 0);
TOP = [makeTable([data], [row])];
p.runUiAction({ type: 'highlight', machine_ids: ['may11'] });
flushFirst();
report({ html: boxes()[0].innerHTML });
""")
    assert out["notes"] == [] and out["boxes"] == 1
    assert out["html"].count("outline:2px solid #13a89e") == 1

def test_highlight_unrendered_row_scrolls_then_requeries_once():
    out = _t("""
onPage('msm-machine-list');
const data = { machineId: 'May11' };
let shown = [];
const table = makeTable([{ machineId: 'AGENT-1' }, data], () => shown);
TOP = [table];
p.runUiAction({ type: 'highlight', machine_ids: ['May11'] });
const before = boxes().length, ms = timers[0].ms;
shown = [makeRow(data, 1)];
flushFirst();
report({ before, after: boxes().length, scrollTop: table.body.scrollTopSet, ms });
""")
    assert out["before"] == 0 and out["after"] == 1
    assert out["scrollTop"] == 48 and out["ms"] == 200

def test_highlight_missing_row_or_table_is_silent_noop():
    out = _t("""
onPage('msm-machine-list');
const data = { machineId: 'May11' };
TOP = [makeTable([{ machineId: 'AGENT-1' }], [])];
p.runUiAction({ type: 'highlight', machine_ids: ['May11'] });
TOP = [];
p.runUiAction({ type: 'highlight', machine_ids: ['May11'] });
p.runUiAction({ type: 'highlight', machine_ids: [] });
p.runUiAction({ type: 'highlight', machine_ids: 'May11' });
report({ timers: timers.length });
""")
    assert out["notes"] == [] and out["boxes"] == 0 and out["timers"] == 0

def test_highlight_caps_at_five_ids():
    out = _t("""
onPage('msm-machine-list');
const rows = ['A1', 'A2', 'A3', 'A4', 'A5', 'A6'].map((id, i) => ({ machineId: id }));
const rendered = rows.map((r, i) => makeRow(r, i));
TOP = [makeTable(rows, rendered)];
p.runUiAction({ type: 'highlight', machine_ids: rows.map((r) => r.machineId) });
flushFirst();
report({ html: boxes()[0].innerHTML });
""")
    assert out["html"].count("outline:2px solid #13a89e") == 5

def test_highlight_row_outside_scroller_draws_no_ring():
    out = _t("""
onPage('msm-machine-list');
const data = { machineId: 'May11' };
const row = makeRow(data, 0);
row.getBoundingClientRect = () => ({ top: 200, left: 20, width: 100, height: 30, bottom: 230 });
TOP = [makeTable([data], [row])];
p.runUiAction({ type: 'highlight', machine_ids: ['May11'] });
flushFirst();
report();
""")
    assert out["notes"] == [] and out["boxes"] == 0

def test_overlay_z_index_sits_below_panel_and_fab():
    out = _t("""
TOP = [appbar([withRect(nd('m-lang'))])];
p.runUiAction({ type: 'point', target: 'language' });
report({ css: boxes()[0].style.cssText });
""")
    assert "z-index:9999" in out["css"]
    assert "2147483000" not in out["css"]
