"""020 Wave D widget: logout and mark-all-read always behind the confirm card (node + fake DOM)."""
from panel_bundle import PANEL_JS
from test_panel_ui_actions import _run, _new_panel

FAKE = r"""
// --- fake website elements ------------------------------------------------
function nd(tag, extra = {}) { const e = makeEl(tag); e.localName = tag; Object.assign(e, extra); return e; }
function shadowed(host, kids) {
  host.shadowRoot = { querySelectorAll: () => (typeof kids === 'function' ? kids() : kids) };
  return host;
}
let TOP = [];
document.querySelectorAll = () => TOP;
document.cookie = 'token=abc';
function notes() { return log.children.filter((e) => String(e.className).includes('sys')).map((e) => e.innerHTML); }
function cards() { return log.children.filter((e) => String(e.className) === 'card'); }
function cardOf() { const c = cards(); return c.length === 1 ? c[0] : null; }
function okBtn(card) { return card.children[0].children[0]; }
function noBtn(card) { return card.children[0].children[1]; }
function report(extra = {}) { console.log(JSON.stringify({ notes: notes(), cards: cards().length, ...extra })); }
function flush(ms = 20) { return new Promise((r) => setTimeout(r, ms)); }
function profile(withItem) {
  const item = nd('div');
  item.className = 'menu-item danger';
  item.clicked = 0;
  item.onclick = () => { item.clicked += 1; };
  const modal = shadowed(nd('m-dropdown-modal'), withItem ? [item] : []);
  const pm = shadowed(nd('m-profile-menu', { menuOpen: false, updateComplete: Promise.resolve() }), [modal]);
  pm.item = item;
  return pm;
}
function noti(extra) { return nd('m-notification', extra); }
"""


def _t(body):
    return _run(_new_panel() + body, prelude=FAKE)


def test_widget_handles_wave_d_action_types():
    panel = PANEL_JS.read_text("utf-8")
    assert "a.type === 'logout'" in panel
    assert "a.type === 'mark_all_read'" in panel


def test_logout_not_run_without_confirm_click():
    out = _t("""
const pm = profile(true);
TOP = [pm];
p.runUiAction({ type: 'logout' });
report({ menuOpen: pm.menuOpen, clicked: pm.item.clicked, text: cardOf() && cardOf().innerHTML });
""")
    assert out["cards"] == 1
    assert out["menuOpen"] is False and out["clicked"] == 0
    assert "Bạn muốn đăng xuất khỏi website MSM? Nội dung chưa lưu sẽ mất." in out["text"]


def test_cancel_logout_does_nothing():
    out = _t("""
const pm = profile(true);
TOP = [pm];
p.runUiAction({ type: 'logout' });
noBtn(cardOf()).click();
report({ menuOpen: pm.menuOpen, clicked: pm.item.clicked, cookie: document.cookie, parents: log.children.length });
""")
    assert out["cards"] == 0 and out["parents"] == 0
    assert out["menuOpen"] is False and out["clicked"] == 0
    assert out["cookie"] == "token=abc"


def test_confirm_logout_opens_menu_and_clicks_danger_item():
    out = _t("""
(async () => {
  const pm = profile(true);
  TOP = [pm];
  p.runUiAction({ type: 'logout' });
  okBtn(cardOf()).click();
  await flush();
  report({ menuOpen: pm.menuOpen, clicked: pm.item.clicked, cookie: document.cookie });
})();
""")
    assert out["cards"] == 0 and out["notes"] == []
    assert out["menuOpen"] is True and out["clicked"] == 1
    assert out["cookie"] == "token=abc"


def test_logout_item_missing_gives_manual_note_and_no_cookie_change():
    out = _t("""
(async () => {
  const pm = profile(false);
  TOP = [pm];
  p.runUiAction({ type: 'logout' });
  okBtn(cardOf()).click();
  await flush(600);
  report({ menuOpen: pm.menuOpen, clicked: pm.item.clicked, cookie: document.cookie });
})();
""")
    assert out["cards"] == 0
    assert out["menuOpen"] is False and out["clicked"] == 0
    assert out["cookie"] == "token=abc"
    assert len(out["notes"]) == 1
    assert "Không tìm thấy nút Đăng xuất" in out["notes"][0]
    assert "ảnh hồ sơ" in out["notes"][0]


def test_new_ui_action_removes_open_card_and_drops_its_closure():
    out = _t("""
(async () => {
  const pm = profile(true);
  TOP = [pm];
  p.runUiAction({ type: 'logout' });
  const first = cardOf();
  p.runUiAction({ type: 'highlight', machine_ids: [] });
  const afterReplace = cards().length;
  okBtn(first).click();
  await flush();
  report({ afterReplace, menuOpen: pm.menuOpen, clicked: pm.item.clicked });
})();
""")
    assert out["afterReplace"] == 0
    assert out["menuOpen"] is False and out["clicked"] == 0


def test_second_logout_action_replaces_first_card():
    out = _t("""
(async () => {
  const pm = profile(true);
  TOP = [pm];
  p.runUiAction({ type: 'logout' });
  const first = cardOf();
  p.runUiAction({ type: 'logout' });
  const second = cardOf();
  okBtn(first).click();
  await flush();
  const afterStale = { cards: cards().length, menuOpen: pm.menuOpen, clicked: pm.item.clicked };
  okBtn(second).click();
  await flush();
  report({ one: second !== first, afterStale, menuOpen: pm.menuOpen, clicked: pm.item.clicked });
})();
""")
    assert out["one"] is True
    assert out["afterStale"] == {"cards": 1, "menuOpen": False, "clicked": 0}
    assert out["cards"] == 0
    assert out["menuOpen"] is True and out["clicked"] == 1


def test_mark_all_read_not_called_without_confirm():
    out = _t("""
const n = noti({ userId: 'u1', _unreadCount: 3, _handleMarkAllRead() { this.calls = (this.calls || 0) + 1; } });
TOP = [n];
p.runUiAction({ type: 'mark_all_read' });
report({ calls: n.calls || 0, text: cardOf() && cardOf().innerHTML });
""")
    assert out["cards"] == 1 and out["calls"] == 0
    assert "Đánh dấu 3 thông báo là đã đọc? Thao tác này được lưu lên hệ thống." in out["text"]


def test_cancel_mark_all_read_does_nothing():
    out = _t("""
const n = noti({ userId: 'u1', _unreadCount: 3, _handleMarkAllRead() { this.calls = (this.calls || 0) + 1; } });
TOP = [n];
p.runUiAction({ type: 'mark_all_read' });
noBtn(cardOf()).click();
report({ calls: n.calls || 0, parents: log.children.length });
""")
    assert out["cards"] == 0 and out["parents"] == 0 and out["calls"] == 0


def test_confirm_mark_all_read_calls_handler_once():
    out = _t("""
const n = noti({ userId: 'u1', _unreadCount: 3, _handleMarkAllRead() { this.calls = (this.calls || 0) + 1; } });
TOP = [n];
p.runUiAction({ type: 'mark_all_read' });
okBtn(cardOf()).click();
report({ calls: n.calls || 0 });
""")
    assert out["cards"] == 0 and out["notes"] == [] and out["calls"] == 1


def test_mark_all_read_without_user_id_gives_manual_note():
    out = _t("""
const n = noti({ _unreadCount: 2, _handleMarkAllRead() { this.calls = (this.calls || 0) + 1; } });
TOP = [n];
p.runUiAction({ type: 'mark_all_read' });
okBtn(cardOf()).click();
report({ calls: n.calls || 0 });
""")
    assert out["cards"] == 0 and out["calls"] == 0
    assert len(out["notes"]) == 1 and "Không đánh dấu được thông báo" in out["notes"][0]


def test_mark_all_read_missing_panel_generic_card_then_manual_note():
    out = _t("""
TOP = [];
p.runUiAction({ type: 'mark_all_read' });
const text = cardOf() && cardOf().innerHTML;
okBtn(cardOf()).click();
report({ text });
""")
    assert out["cards"] == 0
    assert "Đánh dấu tất cả thông báo là đã đọc?" in out["text"]
    assert len(out["notes"]) == 1 and "Không đánh dấu được thông báo" in out["notes"][0]
