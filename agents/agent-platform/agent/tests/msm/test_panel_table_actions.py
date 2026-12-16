"""018 Wave B widget: table and menu ui_action adapter (node + fake DOM)."""
from test_panel_ui_actions import _run, _new_panel

FAKE_TABLE = r"""
function sig(v) { return { v, get() { return this.v; }, set(x) { this.v = x; } }; }
const T = { calls: [], events: [] };
function makeTable(opts = {}) {
  const el = makeEl('m-advance-table');
  el.localName = 'm-advance-table';
  const rows = opts.rows === undefined ? [{ id: 1 }, { id: 2 }] : opts.rows;
  const st = {
    loading: sig(!!opts.loading),
    data: sig({ data: rows, pagination: { page: 1, perPage: 20, totalRecords: 45, totalPages: opts.totalPages === undefined ? 3 : opts.totalPages } }),
    columns: sig(opts.columns === undefined ? [{ key: 'id' }] : opts.columns),
    filteredData: sig(rows),
    queryParams: sig({ page: 1, perPage: 50, filterData: { a: 1 }, sortData: { key: '', order: '' } }),
    setPagination(page, perPage) { T.calls.push(['setPagination', page, perPage]); this.queryParams.set({ ...this.queryParams.get(), page, perPage }); },
    quickSearch(s) { T.calls.push(['quickSearch', s]); },
    resetAllParams() { T.calls.push(['resetAllParams']); this.queryParams.set({ page: 1, perPage: 20, filterData: {}, sortData: { key: '', order: '' } }); },
    exportCurrentPage() { T.calls.push(['exportCurrentPage']); },
  };
  if (opts.drop) delete st[opts.drop];
  el.tableState = st;
  el.dispatchEvent = (ev) => { T.events.push({ name: ev.name, detail: ev.detail }); return true; };
  return el;
}
function makeHost(children) {
  const host = makeEl('div');
  host.localName = 'msm-machine-list';
  host.shadowRoot = { querySelectorAll: () => children };
  return host;
}
let TOP = [];
document.querySelectorAll = () => TOP;
function onPage(name) { location.pathname = '/app/msm-machine/' + name; }
function notes() { return log.children.filter((e) => String(e.className).includes('sys')).map((e) => e.innerHTML); }
function report(extra = {}) { console.log(JSON.stringify({ calls: T.calls, events: T.events, notes: notes(), ...extra })); }
"""

def _t(body):
    return _run(_new_panel() + FAKE_TABLE + body)


def test_page_sets_pagination_and_dispatches_event():
    out = _t("""onPage('msm-machine-list'); TOP = [makeHost([makeTable()])];
p.runUiAction({ type: 'table', op: 'page', page: 2 }); report();""")
    assert out["calls"] == [["setPagination", 2, 50]]
    assert out["events"] == [{"name": "query-params-changed",
                              "detail": {"detail": {"queryParams": {"page": 2, "perPage": 50, "filterData": {"a": 1},
                                                                    "sortData": {"key": "", "order": ""}}},
                                         "bubbles": True, "composed": True}}]
    assert out["notes"] == []


def test_page_beyond_total_pages_is_refused():
    out = _t("""onPage('msa-plan'); TOP = [makeTable({ totalPages: 3 })];
p.runUiAction({ type: 'table', op: 'page', page: 4 }); report();""")
    assert out["calls"] == [] and out["events"] == []
    assert out["notes"] == ["<p>Bảng chỉ có 3 trang.</p>"] or "Bảng chỉ có 3 trang." in out["notes"][0]


def test_invalid_page_value_ignored():
    out = _t("""onPage('msm-machine-list'); TOP = [makeTable()];
for (const v of [0, -1, 1.5, '2', null]) p.runUiAction({ type: 'table', op: 'page', page: v }); report();""")
    assert out["calls"] == [] and out["events"] == [] and out["notes"] == []


def test_clear_filters_resets_and_dispatches_after_setter():
    out = _t("""onPage('msm-machine-archive'); TOP = [makeTable()];
p.runUiAction({ type: 'table', op: 'clear_filters' }); report();""")
    assert out["calls"] == [["resetAllParams"]]
    assert out["events"][0]["detail"]["detail"]["queryParams"]["filterData"] == {}


def test_quick_search_calls_method_without_event():
    out = _t("""onPage('msa-machine-list'); TOP = [makeTable()];
p.runUiAction({ type: 'table', op: 'quick_search', text: 'may11' }); report();""")
    assert out["calls"] == [["quickSearch", "may11"]]
    assert out["events"] == []


def test_quick_search_text_bounds():
    out = _t("""onPage('msa-machine-list'); TOP = [makeTable()];
p.runUiAction({ type: 'table', op: 'quick_search', text: '' });
p.runUiAction({ type: 'table', op: 'quick_search', text: 'x'.repeat(101) });
p.runUiAction({ type: 'table', op: 'quick_search', text: 5 }); report();""")
    assert out["calls"] == [] and out["notes"] == []


def test_quick_search_before_data_loaded_returns_retry_note():
    out = _t("""onPage('msm-machine-list'); TOP = [makeTable({ columns: [] })];
p.runUiAction({ type: 'table', op: 'quick_search', text: 'a' }); report();""")
    assert out["calls"] == []
    assert "đang tải dữ liệu" in out["notes"][0]


def test_export_calls_method_without_event():
    out = _t("""onPage('msa-machine-archive'); TOP = [makeTable()];
p.runUiAction({ type: 'table', op: 'export' }); report();""")
    assert out["calls"] == [["exportCurrentPage"]] and out["events"] == []


def test_export_empty_table_reports_no_rows():
    out = _t("""onPage('msm-machine-list'); TOP = [makeTable({ rows: [] })];
p.runUiAction({ type: 'table', op: 'export' }); report();""")
    assert out["calls"] == []
    assert "Không có dòng nào để xuất." in out["notes"][0]


def test_table_absent_returns_fallback():
    out = _t("""onPage('msm-machine-list'); TOP = [];
p.runUiAction({ type: 'table', op: 'clear_filters' }); report();""")
    assert out["calls"] == []
    assert "không có bảng hỗ trợ" in out["notes"][0]


def test_two_tables_returns_fallback():
    out = _t("""onPage('msm-machine-list'); TOP = [makeTable(), makeTable()];
p.runUiAction({ type: 'table', op: 'clear_filters' }); report();""")
    assert out["calls"] == []
    assert "không có bảng hỗ trợ" in out["notes"][0]


def test_page_not_whitelisted():
    out = _t("""onPage('msm-calib-trace-diagram'); TOP = [makeTable()];
p.runUiAction({ type: 'table', op: 'page', page: 2 }); report();""")
    assert out["calls"] == [] and out["events"] == []
    assert "không có bảng hỗ trợ" in out["notes"][0]


def test_method_missing_returns_fallback():
    out = _t("""onPage('msm-machine-list'); TOP = [makeTable({ drop: 'resetAllParams' })];
p.runUiAction({ type: 'table', op: 'clear_filters' }); report();""")
    assert out["calls"] == [] and out["events"] == []
    assert "Không thao tác được trên bảng" in out["notes"][0]


def test_loading_returns_retry_note():
    out = _t("""onPage('msm-machine-list'); TOP = [makeTable({ loading: true })];
p.runUiAction({ type: 'table', op: 'page', page: 2 }); report();""")
    assert out["calls"] == [] and out["events"] == []
    assert "đang tải dữ liệu" in out["notes"][0]


def test_unknown_table_op_ignored():
    out = _t("""onPage('msm-machine-list'); TOP = [makeTable()];
p.runUiAction({ type: 'table', op: 'sort', key: 'x' });
p.runUiAction({ type: 'table', op: 'page_size', size: 50 }); report();""")
    assert out["calls"] == [] and out["notes"] == []


def test_table_action_skips_reload_confirm_card():
    out = _t("""onPage('msm-machine-list'); TOP = [makeTable()];
const pend = makeEl('div'); pend.classList.add('pending-open'); log.appendChild(pend);
p.runUiAction({ type: 'table', op: 'page', page: 2 }); report({ cards: log.children.filter((e) => e.className === 'card').length });""")
    assert out["calls"] == [["setPagination", 2, 50]]
    assert out["cards"] == 0


FAKE_MENU = r"""
function makeBar(minimized) {
  const bar = makeEl('m-menu-bar');
  bar.localName = 'm-menu-bar';
  bar.minimized = minimized;
  bar.toggles = 0;
  bar._toogleMinimized = function () { this.minimized = !this.minimized; this.toggles += 1; };
  return bar;
}
"""


def test_menu_collapse_toggles_once_when_expanded():
    out = _t(FAKE_MENU + """const bar = makeBar(false); TOP = [bar];
p.runUiAction({ type: 'menu', op: 'collapse' }); report({ toggles: bar.toggles, minimized: bar.minimized });""")
    assert out["toggles"] == 1 and out["minimized"] is True and out["notes"] == []


def test_menu_already_collapsed_is_honest_noop():
    out = _t(FAKE_MENU + """const bar = makeBar(true); TOP = [bar];
p.runUiAction({ type: 'menu', op: 'collapse' }); report({ toggles: bar.toggles });""")
    assert out["toggles"] == 0
    assert "đã thu gọn sẵn" in out["notes"][0]


def test_menu_expand_and_missing_bar():
    out = _t(FAKE_MENU + """const bar = makeBar(true); TOP = [bar];
p.runUiAction({ type: 'menu', op: 'expand' });
const t1 = bar.toggles; TOP = [];
p.runUiAction({ type: 'menu', op: 'collapse' });
p.runUiAction({ type: 'menu', op: 'toggle' }); report({ t1 });""")
    assert out["t1"] == 1
    assert len(out["notes"]) == 1 and "Không tìm thấy thanh menu" in out["notes"][0]
