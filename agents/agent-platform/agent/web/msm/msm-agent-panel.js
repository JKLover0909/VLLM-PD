/**
 * <msm-agent-panel> — khung chat Agent gắn vào website MSM (vanilla Web Component, không phụ thuộc build).
 *
 * Gắn vào web MSM chỉ bằng 1 dòng (index.html, sau <app-layout>):
 *   <script type="module" src="http://<agent-host>:8700/agent/panel.js"></script>
 * Panel tự: đọc JWT từ cookie `token` của web, nhận biết màn hình + máy đang mở (route-data),
 * hiển thị thẻ "thao tác chờ xác nhận" với nút Xác nhận/Huỷ, và phát sự kiện
 * `msm-agent:data-changed` sau khi ghi để màn hình tự tải lại dữ liệu.
 *
 * Phần dùng chung nằm ở `web/_shared/agent-panel-base.js` (server ghép trước file này).
 */
const MID_RE = /\b(?!(?:ISO|TCVN|IEC|ASTM|IEEE|HTTP|ERR|UTF|SHA|DC|AC|RS|KB|MB|GB)-)([A-Z]{2,6}-\d{1,6}[A-Z0-9-]*|May\d+|AGENT-[A-Z0-9-]+|MSAP Model|TEST\d+|Test\d+)\b/g;
configureLinks([{ re: MID_RE, key: 'mid' }]);

/** Mã ngôn ngữ website: locale chuẩn -> mã legacy của cookie `lang`. */
const LANG_COOKIE = { vi: 'vi', en: 'en', ja: 'ja', 'zh-Hans': 'ch' };
const LANG_NOTE = 'Không đổi được ngôn ngữ. Vui lòng bấm biểu tượng quả địa cầu trên thanh công cụ rồi chọn ngôn ngữ.';

/** 018: trang có đúng một m-advance-table và tải lại dữ liệu khi nhận query-params-changed. */
const TABLE_PAGES = ['msm-machine-list', 'msa-plan', 'msa-machine-list', 'msm-machine-archive', 'msa-machine-archive'];
const TABLE_FN = { page: 'setPagination', quick_search: 'quickSearch', clear_filters: 'resetAllParams', export: 'exportCurrentPage' };
const T_NONE = 'Trang này không có bảng hỗ trợ thao tác này. Bạn mở Danh sách thiết bị, Kế hoạch MSA, Danh sách máy MSA hoặc một trang Lưu trữ rồi thử lại.';
const T_FAIL = 'Không thao tác được trên bảng. Bạn dùng thanh công cụ hoặc chân trang của bảng nhé.';
const T_WAIT = 'Bảng đang tải dữ liệu. Bạn thử lại sau vài giây nhé.';
const LOGOUT_MANUAL = 'Không tìm thấy nút Đăng xuất. Bạn bấm ảnh hồ sơ ở góc trên bên phải rồi chọn Đăng xuất nhé.';
const NOTI_MANUAL = 'Không đánh dấu được thông báo. Bạn bấm chuông thông báo trên thanh công cụ rồi chọn Đánh dấu tất cả đã đọc nhé.';

/** Tìm phần tử theo tên thẻ, xuyên shadow root mở; pred tuỳ chọn để lọc thêm. */
function deepFind(root, tag, out = [], pred = null) {
  for (const e of root.querySelectorAll('*')) {
    if (e.localName === tag && (!pred || pred(e))) out.push(e);
    if (e.shadowRoot) deepFind(e.shadowRoot, tag, out, pred);
  }
  return out;
}

/** 019: lớp phủ fixed ngoài #content-wrapper (overflow hidden), tự xoá sau 6 s hoặc click kế. */
let OVERLAY = null;
function clearOverlay() { if (OVERLAY) { OVERLAY.remove(); OVERLAY = null; } }
function showRings(rects) {
  clearOverlay();
  const box = document.createElement('div');
  box.style.cssText = 'position:fixed;inset:0;pointer-events:none;z-index:9999;';
  box.innerHTML = rects.map((q) => `<div style="position:absolute;outline:2px solid #13a89e;left:${q.left}px;top:${q.top}px;width:${q.width}px;height:${q.height}px"></div>`).join('');
  document.body.appendChild(box);
  OVERLAY = box;
  setTimeout(clearOverlay, 6000);
  window.addEventListener('click', clearOverlay, { once: true });
}

/** Chuyển trang chi tiết máy: phát sự kiện cho host, fallback mở màn hình chi tiết máy. */
function navigateToMachine(machineId) {
  if (!machineId) return;
  const ev = new CustomEvent('msm-agent:navigate', {
    detail: { machineId },
    cancelable: true,
    bubbles: true,
    composed: true,
  });
  const handled = !window.dispatchEvent(ev);
  if (!handled) {
    const rd = encodeURIComponent(JSON.stringify({ machineData: { machineId } }));
    const url = `/app/msm-machine/msm-machine-list/msm-machine-detail?route-data=${rd}`;
    navigateToUrl(url);
  }
}

class MsmAgentPanel extends AgentPanelBase {
  static config = {
    domain: 'msm',
    title: 'Trợ lý MSM',
    fabLabel: 'Trợ lý MSM',
    color: '#13a89e',
    colorDark: '#0e8077',
    storageKey: '',
    tokenKey: 'msm_agent_token',
    apiBase: window.MSM_AGENT_API || `${SCRIPT_URL.origin}/agent`,
    fabIcon: true,
  };

  pageContext() {
    const parts = location.pathname.split('/').filter(Boolean);
    const page = parts[parts.length - 1] || 'home';
    let machineId = null;
    try {
      const rd = new URLSearchParams(location.search).get('route-data');
      if (rd) {
        const d = JSON.parse(rd);
        machineId = d?.machineData?.machineId || d?.planData?.machineId || d?.machineId || null;
      }
    } catch (_) { /* route-data không phải JSON */ }
    return { page, machineId };
  }

  chips(machineId) {
    return machineId
      ? [`Máy ${machineId} đang ở bước nào?`, `Lịch sử hiệu chuẩn của ${machineId}`, `Nhập hiệu chuẩn cho ${machineId}`]
      : [['Bản tin hôm nay', 'Bản tin hôm nay của tôi có gì?'], 'Tổng quan hôm nay', 'Máy nào quá hạn?', 'Máy đến hạn trong 30 ngày', 'Kế hoạch tháng này'];
  }

  navigateForm(machineId) { navigateToMachine(machineId); }

  toggle(force) {
    super.toggle(force);
    if (this.$panel && this.$panel.classList.contains('open')) this.uiCheckLang();
  }

  runUiAction(a) {
    if (!a || typeof a !== 'object') return;
    this.dropConfirm();
    if (a.type === 'logout') { this.uiLogoutCard(); return; }
    if (a.type === 'mark_all_read') { this.uiMarkAllReadCard(); return; }
    if (a.type === 'table') { this.uiTable(a); return; }
    if (a.type === 'menu') { this.uiMenu(a.op); return; }
    if (a.type === 'highlight') { this.uiHighlight(a.machine_ids); return; }
    if (a.type === 'point') { this.uiPoint(a.target); return; }
    if (a.type === 'notifications') { this.uiNotifications(a.op); return; }
    if (a.type === 'menu_search') { this.uiMenuSearch(a.text); return; }
    let run = null;
    if (a.type === 'language' && LANG_COOKIE[a.lang]) run = () => this.uiLanguage(a.lang);
    else if (a.type === 'history' && (a.op === 'back' || a.op === 'reload')) run = () => this.uiHistory(a.op);
    if (!run) return;
    if (this.$log && this.$log.querySelector && this.$log.querySelector('.pending-open')) {
      this.uiConfirm('Thao tác này tải lại trang: nội dung chưa lưu trong biểu mẫu hoặc thẻ chờ xác nhận sẽ mất. Thao tác chờ xác nhận phía máy chủ vẫn còn.', run);
      return;
    }
    run();
  }

  uiTable(a) {
    const fn = TABLE_FN[a.op];
    if (!fn) return;
    if (a.op === 'page' && !(Number.isInteger(a.page) && a.page > 0)) return;
    if (a.op === 'quick_search' && !(typeof a.text === 'string' && a.text.length > 0 && a.text.length <= 100)) return;
    const found = TABLE_PAGES.includes(this.pageContext().page) ? deepFind(document, 'm-advance-table') : [];
    if (found.length !== 1) { this.add('sys', T_NONE); return; }
    const el = found[0];
    const st = el.tableState;
    if (!st || typeof st[fn] !== 'function' || !st.data || !st.queryParams || !st.loading) { this.add('sys', T_FAIL); return; }
    if (st.loading.get()) { this.add('sys', T_WAIT); return; }
    if (a.op === 'page') {
      const total = (st.data.get().pagination || {}).totalPages || 0;
      if (a.page > total) { this.add('sys', total ? `Bảng chỉ có ${total} trang.` : T_WAIT); return; }
      st.setPagination(a.page, st.queryParams.get().perPage || 20);
    } else if (a.op === 'clear_filters') {
      st.resetAllParams();
    } else if (a.op === 'quick_search') {
      if (!((st.data.get().data || []).length && st.columns && st.columns.get().length)) { this.add('sys', T_WAIT); return; }
      st.quickSearch(a.text);
      return;
    } else {
      if (!(st.filteredData && (st.filteredData.get() || []).length)) { this.add('sys', 'Không có dòng nào để xuất.'); return; }
      st.exportCurrentPage();
      return;
    }
    el.dispatchEvent(new CustomEvent('query-params-changed', {
      detail: { queryParams: st.queryParams.get() }, bubbles: true, composed: true,
    }));
  }

  uiMenu(op) {
    if (op !== 'collapse' && op !== 'expand') return;
    const bars = deepFind(document, 'm-menu-bar');
    const bar = bars.length === 1 ? bars[0] : null;
    if (!bar || typeof bar._toogleMinimized !== 'function') {
      this.add('sys', 'Không tìm thấy thanh menu. Bạn bấm nút mũi tên ở cạnh thanh menu bên trái.');
      return;
    }
    const want = op === 'collapse';
    if (!!bar.minimized === want) { this.add('sys', want ? 'Thanh menu đã thu gọn sẵn.' : 'Thanh menu đã mở rộng sẵn.'); return; }
    bar._toogleMinimized();
  }

  uiPoint(target) {
    const label = { language: 'nút ngôn ngữ', profile: 'ảnh hồ sơ', notifications: 'chuông thông báo', menu_search: 'ô tìm kiếm menu', export: 'mũi tên xuất Excel' }[target];
    if (!label) return;
    const one = (t) => deepFind(document, t)[0], inner = (el, t, p) => el && el.shadowRoot && deepFind(el.shadowRoot, t, [], p)[0];
    const el = target === 'language' ? one('m-lang')
      : target === 'profile' ? inner(one('m-profile-menu'), 'm-avatar')
      : target === 'notifications' ? inner(one('m-notification-trigger'), 'div', (e) => e.className.includes('notification-trigger'))
      : target === 'menu_search' ? inner(one('m-menu-search'), 'input')
      : inner(inner(one('m-advance-table-toolbar'), 'm-split-button'), 'button', (e) => e.className.includes('dropdown-button'));
    if (!el) return this.add('sys', `Không tìm thấy ${label}. Bạn mở đúng màn hình rồi thử lại nhé.`);
    showRings([el.getBoundingClientRect()]);
  }

  uiHighlight(ids) {
    const want = (Array.isArray(ids) ? ids : []).filter((v) => typeof v === 'string' && v).slice(0, 5);
    const found = want.length && TABLE_PAGES.includes(this.pageContext().page) ? deepFind(document, 'm-advance-table') : [];
    const box = found.length === 1 && found[0], st = box && box.tableState;
    if (!st || !st.filteredData) return;
    // 019: khớp .data của m-advance-table-row (lit-virtualizer gán đúng object filteredData).
    // Virtualizer render cả hàng đệm ngoài vùng nhìn: phải cuộn vào giữa, chờ settle rồi
    // mới đo; chỉ vẽ vòng cho hàng nằm trong scroller của bảng, không vẽ vòng lệch.
    const match = (r) => want.some((id) => Object.values(r || {}).some((v) => String(v).toLowerCase() === id.toLowerCase()));
    const rowsOf = () => deepFind(box.shadowRoot || box, 'm-advance-table-row');
    const body = deepFind(box.shadowRoot || box, 'm-advance-table-body')[0];
    const sc = body && body.getOuterScroller?.();
    const row = rowsOf().find((e) => e.data && match(e.data));
    if (row) row.scrollIntoView({ block: 'center' });
    else {
      const i = sc ? (st.filteredData.get() || []).findIndex(match) : -1;
      if (i < 0) return;
      sc.scrollTop = i * 48;
    }
    setTimeout(() => {
      const sr = sc && sc.getBoundingClientRect ? sc.getBoundingClientRect() : null;
      const rects = rowsOf().filter((e) => e.data && match(e.data)).map((e) => e.getBoundingClientRect())
        .filter((r) => !sr || (r.top >= sr.top - 1 && r.bottom <= sr.bottom + 1));
      if (rects.length) showRings(rects);
    }, 200);
  }

  uiNotifications(op) {
    if (op !== 'open' && op !== 'close') return;
    const open = op === 'open', fn = open ? 'handleDropdownOpen' : 'handleDropdownClose';
    const n = deepFind(document, 'm-notification')[0];
    if (!n || !n[fn]) return this.add('sys', 'Không tìm thấy bảng thông báo. Bạn bấm chuông trên thanh công cụ nhé.');
    if (!!n.dropdownOpen === open) return this.add('sys', open ? 'Bảng thông báo đã mở sẵn.' : 'Bảng thông báo đã đóng sẵn.');
    n[fn]();
  }

  uiMenuSearch(text) {
    if (typeof text !== 'string' || !text || text.length > 100) return;
    const m = deepFind(document, 'm-menu-search')[0];
    const input = m && m.shadowRoot && deepFind(m.shadowRoot, 'input')[0];
    if (!input) return this.add('sys', 'Không tìm thấy ô tìm kiếm menu. Bạn bấm ô tìm kiếm trên thanh công cụ nhé.');
    input.focus();
    input.value = text;
    input.dispatchEvent(new Event('input', { bubbles: true }));
  }

  /** 020: logout luôn qua thẻ xác nhận; website tự xoá cookie khi mục Đăng xuất được bấm. */
  uiLogoutCard() {
    this.uiConfirm('Bạn muốn đăng xuất khỏi website MSM? Nội dung chưa lưu sẽ mất.', () => this.uiLogout(), 'Xác nhận đăng xuất');
  }

  async uiLogout() {
    const pm = deepFind(document, 'm-profile-menu')[0];
    if (!pm) { this.add('sys', LOGOUT_MANUAL); return; }
    const item = await this.logoutItem(pm);
    if (!item) { pm.menuOpen = false; this.add('sys', LOGOUT_MANUAL); return; }
    item.click();
  }

  /** Mở menu hồ sơ, chờ m-dropdown-modal render mục .menu-item.danger, tối đa ~500 ms. */
  async logoutItem(pm) {
    pm.menuOpen = true;
    if (pm.updateComplete) await pm.updateComplete;
    const find = () => deepFind(pm.shadowRoot || pm, 'div', [], (e) => {
      const c = String(e.className || '');
      return c.includes('menu-item') && c.includes('danger');
    })[0];
    for (let i = 0; i < 11; i += 1) {
      const it = find();
      if (it) return it;
      if (i < 10) await new Promise((r) => setTimeout(r, 50));
    }
    return null;
  }

  /** 020: đánh dấu tất cả đã đọc luôn qua thẻ xác nhận, kèm số thông báo chưa đọc khi biết. */
  uiMarkAllReadCard() {
    const n = deepFind(document, 'm-notification')[0];
    const count = n && typeof n._unreadCount === 'number' ? ` ${n._unreadCount}` : '';
    const head = count ? `Đánh dấu${count} thông báo là đã đọc?` : 'Đánh dấu tất cả thông báo là đã đọc?';
    this.uiConfirm(`${head} Thao tác này được lưu lên hệ thống.`, () => this.uiMarkAllRead(), 'Xác nhận đánh dấu đã đọc');
  }

  uiMarkAllRead() {
    const n = deepFind(document, 'm-notification')[0];
    if (!n || !n.userId || typeof n._handleMarkAllRead !== 'function') return this.add('sys', NOTI_MANUAL);
    n._handleMarkAllRead();
  }

  uiLanguage(lang) {
    document.cookie = `locale=${lang}; path=/; max-age=31536000`;
    document.cookie = `lang=${LANG_COOKIE[lang]}; path=/; max-age=31536000`;
    if (cookie('locale') !== lang) { this.uiFail(); return; }
    try { sessionStorage.setItem('msm_lang_pending', JSON.stringify({ lang, ts: Date.now() })); } catch (_) {}
    location.reload();
  }

  uiHistory(op) {
    if (op === 'back') history.back();
    else location.reload();
  }

  uiFail() {
    if (this.cfg.storageKey && this.history.length) {
      const last = this.history[this.history.length - 1];
      if (last && last.kind === 'a') { last.text = LANG_NOTE; this.saveHistory(); }
    }
    this.add('sys', LANG_NOTE);
  }

  /** Bỏ thẻ xác nhận đang mở: closure đã xếp hàng không bao giờ chạy nữa. */
  dropConfirm() {
    const card = this.$confirmCard;
    this.$confirmCard = null;
    if (card) card.remove();
  }

  uiConfirm(text, run, title = 'Xác nhận tải lại trang') {
    const card = document.createElement('div');
    card.className = 'card';
    card.innerHTML = `<div class="h">${esc(title)}</div><p>${esc(text)}</p>`;
    const row = document.createElement('div');
    row.className = 'row';
    const done = (go) => {
      if (this.$confirmCard !== card) return;
      this.$confirmCard = null;
      card.remove();
      if (!go) return;
      const p = run();
      if (p && p.catch) p.catch(() => {});
    };
    const ok = document.createElement('button');
    ok.className = 'btn ok';
    ok.textContent = 'Xác nhận';
    ok.onclick = () => done(true);
    const no = document.createElement('button');
    no.className = 'btn no';
    no.textContent = 'Huỷ';
    no.onclick = () => done(false);
    row.appendChild(ok);
    row.appendChild(no);
    card.appendChild(row);
    this.$log.appendChild(card);
    this.$confirmCard = card;
    this.$log.scrollTop = this.$log.scrollHeight;
  }

  /** Sau reload: kiểm tra cookie ngôn ngữ đã đổi chưa; luôn xoá marker, không chặn lời chào. */
  uiCheckLang() {
    let raw = null;
    try { raw = sessionStorage.getItem('msm_lang_pending'); } catch (_) { return; }
    if (!raw) return;
    let pending = null;
    try { pending = JSON.parse(raw); } catch (_) {}
    try {
      if (!pending || !(Date.now() - pending.ts < 600000)) return;
      if (cookie('locale') !== pending.lang) this.uiFail();
    } finally {
      try { sessionStorage.removeItem('msm_lang_pending'); } catch (_) {}
    }
  }

  greeting() {
    return 'Xin chào! Tôi có thể **tra cứu** thiết bị, hạn hiệu chuẩn, MSA và **thực hiện** nhập hiệu chuẩn, phán định, thêm máy, đổi trạng thái — mọi thao tác ghi đều chờ bạn bấm **Xác nhận**.';
  }

  contextLabel({ machineId }) { return machineId ? `• ${machineId}` : ''; }

  placeholder({ machineId }) {
    return machineId ? `Hỏi về ${machineId} hoặc ra lệnh…` : 'Nhập câu hỏi hoặc ra lệnh…';
  }

  chatBody(text, machineId, via) {
    return { message: text, page: this.ctx?.page, machine_id: machineId || this.ctx?.machineId, ...(via ? { via } : {}) };
  }

  handleEntityLink(link) {
    const mid = link.dataset.mid;
    if (!mid) return;
    this.navigateForm(mid);
    this.send(`Thông tin chi tiết máy ${mid}`, mid);
  }
}

if (!customElements.get('msm-agent-panel')) customElements.define('msm-agent-panel', MsmAgentPanel);
if (!document.querySelector('msm-agent-panel')) document.body.appendChild(document.createElement('msm-agent-panel'));
