/**
 * AgentPanelBase — khung chat dùng chung cho widget nhúng web của từng domain.
 *
 * File này được server ghép TRƯỚC file domain rồi trả về trong một response
 * `/agent/panel.js`, nên KHÔNG dùng cú pháp `export`. Subclass khai báo:
 *
 *   static config = { domain, title, fabLabel, color, storageKey, tokenKey, apiBase }
 *
 * và cài các hook: pageContext(), chips(id), navigateForm(id), greeting(),
 * contextId(ctx), contextLabel(ctx), placeholder(ctx), chatBody(text, id, via),
 * prepareAnswer(d), onUnauthorized(e), onChatError(e), loginTitle(), loginHint(),
 * loginSuccess(d), handleEntityLink(link), themeCss().
 *
 * Có thể override resetChat()/stop() khi domain có endpoint riêng.
 */
const SCRIPT_URL = new URL(import.meta.url);

const ICON_CHAT = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path></svg>`;
const ICON_CLOSE = `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg>`;
const ICON_EXPAND = `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="15 3 21 3 21 9"></polyline><polyline points="9 21 3 21 3 15"></polyline><line x1="21" y1="3" x2="14" y2="10"></line><line x1="3" y1="21" x2="10" y2="14"></line></svg>`;
const ICON_COMPRESS = `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="4 14 10 14 10 20"></polyline><polyline points="20 10 14 10 14 4"></polyline><line x1="14" y1="10" x2="21" y2="3"></line><line x1="3" y1="21" x2="10" y2="14"></line></svg>`;
const ICON_RESET = `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="23 4 23 10 17 10"></polyline><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"></path></svg>`;
const ICON_ATTACH = `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21.44 11.05l-9.19 9.19a6 6 0 0 1-8.49-8.49l9.19-9.19a4 4 0 0 1 5.66 5.66l-9.2 9.19a2 2 0 0 1-2.83-2.83l8.49-8.48"></path></svg>`;
const ICON_SEND = `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="22" y1="2" x2="11" y2="13"></line><polygon points="22 2 15 22 11 13 2 9 22 2"></polygon></svg>`;
const ICON_STOP = `<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor"><rect x="5" y="5" width="14" height="14" rx="2.5"></rect></svg>`;
const ICON_COPY = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path></svg>`;
const ICON_CHECK = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"></polyline></svg>`;
const ICON_THUMB_UP = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 9V5a3 3 0 0 0-3-3l-4 9v11h11.28a2 2 0 0 0 2-1.7l1.38-9a2 2 0 0 0-2-2.3zM7 22H4a2 2 0 0 1-2-2v-7a2 2 0 0 1 2-2h3"></path></svg>`;
const ICON_THUMB_DOWN = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M10 15v4a3 3 0 0 0 3 3l4-9V2H5.72a2 2 0 0 0-2 1.7l-1.38 9a2 2 0 0 0 2 2.3zm7-13h2.67A2.31 2.31 0 0 1 22 4v7a2.31 2.31 0 0 1-2.33 2H17"></path></svg>`;

/** Quy tắc link hoá do subclass đăng ký: [{ re, key: 'mid'|'fid' }]. */
let LINK_RULES = [];
function configureLinks(rules) { LINK_RULES = rules; }

function cookie(name) {
  const m = document.cookie.match(new RegExp('(?:^|; )' + name + '=([^;]*)'));
  return m ? decodeURIComponent(m[1]) : '';
}

function esc(s) {
  return String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
}

function inline(str) {
  const formatted = str
    .replace(/\*\*(.+?)\*\*/g, '<b>$1</b>')
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
  return formatted.split(/(<code>[\s\S]*?<\/code>|<a [\s\S]*?<\/a>|<[^>]+>)/g).map((chunk, i) => {
    if (i % 2 === 1) return chunk;
    let out = chunk.replace(/(https?:\/\/[^\s<)]+)/g, '<a href="$1" target="_blank" rel="noopener noreferrer">$1</a>');
    for (const rule of LINK_RULES) {
      out = out.replace(rule.re, (m) => `<span class="m-link" data-${rule.key}="${m}">${m}</span>`);
    }
    return out;
  }).join('');
}

function splitRow(line) {
  let clean = line.replace(/\\\|/g, '\u0000');
  clean = clean.replace(/`([^`]+)`/g, (_, code) => '`' + code.replace(/\|/g, '\u0001') + '`').trim();
  const trimmed = clean.replace(/^\|/, '').replace(/\|$/, '');
  return trimmed.split('|').map((c) => c.trim().replace(/\u0001/g, '|').replace(/\u0000/g, '|'));
}

const isDelim = (l) => l.includes('|') && (/^\s*\|?(?:\s*:?-+:?\s*\|)+\s*:?-+:?\s*\|?\s*$/.test(l) || /^\s*\|\s*:?-+:?\s*\|\s*$/.test(l));

/** Markdown: bảng GFM, **đậm**, `code`, liên kết mã máy, gạch đầu dòng, đoạn văn. */
function md(text) {
  text = text.replace(/[\u{1F000}-\u{1FAFF}\u2600-\u27BF\uFE0F]/gu, '');
  const codeBlocks = [];
  const safeText = text.replace(/```([\s\S]*?)```/g, (_, code) => {
    const idx = codeBlocks.length;
    codeBlocks.push(`<pre><code>${esc(code.trim())}</code></pre>`);
    return `\u0002BLOCK${idx}\u0002`;
  });
  const lines = esc(safeText).replace(/\r\n/g, '\n').split('\n');
  let html = '', inList = false;
  let i = 0;
  while (i < lines.length) {
    const raw = lines[i];
    if (raw.includes('\u0002BLOCK')) {
      if (inList) { html += '</ul>'; inList = false; }
      html += raw.replace(/\u0002BLOCK(\d+)\u0002/g, (_, idx) => codeBlocks[Number(idx)]);
      i++;
      continue;
    }
    if (raw.includes('|') && i + 1 < lines.length && isDelim(lines[i + 1])) {
      if (inList) { html += '</ul>'; inList = false; }
      const headers = splitRow(raw);
      const numCols = headers.length;
      let j = i + 2;
      const rows = [];
      while (j < lines.length && lines[j].trim() !== '' && lines[j].includes('|') && !(j + 1 < lines.length && isDelim(lines[j + 1]))) {
        const cells = splitRow(lines[j]);
        while (cells.length < numCols) cells.push('');
        rows.push(cells.slice(0, numCols));
        j++;
      }
      const ths = headers.map((h) => `<th>${inline(h)}</th>`).join('');
      const eqCols = new Set();
      headers.forEach((h, idx) => {
        if (/^(mã\s*(thiết\s*bị|máy|tb)|machine\s*id)$/i.test(h.trim())) eqCols.add(idx);
      });
      const trs = rows.map((r) => `<tr>${r.map((c, colIdx) => {
        let cellHtml = inline(c);
        const trimmed = c.trim();
        if (eqCols.has(colIdx) && trimmed && !/^(n\/a|-|chưa rõ|none)$/i.test(trimmed) && !cellHtml.includes('class="m-link"')) {
          cellHtml = `<span class="m-link" data-mid="${esc(trimmed)}">${cellHtml}</span>`;
        }
        return `<td>${cellHtml}</td>`;
      }).join('')}</tr>`).join('');
      html += `<div class="tbl-wrap"><div class="tbl-bar"><span class="tbl-lbl">Dữ liệu bảng</span><button class="btn-tbl-copy" title="Sao chép bảng (Excel/TSV)" aria-label="Sao chép">${ICON_COPY}</button></div><div class="tbl-body"><table><thead><tr>${ths}</tr></thead><tbody>${trs}</tbody></table></div></div>`;
      i = j;
      continue;
    }

    if (/^\s*(?:-{3,}|\*{3,})\s*$/.test(raw)) {
      if (inList) { html += '</ul>'; inList = false; }
      html += '<hr>';
      i++;
      continue;
    }
    const hd = raw.match(/^\s*#{1,6}\s+(.*)/);
    if (hd) {
      if (inList) { html += '</ul>'; inList = false; }
      html += `<p class="mh">${inline(hd[1].trim())}</p>`;
      i++;
      continue;
    }
    const li = raw.match(/^\s*(?:[-*•]|\d+\.)\s+(.*)/);
    if (li) {
      if (!inList) { html += '<ul>'; inList = true; }
      html += `<li>${inline(li[1])}</li>`;
      i++;
      continue;
    }
    if (inList) { html += '</ul>'; inList = false; }
    const trimmed = raw.trim();
    if (trimmed) html += `<p>${inline(trimmed)}</p>`;
    i++;
  }
  return html + (inList ? '</ul>' : '');
}

/** Trích bảng HTML thành TSV (header + các dòng, dán thẳng vào Excel/Sheets). */
function tableToTsv(tbl) {
  const cell = (el) => (el.textContent || '').replace(/\s+/g, ' ').trim();
  const head = Array.from(tbl.querySelectorAll('thead th')).map(cell).join('\t');
  const rows = Array.from(tbl.querySelectorAll('tbody tr')).map((tr) =>
    Array.from(tr.querySelectorAll('td')).map(cell).join('\t'));
  return [head, ...rows].join('\n');
}

/** Copy qua Clipboard API, fallback textarea + execCommand cho môi trường HTTP. */
async function copyText(s) {
  if (navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(s);
      return true;
    } catch (_) {}
  }
  const ta = document.createElement('textarea');
  ta.value = s;
  ta.setAttribute('readonly', '');
  ta.style.cssText = 'position:fixed;top:-1000px;opacity:0';
  document.body.appendChild(ta);
  ta.select();
  let ok = false;
  try { ok = document.execCommand('copy'); } catch (_) {}
  ta.remove();
  return ok;
}

/** Điều hướng URL chuẩn theo router của host app. */
let navCrossOrigin = false;
function allowCrossOriginNav() { navCrossOrigin = true; }
function navigateToUrl(url) {
  if (!url) return;
  let u;
  try { u = new URL(url, location.href); } catch (_) { return; }
  const same = u.origin === location.origin;
  if (!/^https?:$/.test(u.protocol) || (!same && !navCrossOrigin)) return;
  if (same && u.pathname + u.search === location.pathname + location.search) return;
  const a = document.createElement('a');
  a.href = same ? u.pathname + u.search + u.hash : u.href;
  document.body.appendChild(a);
  a.click();
  a.remove();
}

/** Đánh dấu thẻ/biểu mẫu còn chờ xử lý (chặn đổi ngôn ngữ/tải lại khi chưa xác nhận). */
function markPending(el) { if (el && el.classList) el.classList.add('pending-open'); }
function clearPending(el) { if (el && el.classList) el.classList.remove('pending-open'); }

class AgentPanelBase extends HTMLElement {
  static config = { domain: '', title: '', fabLabel: '', color: '#13a89e', colorDark: '',
                    storageKey: '', tokenKey: '', apiBase: '', fabIcon: false, fontFamily: '' };

  constructor() {
    super();
    this.attachShadow({ mode: 'open' });
    this.busy = false;
    this.abortCtrl = null;
    this.stopRequested = false;
    this.history = [];
    this.sessionId = '';
    if (this.cfg.storageKey) {
      try {
        this.sessionId = sessionStorage.getItem(`${this.cfg.storageKey}_sid`) || '';
        const saved = sessionStorage.getItem(this.cfg.storageKey);
        if (saved) this.history = JSON.parse(saved);
      } catch (_) { this.history = []; }
    }
    if (!/^[\w-]{1,64}$/.test(this.sessionId)) this.rotateSession();
  }

  newSessionId() {
    const cr = window.crypto || globalThis.crypto;
    if (!cr?.getRandomValues) return Math.random().toString(16).slice(2, 14).padEnd(12, '0');
    return [...cr.getRandomValues(new Uint8Array(6))].map((b) => b.toString(16).padStart(2, '0')).join('');
  }

  rotateSession() {
    this.sessionId = this.newSessionId();
    if (this.cfg.storageKey) try { sessionStorage.setItem(`${this.cfg.storageKey}_sid`, this.sessionId); } catch (_) {}
  }

  get cfg() { return this.constructor.config; }

  get token() { return cookie('token') || sessionStorage.getItem(this.cfg.tokenKey) || ''; }

  // --- Hooks domain ---------------------------------------------------------

  /** Ngữ cảnh màn hình hiện tại; subclass trả object riêng (vd {page, machineId}). */
  pageContext() { return {}; }

  /** Id chính của ngữ cảnh, truyền vào chips()/navigateForm(). */
  contextId(ctx) { return ctx.formId || ctx.machineId || null; }

  /** Danh sách chip gợi ý: [[label, prompt], ...]. */
  chips(_id) { return []; }

  /** Điều hướng host tới đối tượng + phát sự kiện `<domain>-agent:navigate`. */
  navigateForm(_id) {}

  /** Câu chào khi mở panel lần đầu. */
  greeting() { return 'Xin chào! Tôi có thể giúp gì cho bạn?'; }

  /** Nhãn ngữ cảnh trên header. */
  contextLabel(_ctx) { return ''; }

  /** Placeholder ô nhập. */
  placeholder(_ctx) { return 'Nhập câu hỏi hoặc ra lệnh…'; }

  /** Body POST /chat của domain. */
  chatBody(text, id, via) {
    return { message: text, ...(id ? { machine_id: id } : {}), ...(via ? { via } : {}) };
  }

  /** Chuyển response /chat thành text hiển thị. */
  prepareAnswer(d) { return d.answer || ''; }

  /** Thực thi ui_action do server trả (domain tự cài; mặc định bỏ qua). */
  runUiAction(_a) {}

  /** 401: mặc định báo lỗi; domain có thể mở form đăng nhập. */
  onUnauthorized(e) { this.add('sys', e.message); }

  /** Lỗi chat khác 401. */
  onChatError(e) {
    if (this._stoppedNote) return;
    if (this.stopRequested || e.name === 'AbortError') {
      this._stoppedNote = true;
      this.add('sys', 'Đã dừng phản hồi.');
    } else {
      this.add('sys', `${e.message}`);
    }
  }

  /** Bấm vào link mã máy/mã phiếu trong câu trả lời. */
  handleEntityLink(_link) {}

  loginTitle() { return `Đăng nhập ${this.cfg.title.replace(/^Trợ lý\s*/, '')}`; }
  loginHint() { return ''; }
  loginError() { return 'Sai tài khoản hoặc mật khẩu'; }
  loginSuccess(d) {
    const name = d.user?.fullName || d.user?.username || '';
    return `Xin chào **${name}**! Bạn cần gì?`;
  }

  /** CSS bổ sung theo domain (biến màu, font...). */
  themeCss() { return ''; }

  // --- Vòng đời ------------------------------------------------------------

  chromeCss() {
    const c = this.cfg;
    const font = c.fontFamily || "var(--font-family, 'Mulish', sans-serif)";
    return `
:host { --p:${c.color}; --p-d:${c.colorDark || c.color}; --bg:#fff; --fg:#1f2d3d; --mut:#6b7a8c; --line:#e3e8ee;
        --warn:#f59e0b; --err:#e5484d; --ok:#16a34a; font-family: ${font}; }
.fab { position: fixed; right: 24px; bottom: 24px; z-index: 10000; border: 0; border-radius: 28px;
       background: var(--p); color: #fff; padding: 12px 18px; font: 700 14px inherit; cursor: pointer;
       box-shadow: 0 6px 20px rgba(19,168,158,.35); display: flex; gap: 8px; align-items: center; }
.fab:hover { background: var(--p-d); }
.fab-icon { display: inline-flex; align-items: center; }
.panel { position: fixed; right: 24px; bottom: 84px; z-index: 10000; width: min(420px, calc(100vw - 32px));
         height: min(640px, calc(100vh - 120px)); background: var(--bg); color: var(--fg); border-radius: 14px;
         box-shadow: 0 12px 40px rgba(15,23,42,.22); display: none; flex-direction: column; overflow: hidden;
         border: 1px solid var(--line); }
.panel.open { display: flex; }
.panel.expanded { width: min(760px, calc(100vw - 32px)); }
header { background: var(--p); color: #fff; padding: 12px 14px; display: flex; align-items: center; gap: 8px; }
header .t { font-weight: 700; flex: 1; } header .ctx { font-size: 12px; opacity: .9; }
.hdr-actions { display: flex; align-items: center; gap: 4px; }
.hdr-btn { background: transparent; border: 0; color: #fff; width: 36px; height: 36px; display: inline-flex; align-items: center; justify-content: center; cursor: pointer; border-radius: 6px; padding: 0; }
.hdr-btn:hover { background: rgba(255,255,255,0.15); }
.log { flex: 1; overflow-y: auto; padding: 12px; display: flex; flex-direction: column; gap: 10px; background: #f7f9fb; }
.m { max-width: 88%; padding: 9px 12px; border-radius: 12px; font-size: 13.5px; line-height: 1.45; }
.m.has-tbl, .m:has(.tbl-wrap) { max-width: 100%; width: 100%; padding: 8px 10px; }
.m p { margin: 0 0 4px; } .m hr { border: 0; border-top: 1px solid var(--line); margin: 8px 0; } .m .mh { font-weight: 700; margin: 8px 0 2px; } .m a { color: var(--p); text-decoration: underline; } .m ul { margin: 2px 0 4px; padding-left: 18px; }
.m code { background: rgba(0,0,0,.06); padding: 0 4px; border-radius: 4px; font-size: 12px; }
.tbl-wrap { margin: 8px 0; border: 1px solid var(--line); border-radius: 8px; background: #fff; max-width: 100%; box-shadow: 0 1px 3px rgba(0,0,0,0.03); overflow: hidden; }
.tbl-bar { display: flex; align-items: center; justify-content: space-between; padding: 5px 8px; background: #f8fafc; border-bottom: 1px solid var(--line); }
.tbl-lbl { font-size: 11px; font-weight: 600; color: var(--mut); text-transform: uppercase; letter-spacing: 0.5px; }
.btn-tbl-copy { display: inline-flex; align-items: center; gap: 4px; padding: 3px 8px; font-size: 11px; font-weight: 500; background: #fff; border: 1px solid var(--line); border-radius: 5px; cursor: pointer; color: var(--fg); transition: all 0.15s ease; }
.btn-tbl-copy:hover { color: var(--p); border-color: var(--p); background: #f0fdf4; }
.tbl-body { max-height: 280px; overflow: auto; }
.tbl-body::-webkit-scrollbar { width: 5px; height: 5px; }
.tbl-body::-webkit-scrollbar-track { background: #f8fafc; border-radius: 3px; }
.tbl-body::-webkit-scrollbar-thumb { background: #cbd5e1; border-radius: 3px; }
.tbl-body::-webkit-scrollbar-thumb:hover { background: #94a3b8; }
table { width: 100%; min-width: max-content; border-collapse: separate; border-spacing: 0; font-size: 12px; }
th { position: sticky; top: 0; z-index: 2; background: #f1f5f9; color: #1e293b; font-weight: 600; padding: 8px 12px; text-align: left; border-bottom: 2px solid var(--line); white-space: nowrap; }
td { padding: 7px 12px; border-bottom: 1px solid var(--line); white-space: nowrap; color: #334155; background: #fff; }
tr:nth-child(even) td { background: #f8fafc; }
tr:hover td { background: #f1f5f9; }
.m-link { color: var(--p-d); font-weight: 600; text-decoration: underline; cursor: pointer; }
.u { align-self: flex-end; background: var(--p); color: #fff; border-bottom-right-radius: 4px; }
.a { align-self: flex-start; background: #fff; border: 1px solid var(--line); border-bottom-left-radius: 4px; }
.sys { align-self: center; color: var(--mut); font-size: 12px; }
.card { align-self: stretch; background: #fffbeb; border: 1px solid #fcd34d; border-radius: 12px; padding: 10px 12px; font-size: 13px; }
.card .h { font-weight: 700; margin-bottom: 4px; } .card details { color: var(--mut); margin: 6px 0; }
.card ol { margin: 4px 0; padding-left: 18px; font-size: 12px; }
.card .row { display: flex; gap: 8px; margin-top: 8px; }
.btn { border: 0; border-radius: 8px; padding: 7px 14px; font: 700 13px inherit; cursor: pointer; }
.ok { background: var(--p); color: #fff; } .no { background: #eef1f4; color: var(--fg); }
.card.done { background: #f0fdf4; border-color: #86efac; } .card.fail { background: #fef2f2; border-color: #fca5a5; }
.form-card { align-self: stretch; background: #fff; border: 1px solid var(--p); border-radius: 12px; padding: 12px; font-size: 13px; box-shadow: 0 4px 12px rgba(0,0,0,0.05); }
.form-card .h { font-weight: 700; color: var(--p-d); margin-bottom: 8px; font-size: 14px; border-bottom: 1px solid var(--line); padding-bottom: 6px; }
.form-fields { display: flex; flex-direction: column; gap: 8px; max-height: 280px; overflow-y: auto; padding-right: 4px; }
.form-field { display: flex; flex-direction: column; gap: 3px; }
.form-field label { font-size: 11.5px; font-weight: 600; color: var(--mut); }
.form-field input, .form-field select { border: 1px solid var(--line); border-radius: 6px; padding: 6px 8px; font: 12.5px inherit; outline: none; }
.form-field input:focus, .form-field select:focus { border-color: var(--p); }
.form-field input:disabled { background: #f1f5f9; color: #94a3b8; cursor: not-allowed; }
.form-field input.modified, .form-field select.modified { border-color: var(--p); background: #f0fdf4; }
.lk-menu { position: fixed; z-index: 10001; background: #fff; border: 1px solid var(--line); border-radius: 8px; box-shadow: 0 8px 24px rgba(0,0,0,0.12); max-height: 180px; overflow-y: auto; display: flex; flex-direction: column; font-size: 12px; }
.lk-item { padding: 6px 10px; cursor: pointer; border-bottom: 1px solid #f1f5f9; color: var(--fg); }
.lk-item:hover, .lk-item.active { background: #f0fdf4; color: var(--p-d); }
.form-err { color: var(--err); font-size: 11px; margin-top: 2px; }
.form-card .row { display: flex; gap: 8px; margin-top: 10px; }
.chips { display: flex; flex-wrap: wrap; gap: 6px; padding: 8px 12px 0; background: #fff; }
.chip { border: 1px solid var(--line); background: #fff; border-radius: 14px; padding: 4px 10px; font-size: 12px; cursor: pointer; color: var(--fg); }
.chip:hover { border-color: var(--p); color: var(--p-d); }
.drop { outline: 2px dashed var(--p); outline-offset: -6px; }
form { padding: 8px 12px 12px; background: #fff; }
.input-card { display: flex; align-items: flex-end; gap: 6px; padding: 5px 8px; background: #f8fafc; border: 1.5px solid var(--line); border-radius: 14px; transition: border-color .2s ease, box-shadow .2s ease, background .2s ease; width: 100%; box-sizing: border-box; }
.input-card:focus-within { background: #fff; border-color: var(--p); box-shadow: 0 0 0 3px rgba(19,168,158,.15); }
.att { display: inline-flex; align-items: center; justify-content: center; width: 32px; height: 32px; cursor: pointer; color: var(--mut); border-radius: 8px; padding: 0; flex-shrink: 0; transition: color .15s, background .15s; }
.att:hover { background: rgba(0,0,0,.05); color: var(--p); }
textarea { flex: 1; resize: none; border: 0; outline: none; background: transparent; padding: 6px 4px; font: 13.5px inherit; color: var(--fg); height: 22px; min-height: 22px; max-height: 120px; line-height: 1.45; box-sizing: content-box; }
textarea::placeholder { color: #94a3b8; }
.btn-send { display: inline-flex; align-items: center; justify-content: center; width: 32px; height: 32px; background: var(--p); color: #fff; border: 0; border-radius: 8px; cursor: pointer; padding: 0; transition: all .15s ease; flex-shrink: 0; }
.btn-send:hover { background: var(--p-d); }
.btn-send:disabled { opacity: .35; cursor: not-allowed; background: #94a3b8; }
.cursor { display: inline-block; width: 2px; height: 14px; background: var(--p); animation: blinkCursor .8s infinite; margin-left: 2px; vertical-align: text-bottom; }
@keyframes blinkCursor { 0%, 100% { opacity: 1; } 50% { opacity: 0; } }
.typing { display: inline-flex; align-items: center; gap: 5px; padding: 7px 12px; background: #fff; border: 1px solid var(--line); border-radius: 12px; align-self: flex-start; color: var(--mut); font-size: 12px; box-shadow: 0 2px 6px rgba(0,0,0,0.03); }
.typing .dots { display: inline-flex; align-items: center; gap: 3px; }
.typing .dot { width: 5px; height: 5px; background: var(--p); border-radius: 50%; display: inline-block; animation: pulseDot 1.4s infinite ease-in-out both; }
.typing .dot:nth-child(1) { animation-delay: -0.32s; }
.typing .dot:nth-child(2) { animation-delay: -0.16s; }
.typing .status-txt { margin-left: 4px; font-weight: 500; }
@keyframes pulseDot {
  0%, 80%, 100% { transform: scale(0.6); opacity: 0.4; }
  40% { transform: scale(1.1); opacity: 1; }
}
.steps { font-size: 11px; color: var(--mut); margin: 3px 0 6px; padding: 2px 4px; align-self: flex-start; }
.steps-sum { cursor: pointer; user-select: none; outline: none; font-weight: 500; }
.steps-sum:focus-visible { outline: 2px solid var(--p); outline-offset: 2px; }
.steps-sum:hover { color: var(--fg); }
.steps-ul { margin: 4px 0 2px 14px; padding: 0; line-height: 1.4; }
.steps-ul li { margin-bottom: 2px; }
.pills { display: flex; flex-wrap: wrap; gap: 6px; margin: 4px 0 8px; }
.pill { font-size: 12px; font-family: inherit; color: var(--fg); background: #fff; border: 1px solid var(--line); border-radius: 14px; padding: 6px 12px; min-height: 38px; min-width: 80px; box-sizing: border-box; display: inline-flex; align-items: center; justify-content: center; cursor: pointer; line-height: 1.2; box-shadow: 0 1px 3px rgba(0,0,0,0.03); }
.pill:hover { border-color: var(--p); background: #f0fdfa; color: var(--p-d); }
.login { padding: 16px; display: flex; flex-direction: column; gap: 8px; }
.login input { border: 1px solid var(--line); border-radius: 8px; padding: 8px 10px; font: 13.5px inherit; }
.login-hint { font-size: 12px; color: var(--mut); margin: 0; }
@media (max-width: 480px) {
  .panel { right: 0; bottom: 0; width: 100vw; height: 90vh; border-radius: 16px 16px 0 0; }
  .panel.expanded { width: 100vw; }
  .fab.open { display: none; }
}
.fb { align-self: flex-start; display: inline-flex; gap: 4px; margin-top: -5px; }
.fb-btn { display: inline-flex; align-items: center; justify-content: center; width: 24px; height: 24px; padding: 0; background: transparent; border: 0; border-radius: 6px; color: var(--mut); cursor: pointer; transition: color .15s, background .15s; }
.fb-btn:not(:disabled):hover { color: var(--p); background: rgba(0,0,0,.05); }
.fb-btn.active { color: var(--p); }
.fb-btn:disabled { cursor: default; }
.fb-btn:disabled:not(.active) { opacity: .45; }
`;
  }

  connectedCallback() {
    const c = this.cfg;
    this.shadowRoot.innerHTML = `<style>${this.chromeCss()}${this.themeCss()}</style>
      <button class="fab" part="fab" aria-label="${esc(c.title)}">${c.fabIcon ? `<span class="fab-icon">${ICON_CHAT}</span>` : ''}<span class="fab-txt">${esc(c.fabLabel)}</span></button>
      <section class="panel" role="dialog" aria-label="${esc(c.title)}">
        <header>
          <span class="t">${esc(c.title)}</span>
          <span class="ctx"></span>
          <div class="hdr-actions">
            <button class="hdr-btn btn-reset" title="Bắt đầu lại" aria-label="Bắt đầu lại">${ICON_RESET}</button>
            <button class="hdr-btn btn-expand" title="Mở rộng" aria-label="Mở rộng">${ICON_EXPAND}</button>
            <button class="hdr-btn btn-close" title="Đóng" aria-label="Đóng">${ICON_CLOSE}</button>
          </div>
        </header>
        <div class="log"></div><div class="chips"></div>
        <form><div class="input-card"><label class="att" title="Đính kèm chứng chỉ / biên bản (hoặc kéo-thả file vào khung chat)" aria-label="Đính kèm file">${ICON_ATTACH}<input type="file" multiple hidden></label><textarea rows="1"></textarea>
        <button class="btn-send" type="submit" title="Gửi" aria-label="Gửi" disabled>${ICON_SEND}</button></div></form>
      </section>`;
    const $ = (s) => this.shadowRoot.querySelector(s);
    this.$log = $('.log'); this.$panel = $('.panel'); this.$ta = $('textarea');
    this.$log.onclick = (e) => {
      const copyBtn = e.target.closest('.btn-tbl-copy');
      if (copyBtn) {
        const wrap = copyBtn.closest('.tbl-wrap');
        const tbl = wrap?.querySelector('table');
        if (tbl) {
          const tsv = tableToTsv(tbl);
          copyText(tsv).then((ok) => {
            if (ok) {
              copyBtn.innerHTML = ICON_CHECK;
              setTimeout(() => { copyBtn.innerHTML = ICON_COPY; }, 1500);
            }
          });
        }
        return;
      }
      const link = e.target.closest('.m-link');
      if (link) this.handleEntityLink(link);
    };
    $('.fab').onclick = () => this.toggle();
    $('.btn-reset').onclick = () => this.resetChat();
    $('.btn-expand').onclick = () => this.toggleExpand();
    $('.btn-close').onclick = () => this.toggle(false);
    const btnSendEl = $('.btn-send');
    btnSendEl.onclick = (e) => {
      if (this.busy) {
        e.preventDefault();
        e.stopPropagation();
        this.stop();
      }
    };
    $('form').onsubmit = (e) => {
      e.preventDefault();
      if (this.busy) this.stop();
      else this.send(this.$ta.value);
    };
    const autoResize = () => {
      this.$ta.style.height = 'auto';
      const newH = Math.min(this.$ta.scrollHeight, 120);
      this.$ta.style.height = (newH > 22 ? newH : 22) + 'px';
      const btnSend = this.shadowRoot.querySelector('.btn-send');
      if (btnSend && !this.busy) btnSend.disabled = !this.$ta.value.trim();
    };
    this.$ta.oninput = autoResize;
    this._autoResize = autoResize;
    this.$ta.onkeydown = (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); this.send(this.$ta.value); } };
    const rc = () => this.refreshContext();
    window.addEventListener('popstate', rc);
    window.addEventListener('hashchange', rc);
    window.addEventListener('agent:locationchange', rc);
    if (typeof history !== 'undefined' && !history.__agentCtxHooked) {
      history.__agentCtxHooked = 1;
      const fire = () => window.dispatchEvent(new CustomEvent('agent:locationchange'));
      for (const k of ['pushState', 'replaceState']) {
        const fn = history[k];
        if (typeof fn === 'function') history[k] = function () { const r = fn.apply(this, arguments); fire(); return r; };
      }
    }
    $('.att input').onchange = (e) => { this.uploadFiles([...e.target.files]); e.target.value = ''; };
    this.$panel.addEventListener('dragover', (e) => { e.preventDefault(); this.$panel.classList.add('drop'); });
    this.$panel.addEventListener('dragleave', () => this.$panel.classList.remove('drop'));
    this.$panel.addEventListener('drop', (e) => { e.preventDefault(); this.$panel.classList.remove('drop'); this.uploadFiles([...e.dataTransfer.files]); });
    // Host gọi panel: window.dispatchEvent(new CustomEvent('<domain>-agent:ask', {detail:{text, machineId|formId}}))
    window.addEventListener(`${c.domain}-agent:ask`, (e) => {
      this.toggle(true);
      const detail = e.detail || {};
      this.send(detail.text || '', detail.machineId ?? detail.formId ?? null);
    });
  }

  toggle(force) {
    const open = force ?? !this.$panel.classList.contains('open');
    this.$panel.classList.toggle('open', open);
    const fab = this.shadowRoot.querySelector('.fab');
    const fabIcon = this.shadowRoot.querySelector('.fab-icon');
    if (fab) fab.classList.toggle('open', open);
    if (fabIcon) fabIcon.innerHTML = open ? ICON_CLOSE : ICON_CHAT;
    if (open) {
      this.refreshContext();
      if (!this.token) this.renderLogin();
      else if (!this.$log.childElementCount) {
        if (this.history.length) this.history.forEach((m) => this.add(m.kind, m.text, false));
        else this.add('a', this.greeting());
      }
      this.$ta.focus();
    }
  }

  toggleExpand() {
    const expanded = this.$panel.classList.toggle('expanded');
    const btn = this.shadowRoot.querySelector('.btn-expand');
    if (btn) {
      btn.innerHTML = expanded ? ICON_COMPRESS : ICON_EXPAND;
      btn.title = expanded ? 'Thu gọn' : 'Mở rộng';
      btn.setAttribute('aria-label', expanded ? 'Thu gọn' : 'Mở rộng');
    }
  }

  resetChat() {
    if (this.busy) return;
    this.api('/reset', {}).catch(() => {});
    this.muteContext();
    this.rotateSession();
    this.history = [];
    this.saveHistory();
    this.$log.innerHTML = '';
    this.add('a', this.greeting());
    const box = this.shadowRoot.querySelector('.chips');
    if (box && box.style) box.style.display = '';
    this.refreshContext();
  }

  clearHistory() { this.resetChat(); }

  stop() {
    if (!this.busy) return;
    this.stopRequested = true;
    if (this.abortCtrl) this.abortCtrl.abort();
    if (!this._stoppedNote) {
      this._stoppedNote = true;
      this.add('sys', 'Đã dừng phản hồi.');
    }
  }

  /** Sau "Bắt đầu lại": bỏ gắn máy/phiếu của trang hiện tại cho tới khi URL đổi. */
  muteContext() { this._muteKey = location.pathname + location.search; }

  refreshContext() {
    const ctx = this.pageContext();
    if (this._muteKey != null) {
      if (this._muteKey === location.pathname + location.search) { ctx.machineId = null; ctx.formId = null; }
      else this._muteKey = null;
    }
    this.ctx = ctx;
    const id = this.contextId(ctx);
    const ctxEl = this.shadowRoot?.querySelector('.ctx');
    if (ctxEl) ctxEl.textContent = this.contextLabel(ctx);
    const chips = this.chips(id);
    const box = this.shadowRoot?.querySelector('.chips');
    const hasU = this.$log && this.$log.querySelectorAll && this.$log.querySelectorAll('.m.u').length > 0;
    if (box) {
      if (box.style) box.style.display = hasU ? 'none' : '';
      box.innerHTML = chips.map((c) => {
        const [label, prompt] = Array.isArray(c) ? c : [c, c];
        return `<button class="chip" data-prompt="${esc(prompt)}">${esc(label)}</button>`;
      }).join('');
      box.querySelectorAll('.chip').forEach((b) => (b.onclick = () => this.send(b.dataset.prompt)));
    }
    if (this.$ta) this.$ta.placeholder = this.placeholder(ctx);
  }

  renderLogin() {
    const hint = this.loginHint();
    this.$log.innerHTML = `<div class="login"><b>${esc(this.loginTitle())}</b>
      ${hint ? `<p class="login-hint">${esc(hint)}</p>` : ''}
      <input name="u" placeholder="Tài khoản"><input name="p" type="password" placeholder="Mật khẩu">
      <button class="btn ok">Đăng nhập</button><span class="sys"></span></div>`;
    const box = this.$log.querySelector('.login');
    box.querySelector('button').onclick = async () => {
      const u = box.querySelector('[name=u]').value.trim();
      const p = box.querySelector('[name=p]').value.trim();
      if (!u || !p) return;
      try {
        const r = await fetch(`${this.cfg.apiBase}/login`, { method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ username: u, password: p }) });
        if (!r.ok) { box.querySelector('.sys').textContent = this.loginError(); return; }
        const d = await r.json();
        sessionStorage.setItem(this.cfg.tokenKey, d.token);
        this.$log.innerHTML = '';
        this.add('a', this.loginSuccess(d));
        this.refreshContext();
      } catch (err) {
        box.querySelector('.sys').textContent = `Lỗi kết nối: ${err.message}`;
      }
    };
  }

  add(kind, text, save = true) {
    const div = document.createElement('div');
    div.className = `m ${kind}`;
    const html = kind === 'u' ? esc(text) : md(text);
    if (html.includes('tbl-wrap')) div.classList.add('has-tbl');
    div.innerHTML = html;
    this.$log.appendChild(div);
    this.$log.scrollTop = this.$log.scrollHeight;
    if (save && this.cfg.storageKey && (kind === 'u' || kind === 'a')) {
      this.history.push({ kind, text });
      this.saveHistory();
    }
    return div;
  }

  saveHistory() {
    if (!this.cfg.storageKey) return;
    try {
      sessionStorage.setItem(this.cfg.storageKey, JSON.stringify(this.history));
    } catch (_) {}
  }

  async api(path, body, signal) {
    const r = await fetch(`${this.cfg.apiBase}${path}`, { method: 'POST',
      signal: signal || this.abortCtrl?.signal,
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${this.token}` }, body: JSON.stringify({ session_id: this.sessionId, ...(body || {}) }) });
    if (r.status === 401) { sessionStorage.removeItem(this.cfg.tokenKey); const err = new Error('Phiên đăng nhập hết hạn — vui lòng đăng nhập lại'); err.status = 401; throw err; }
    const d = await r.json().catch(() => ({}));
    if (!r.ok) {
      const msg = typeof d.detail === 'string' ? d.detail : (d.detail?.message || d.message || `HTTP ${r.status}`);
      const err = new Error(msg);
      err.data = d;
      err.status = r.status;
      throw err;
    }
    return d;
  }

  async uploadFiles(files) {
    for (const f of files) {
      const note = this.add('sys', `Đang tải lên ${f.name}…`);
      try {
        const fd = new FormData(); fd.append('file', f); fd.append('session_id', this.sessionId);
        const r = await fetch(`${this.cfg.apiBase}/upload`, { method: 'POST', headers: { Authorization: `Bearer ${this.token}` }, body: fd });
        const d = await r.json();
        if (!r.ok) throw new Error(d.detail || `HTTP ${r.status}`);
        note.innerHTML = md(`**${f.name}** đã tải lên — sẽ đính kèm vào thao tác hiệu chuẩn/phán định kế tiếp.`);
      } catch (e) { note.textContent = `Tải lên ${f.name} thất bại: ${e.message}`; }
    }
  }

  /** Tương thích tên cũ của MSM. */
  upload(files) { return this.uploadFiles(files); }

  async streamAnswer(fullText) {
    const div = document.createElement('div');
    div.className = 'm a';
    this.$log.appendChild(div);

    const words = (fullText || '').split(/(\s+)/);
    let current = '';
    const cursor = document.createElement('span');
    cursor.className = 'cursor';

    const delay = Math.max(6, Math.min(20, 1400 / (words.length || 1)));

    for (let i = 0; i < words.length; i++) {
      if (this.stopRequested) break;
      current += words[i];
      div.innerHTML = md(current);
      div.appendChild(cursor);
      this.$log.scrollTop = this.$log.scrollHeight;
      await new Promise((r) => setTimeout(r, delay));
    }
    cursor.remove();
    div.innerHTML = md(this.stopRequested ? current : fullText);
    if (!this.stopRequested && fullText.includes('|') && div.querySelector('.tbl-wrap')) {
      div.classList.add('has-tbl');
      const tblWrap = div.querySelector('.tbl-wrap');
      if (tblWrap) tblWrap.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
    this.$log.scrollTop = this.$log.scrollHeight;
    if (this.cfg.storageKey) {
      this.history.push({ kind: 'a', text: fullText });
      this.saveHistory();
    }
    return div;
  }

  async send(text, id, via) {
    text = (text || '').trim();
    if (!text || this.busy) return;
    this.refreshContext();
    this.$ta.value = '';
    if (this._autoResize) this._autoResize();
    this.add('u', text);
    const box = this.shadowRoot.querySelector('.chips');
    if (box && box.style) box.style.display = 'none';
    this.busy = true;
    this.stopRequested = false;
    this.abortCtrl = new AbortController();
    const btnSend = this.shadowRoot.querySelector('.btn-send');
    if (btnSend) {
      btnSend.innerHTML = ICON_STOP;
      btnSend.title = 'Dừng';
      btnSend.setAttribute('aria-label', 'Dừng');
      btnSend.disabled = false;
    }
    const typing = document.createElement('div');
    typing.className = 'typing';
    typing.innerHTML = '<span class="dots"><span class="dot"></span><span class="dot"></span><span class="dot"></span></span><span class="status-txt">Đang phân tích câu hỏi…</span>';
    this.$log.appendChild(typing);
    this.$log.scrollTop = this.$log.scrollHeight;

    const statusEl = typing.querySelector('.status-txt');
    const t1 = setTimeout(() => { if (statusEl) statusEl.textContent = 'Đang tra cứu dữ liệu…'; }, 1200);
    const t2 = setTimeout(() => { if (statusEl) statusEl.textContent = 'Đang tổng hợp câu trả lời…'; }, 3200);

    const cleanupTyping = () => {
      clearTimeout(t1);
      clearTimeout(t2);
      typing.remove();
    };

    try {
      const d = await this.api('/chat', this.chatBody(text, id, via));
      cleanupTyping();
      const answerDiv = await this.streamAnswer(this.prepareAnswer(d));
      if (d.message_id) this.renderFeedback(answerDiv, d.message_id);
      if (!this.stopRequested) {
        if (d.steps && d.steps.length) {
          this.renderSteps(d.steps);
        }
        if (d.pills && d.pills.length) {
          this.renderPills(d.pills);
        }
        if (d.ui_action) this.runUiAction(d.ui_action);
        else if (d.nav && d.nav.url) {
          navigateToUrl(d.nav.url);
        }
        (d.forms || []).forEach((f) => this.form(f));
        (d.pending || []).forEach((p) => this.card(p));
      }
    } catch (e) {
      cleanupTyping();
      if (e.status === 401) this.onUnauthorized(e);
      else this.onChatError(e);
    } finally {
      this.busy = false;
      this.stopRequested = false;
      this._stoppedNote = false;
      this.abortCtrl = null;
      if (btnSend) {
        btnSend.innerHTML = ICON_SEND;
        btnSend.title = 'Gửi';
        btnSend.setAttribute('aria-label', 'Gửi');
        btnSend.disabled = !this.$ta.value.trim();
      }
      if (this._autoResize) this._autoResize();
      if (this.$ta && this.$ta.focus) this.$ta.focus();
    }
  }

  renderSteps(steps) {
    const details = document.createElement('details');
    details.className = 'steps';
    details.innerHTML = `<summary class="steps-sum">[Chi tiết xử lý]</summary><ul class="steps-ul">${steps.map((s) => `<li>${esc(s)}</li>`).join('')}</ul>`;
    this.$log.appendChild(details);
    this.$log.scrollTop = this.$log.scrollHeight;
  }

  renderPills(pills) {
    const div = document.createElement('div');
    div.className = 'pills';
    div.innerHTML = pills.map((p) => `<button type="button" class="pill" data-p="${esc(p)}">${esc(p)}</button>`).join('');
    div.onclick = (e) => {
      const btn = e.target.closest('.pill');
      if (btn && btn.dataset.p) this.send(btn.dataset.p, null, 'pill');
    };
    this.$log.appendChild(div);
    this.$log.scrollTop = this.$log.scrollHeight;
  }

  renderFeedback(answerDiv, messageId) {
    const row = document.createElement('div');
    row.className = 'fb';
    row.innerHTML = `<button type="button" class="fb-btn" data-score="1" aria-label="Hữu ích" title="Hữu ích">${ICON_THUMB_UP}</button><button type="button" class="fb-btn" data-score="-1" aria-label="Chưa tốt" title="Chưa tốt">${ICON_THUMB_DOWN}</button>`;
    row.onclick = async (e) => {
      const btn = e.target.closest('.fb-btn');
      if (!btn || btn.disabled) return;
      const [up, down] = row.querySelectorAll('.fb-btn');
      up.disabled = down.disabled = true;
      btn.classList.add('active');
      try {
        await this.api('/feedback', { message_id: messageId, score: Number(btn.dataset.score) });
      } catch (_) {
        btn.classList.remove('active');
        up.disabled = down.disabled = false;
      }
    };
    answerDiv.insertAdjacentElement('afterend', row);
    this.$log.scrollTop = this.$log.scrollHeight;
  }

  card(p) {
    const div = document.createElement('div');
    div.className = 'card';
    div.innerHTML = `<div class="h">Chờ xác nhận: ${esc(p.summary)}</div>
      <details><summary>Chi tiết thao tác sẽ thực hiện (${p.api_chain.length})</summary><ol>${p.api_chain.map((s) => `<li>${esc((s || '').split(' — ').pop() || s)}</li>`).join('')}</ol></details>
      <div class="row"><button class="btn ok">Xác nhận</button><button class="btn no">Huỷ</button></div>`;
    const [ok, no] = div.querySelectorAll('button');
    ok.onclick = async () => {
      ok.disabled = no.disabled = true; ok.textContent = 'Đang thực hiện…';
      try {
        const d = await this.api('/confirm', { action_id: p.action_id });
        clearPending(div);
        div.classList.add(d.result?.ok ? 'done' : 'fail');
        div.querySelector('.row').innerHTML = d.result?.ok ? 'Đã thực hiện & kiểm chứng' : 'Thất bại — xem chi tiết bên dưới';
        this.add('a', d.answer);
        if (d.result?.ok) window.dispatchEvent(new CustomEvent(`${this.cfg.domain}-agent:data-changed`, { detail: { machineId: p.machineId, kind: p.kind } }));
      } catch (e) { this.add('sys', `${e.message}`); ok.disabled = no.disabled = false; ok.textContent = 'Xác nhận'; }
    };
    no.onclick = async () => {
      await this.api('/cancel', { action_id: p.action_id }).catch(() => {});
      clearPending(div);
      div.querySelector('.row').innerHTML = '<span class="sys">Đã huỷ — không ghi gì.</span>';
    };
    this.$log.appendChild(div);
    markPending(div);
    this.$log.scrollTop = this.$log.scrollHeight;
  }

  form(f) {
    const div = document.createElement('div');
    div.className = 'form-card';
    const init = f.initial || {};
    const initMap = new Map();
    (f.fields || []).forEach((field) => initMap.set(field.name, String(init[field.name] ?? '')));

    const checkDiff = (inp, name) => {
      const initialVal = initMap.get(name) ?? '';
      const currentVal = String(inp.value ?? '');
      if (currentVal !== initialVal) {
        inp.classList.add('modified');
      } else {
        inp.classList.remove('modified');
      }
    };

    const updateMenuPos = (menu, inp) => {
      const rect = inp.getBoundingClientRect();
      menu.style.top = (rect.bottom + 2) + 'px';
      menu.style.left = rect.left + 'px';
      menu.style.width = rect.width + 'px';
    };

    const closeMenu = () => {
      const m = this.shadowRoot.querySelector('.lk-menu');
      if (m) m.remove();
    };

    const fieldsHtml = (f.fields || []).map((field) => {
      const val = init[field.name] ?? '';
      const req = field.required ? ' *' : '';
      const dis = field.readonly ? 'disabled' : '';
      let inputHtml = '';
      if (field.source) {
        inputHtml = `<input type="text" name="${esc(field.name)}" value="${esc(val)}" autocomplete="off" ${dis}>`;
      } else if (field.type === 'select') {
        const opts = (field.options || []).map((opt) => {
          const lbl = (field.option_labels && field.option_labels[opt]) || opt;
          const sel = String(val) === String(opt) ? 'selected' : '';
          return `<option value="${esc(opt)}" ${sel}>${esc(lbl)}</option>`;
        }).join('');
        inputHtml = `<select name="${esc(field.name)}" ${dis}>${opts}</select>`;
      } else if (field.type === 'int') {
        inputHtml = `<input type="number" step="1" name="${esc(field.name)}" value="${esc(val)}" ${dis}>`;
      } else if (field.type === 'date') {
        inputHtml = `<input type="date" name="${esc(field.name)}" value="${esc(val)}" ${dis}>`;
      } else {
        inputHtml = `<input type="text" name="${esc(field.name)}" value="${esc(val)}" ${dis}>`;
      }
      return `<div class="form-field" data-name="${esc(field.name)}"><label>${esc(field.label)}${req}</label>${inputHtml}<span class="form-err"></span></div>`;
    }).join('');

    div.innerHTML = `<div class="h">${esc(f.title || 'Biểu mẫu')}</div>
      <div class="form-fields">${fieldsHtml}</div>
      <div class="row"><button class="btn ok submit-btn">${esc(f.submit_label || 'Xem trước')}</button><button class="btn no cancel-btn">${esc(f.cancel_label || 'Huỷ')}</button></div>`;

    div.querySelectorAll('input, select').forEach((inp) => {
      const name = inp.getAttribute('name');
      if (!name) return;
      inp.addEventListener('input', () => checkDiff(inp, name));
      inp.addEventListener('change', () => checkDiff(inp, name));
    });

    if (this.$panel) {
      this.$panel.addEventListener('scroll', closeMenu, true);
    }

    const onOutsideClick = (e) => {
      const m = this.shadowRoot.querySelector('.lk-menu');
      if (!m) return;
      const path = e.composedPath ? e.composedPath() : [];
      const inside = m.contains(e.target) || path.includes(m);
      if (!inside) closeMenu();
    };
    window.addEventListener('click', onOutsideClick, true);

    (f.fields || []).forEach((field) => {
      if (!field.source || field.readonly) return;
      const inp = div.querySelector(`input[name="${field.name}"]`);
      if (!inp) return;

      let timer = null;
      inp.addEventListener('input', () => {
        clearTimeout(timer);
        const val = inp.value;
        timer = setTimeout(async () => {
          try {
            const res = await this.api('/lookup', { kind: field.source, q: val });
            closeMenu();
            if (!Array.isArray(res) || res.length === 0) return;
            const menu = document.createElement('div');
            menu.className = 'lk-menu';
            res.forEach((item) => {
              const itemEl = document.createElement('div');
              itemEl.className = 'lk-item';
              itemEl.innerHTML = esc(item.label || item.value);
              itemEl.onclick = (e) => {
                e.stopPropagation();
                inp.value = item.value;
                checkDiff(inp, field.name);
                menu.remove();
              };
              menu.appendChild(itemEl);
            });
            this.shadowRoot.appendChild(menu);
            updateMenuPos(menu, inp);
          } catch (_) {
            closeMenu();
          }
        }, 250);
      });

      inp.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') closeMenu();
      });
    });

    const sub = div.querySelector('.submit-btn');
    const can = div.querySelector('.cancel-btn');

    const cleanup = () => {
      closeMenu();
      window.removeEventListener('click', onOutsideClick, true);
      if (this.$panel) this.$panel.removeEventListener('scroll', closeMenu, true);
    };

    sub.onclick = async () => {
      div.querySelectorAll('.form-err').forEach((el) => (el.textContent = ''));
      const values = {};
      div.querySelectorAll('input, select').forEach((inp) => {
        const name = inp.getAttribute('name');
        if (!name) return;
        let v = inp.value;
        if (inp.type === 'number' && v !== '') v = parseInt(v, 10);
        values[name] = v;
      });
      sub.disabled = can.disabled = true;
      sub.textContent = 'Đang xử lý…';
      try {
        const res = await this.api('/form', { kind: f.kind, values, action_id: f.action_id });
        cleanup();
        div.remove();
        clearPending(div);
        if (res.pending) this.card(res.pending);
      } catch (err) {
        sub.disabled = can.disabled = false;
        sub.textContent = f.submit_label || 'Xem trước';
        const errs = err.data?.detail?.errors || err.data?.errors || {};
        let hasFieldErr = false;
        for (const [k, msg] of Object.entries(errs)) {
          const fRow = div.querySelector(`[data-name="${k}"] .form-err`);
          if (fRow) { fRow.textContent = msg; hasFieldErr = true; }
        }
        if (!hasFieldErr) {
          const generalMsg = err.data?.detail?.message || err.message;
          this.add('sys', generalMsg);
        }
      }
    };

    can.onclick = () => {
      cleanup();
      clearPending(div);
      div.remove();
    };
    this.$log.appendChild(div);
    markPending(div);
    this.$log.scrollTop = this.$log.scrollHeight;
  }
}
