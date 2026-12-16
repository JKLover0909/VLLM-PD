/**
 * <abnormal-agent-panel> — Khung chat AI Agent gắn vào website Abnormal System (Vanilla Web Component).
 *
 * Gắn vào website chỉ bằng 1 dòng script:
 *   <script type="module" src="http://192.84.106.81:8701/agent/panel.js"></script>
 *
 * Phần dùng chung nằm ở `web/_shared/agent-panel-base.js` (server ghép trước file này).
 */
const FORM_ID_RE = /\b(Q0202-(?:06|07)-\d{8}-\d{4})\b/g;
const MID_RE = /\b(?!(?:ISO|TCVN|IEC|ASTM|IEEE|HTTP|ERR|UTF|SHA|DC|AC|RS|KB|MB|GB)-)([A-Z]{2,6}-\d{1,6}[A-Z0-9-]*|May\d+|AGENT-[A-Z0-9-]+)\b/g;
configureLinks([{ re: FORM_ID_RE, key: 'fid' }, { re: MID_RE, key: 'mid' }]);
allowCrossOriginNav();

function navigateToForm(formId) {
  if (!formId) return;
  const ev = new CustomEvent('abnormal-agent:navigate', {
    detail: { formId },
    cancelable: true,
    bubbles: true,
    composed: true,
  });
  const handled = !window.dispatchEvent(ev);
  if (!handled) {
    const url = `/ABNORMAL/AB_PRODUCT_MKHC?formid=${encodeURIComponent(formId)}`;
    const targetPath = url.split('?')[0];
    if (location.pathname === targetPath && location.search === `?${url.split('?')[1]}`) return;
    navigateToUrl(url);
  }
}

class AbnormalAgentPanel extends AgentPanelBase {
  static config = {
    domain: 'abnormal',
    title: 'Trợ lý Sự cố MES',
    fabLabel: 'Trợ lý Sự cố',
    color: '#0284c7',
    colorDark: '#0369a1',
    storageKey: 'abnormal_agent_msgs',
    tokenKey: 'abnormal_agent_token',
    apiBase: window.ABNORMAL_AGENT_API || `${SCRIPT_URL.origin}/agent`,
    fontFamily: '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif',
  };

  pageContext() {
    const params = new URLSearchParams(location.search);
    const formId = params.get('formid') || null;
    const path = location.pathname;
    let category = 'Q0202-06';
    if (path.includes('AB_MACHINE')) {
      category = 'Q0202-07';
    }
    return { formId, category, path };
  }

  chips(formId) {
    return formId
      ? [
          [`Form ${formId} ở bước nào?`, `Form ${formId} hiện tại đang ở bước nào và do ai phụ trách?`],
          [`Ai duyệt form này?`, `Thẩm quyền duyệt của form ${formId} gồm những ai?`],
          [`Cách điền bước tiếp`, `Hướng dẫn thao tác điền thông tin bước tiếp theo cho form ${formId}`]
        ]
      : [
          ['Bản tin sự cố hôm nay', 'Tổng hợp tình hình sự cố bất thường hôm nay'],
          ['Báo cáo tồn đọng', 'Các báo cáo bất thường nào đang tồn đọng quá hạn chưa duyệt?'],
          ['Cách tạo mới báo cáo', 'Hướng dẫn các bước tạo mới một báo cáo sản phẩm bất thường'],
          ['Quy trình 7 bước', 'Tóm tắt nội dung quy trình 7 bước xử lý bất thường'],
          ['64 công đoạn', 'Mã viết tắt của các công đoạn sản xuất chính trong nhà máy']
        ];
  }

  navigateForm(formId) { navigateToForm(formId); }

  greeting() {
    return 'Xin chào. Tôi là Trợ lý AI hỗ trợ tra cứu và hướng dẫn xử lý báo cáo bất thường sản xuất. Bạn có thể tra cứu mã form, mã lot hoặc hỏi quy trình thao tác.';
  }

  contextLabel({ formId }) { return formId ? `[Form ${formId}]` : ''; }

  placeholder({ formId }) {
    return formId ? `Hỏi về phiếu ${formId}...` : 'Hỏi về báo cáo, mã lot, quy trình 7 bước...';
  }

  chatBody(text, formId, via) {
    return {
      message: text,
      form_id: formId || this.ctx?.formId || null,
      category: this.ctx?.category || 'Q0202-06',
      via: via || null,
    };
  }

  prepareAnswer(d) {
    let answer = d.answer || '';
    if (d.direct_url && !answer.includes(d.direct_url)) {
      answer += `\n\n[Mở form trực tiếp trên hệ thống](${d.direct_url})`;
    }
    return answer;
  }

  handleEntityLink(link) {
    const { fid, mid } = link.dataset;
    if (fid) {
      this.navigateForm(fid);
      this.send(`Tiến độ và thông tin phiếu ${fid}`, fid);
      return;
    }
    if (mid) this.send(`Thông tin chi tiết thiết bị ${mid}`);
  }

  stop() {
    if (!this.busy) return;
    super.stop();
    this.api('/stop', {}, new AbortController().signal).catch(() => {});
  }

  resetChat() {
    if (this.busy) return;
    this.api('/reset', {}).catch(() => {});
    this.muteContext();
    this.rotateSession();
    this.history = [];
    this.saveHistory();
    this.$log.innerHTML = '';
    const box = this.shadowRoot.querySelector('.chips');
    if (box && box.style) box.style.display = '';
    this.add('a', 'Đã làm mới cuộc trò chuyện. Bạn có thể đặt câu hỏi mới.');
    this.refreshContext();
  }

  loginTitle() { return 'Đăng nhập MES'; }
  loginHint() { return 'Sử dụng tài khoản MES để xác thực.'; }
  loginError() { return 'Đăng nhập thất bại. Kiểm tra lại thông tin.'; }
  loginSuccess(d) {
    return `Đăng nhập thành công. Xin chào ${d.user?.fullName || d.user?.username || ''}.`;
  }

  onUnauthorized() { this.renderLogin(); }

  onChatError(e) {
    if (this._stoppedNote) return;
    if (this.stopRequested || e.name === 'AbortError') {
      this._stoppedNote = true;
      this.add('sys', 'Đã dừng phản hồi.');
    } else {
      this.add('a', `Lỗi kết nối máy chủ Agent: ${e.message}`);
    }
  }
}

if (!customElements.get('abnormal-agent-panel')) {
  customElements.define('abnormal-agent-panel', AbnormalAgentPanel);
}

if (!document.querySelector('abnormal-agent-panel')) {
  document.body.appendChild(document.createElement('abnormal-agent-panel'));
}
