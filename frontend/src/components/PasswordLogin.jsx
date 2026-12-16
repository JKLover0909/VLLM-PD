import AgentRobot from "./AgentRobot.jsx";
import NeuralCore from "./NeuralCore.jsx";
import "../login.css";

import React from "react";
import { Eye, EyeOff, Loader2 } from "lucide-react";
import {
  activateAccount, changePassword, confirmPasswordReset, loginGuest, loginWithPassword,
  normalizeCode, passwordError, requestPasswordReset, validateNewPassword, insecureLanOrigin, secureLanUrl,
} from "../password-login.js";

const TEXT = {
  vi: {
    show: "Hiện mật khẩu", hide: "Ẩn mật khẩu", change: "Đổi mật khẩu",
    limited: "Bạn đã thử quá nhiều lần. Vui lòng thử lại sau.", origin: "Địa chỉ truy cập chưa được hỗ trợ.",
    network: "Không thể kết nối máy chủ. Hãy thử lại.", welcome: "Trợ lý AI nội bộ Meiko",
    cancel: "Hủy", firstLogin: "Lần đầu đăng nhập? Dùng mã nhân viên 6 số.",
    email: "Email công ty hoặc mã nhân viên", password: "Mật khẩu", signIn: "Đăng nhập",
    firstTitle: "Đặt mật khẩu mới", firstHint: "Đây là lần đăng nhập đầu tiên. Hãy đặt mật khẩu mới (tối thiểu 12 ký tự).",
    newPassword: "Mật khẩu mới", confirm: "Nhập lại mật khẩu mới", save: "Lưu và đăng nhập",
    guest: "Vào với tư cách khách", busy: "Đang xử lý…", back: "Quay lại",
    failed: "Tài khoản hoặc mật khẩu không đúng. Lần đầu đăng nhập, dùng mã nhân viên 6 số.", tooShort: "Mật khẩu mới cần ít nhất 12 ký tự.",
    tooWeak: "Không dùng mã nhân viên làm mật khẩu mới.", mismatch: "Mật khẩu nhập lại không khớp.",
    changeHint: "Nhập mật khẩu hiện tại và mật khẩu mới (tối thiểu 12 ký tự).",
    current: "Mật khẩu hiện tại", changeSave: "Lưu mật khẩu mới", changeFailed: "Mật khẩu hiện tại không đúng.",
    invalidId: "Nhập email công ty đầy đủ hoặc mã nhân viên gồm 6 chữ số.",
    pending: "Yêu cầu gửi mã đang được xử lý hoặc đã thay đổi. Kiểm tra email trước khi thử lại.",
    resend: "Gửi lại mã", retry: "Thử lại sau", seconds: "giây", changeEmail: "Đổi email hoặc mã nhân viên",
    codeInvalid: "Mã xác nhận không đúng. Kiểm tra lại mã trong email.",
    codeExpired: "Mã đã hết hạn. Hãy yêu cầu mã mới.", codeExhausted: "Đã hết lượt thử. Hãy yêu cầu mã mới.",
    codeUsed: "Mã này đã được sử dụng.", mailFailed: "Không gửi được email. Hãy thử lại; mã cũ còn hạn vẫn dùng được.",
    remaining: "Mã còn hiệu lực", resetHintConfirm: "Nhập mã 6 chữ số trong email và đặt mật khẩu mới (tối thiểu 12 ký tự).",
    forgotLink: "Quên mật khẩu?", resetTitle: "Đặt lại mật khẩu", resetSend: "Gửi mã xác thực",
    resetHint: "Mã gồm 6 chữ số sẽ được gửi tới email công ty của bạn.", resetCode: "Mã xác thực",
    resetSave: "Đổi mật khẩu", resetSent: "Nếu tài khoản hợp lệ, hãy kiểm tra email công ty và thư rác.",
    resetFailed: "Không thể cập nhật tài khoản. Vui lòng liên hệ quản trị viên.", resetDone: "Đã đổi mật khẩu. Hãy đăng nhập lại.",
    insecure: "Kết nối này không mã hóa. Hãy dùng liên kết HTTPS để đăng nhập:", resetUnavailable: "Khôi phục mật khẩu hiện chưa khả dụng. Liên hệ quản trị viên.",
    activateFailed: "Không thể đặt mật khẩu. Kiểm tra email và mật khẩu hiện tại.", forgot: "Quên mật khẩu? Liên hệ quản trị viên.",
  },
  ja: {
    show: "パスワードを表示", hide: "パスワードを隠す", change: "パスワードを変更",
    limited: "試行回数が多すぎます。しばらくしてから再試行してください。", origin: "このアクセス先は利用できません。",
    network: "サーバーに接続できません。もう一度お試しください。", welcome: "メイコーの社内AIアシスタント",
    cancel: "キャンセル", firstLogin: "初回は6桁の社員番号を入力してください。",
    email: "会社メールまたは社員番号", password: "パスワード", signIn: "ログイン",
    firstTitle: "新しいパスワードを設定", firstHint: "初回ログインです。新しいパスワード(12文字以上)を設定してください。",
    newPassword: "新しいパスワード", confirm: "新しいパスワード(確認)", save: "保存してログイン",
    guest: "ゲストとして続行", busy: "処理中…", back: "戻る",
    failed: "アカウントまたはパスワードが正しくありません。初回は6桁の社員番号を入力してください。", tooShort: "新しいパスワードは12文字以上にしてください。",
    tooWeak: "社員番号を新しいパスワードにはできません。", mismatch: "確認用パスワードが一致しません。",
    changeHint: "現在のパスワードと新しいパスワード（12文字以上）を入力してください。",
    current: "現在のパスワード", changeSave: "新しいパスワードを保存", changeFailed: "現在のパスワードが正しくありません。",
    invalidId: "会社メールまたは6桁の社員番号を入力してください。",
    pending: "送信中またはリクエスト変更済みです。メールをご確認ください。",
    resend: "コードを再送", retry: "再試行まで", seconds: "秒", changeEmail: "メール・社員番号を変更",
    codeInvalid: "コードが正しくありません。メールをご確認ください。", codeExpired: "有効期限切れです。再送してください。",
    codeExhausted: "試行回数の上限です。再送してください。", codeUsed: "使用済みのコードです。",
    mailFailed: "メールを送信できませんでした。再試行してください。有効な以前のコードは使用できます。",
    remaining: "コードの有効時間", resetHintConfirm: "メールの6桁のコードと新しいパスワード（12文字以上）を入力してください。",
    forgotLink: "パスワードを忘れた場合", resetTitle: "パスワード再設定", resetSend: "確認コードを送信",
    resetHint: "6桁のコードを会社のメールに送信します。", resetCode: "確認コード",
    resetSave: "パスワードを変更", resetSent: "登録済みの会社メールと迷惑メールフォルダをご確認ください。",
    resetFailed: "アカウントを更新できません。管理者へご連絡ください。", resetDone: "パスワードを変更しました。再度ログインしてください。",
    insecure: "この接続は暗号化されていません。HTTPS のリンクでログインしてください:", resetUnavailable: "現在パスワード再設定は利用できません。管理者へ。",
    activateFailed: "パスワードを設定できません。メールと現在のパスワードを確認してください。", forgot: "パスワードを忘れた場合は管理者へ。",
  },
};

function Secret({ label, name, text, focus }) {
  const [visible, show] = React.useState(false);
  const Icon = visible ? EyeOff : Eye;
  return <div className="login-field">
    <label htmlFor={name}>{label}</label>
    <div className="login-secret">
      <input id={name} name={name} type={visible ? "text" : "password"} required maxLength={256}
        autoFocus={focus} autoComplete={name === "password" ? "current-password" : "new-password"} />
      <button type="button" aria-label={`${visible ? text.hide : text.show}: ${label}`}
        aria-pressed={visible} onClick={() => show(!visible)}><Icon size={18}/></button>
    </div>
  </div>;
}

export function PasswordLogin({ language, motion, config, onLogin, account, onClose, onChanged, onExpired, guestEnabled }) {
  const text = TEXT[language] || TEXT.vi;
  const [step, setStep] = React.useState(account ? "change" : "login");
  const [email, setEmail] = React.useState(account?.company_email || "");
  const [error, setError] = React.useState("");
  const [notice, setNotice] = React.useState("");
  const [busy, setBusy] = React.useState(false);
  const [code, setCode] = React.useState("");
  const [now, setNow] = React.useState(Date.now);
  const [expires, setExpires] = React.useState(0);
  const [resendAt, setResendAt] = React.useState(0);
  const [retryAt, setRetryAt] = React.useState(0);
  const initial = React.useRef("");
  const login = step === "login", change = step === "change", confirm = step === "confirm";
  const setting = step === "activate" || confirm || change;
  const insecure = !config.insecure_http_allowed && insecureLanOrigin(window.location);
  const resetEnabled = config.reset_enabled && (config.insecure_http_allowed || window.location.protocol === "https:");
  const seconds = (deadline) => Math.max(0, Math.ceil((deadline - now) / 1000));
  const resendWait = seconds(resendAt), remaining = seconds(expires), retryWait = seconds(retryAt);
  React.useEffect(() => {
    if (!confirm && !retryAt) return undefined;
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [confirm, retryAt]);
  function go(next, message = "") {
    if (next !== "activate") initial.current = "";
    setStep(next); setError(""); setNotice(message); setCode(""); setRetryAt(0);
  }
  function handleError(err, fallback) {
    if (err.code === "PASSWORD_SAVED") return go("login", "resetDone");
    if (change && err.status === 401) return onExpired?.();
    setError(passwordError(err, fallback));
    if (err.retryAfter) {
      setNow(Date.now()); setRetryAt(Date.now() + err.retryAfter * 1000);
    }
  }
  async function sendCode() {
    if (busy || retryWait || (confirm && resendWait)) return;
    setBusy(true); setError(""); setNotice("");
    try {
      const result = await requestPasswordReset(email);
      const stamp = Date.now();
      setNow(stamp);
      setResendAt(stamp + (result.retry_after ?? config.reset_cooldown ?? 60) * 1000);
      setExpires(stamp + (result.expires_in ?? config.reset_ttl ?? 600) * 1000);
      go("confirm", "resetSent");
    } catch (err) { handleError(err, "resetUnavailable"); }
    finally { setBusy(false); }
  }
  async function submit(event) {
    event.preventDefault();
    if (busy || insecure || retryWait) return;
    if (!change && !/^(?:[0-9]{6}|[^\s@]+@meiko\.vn)$/i.test(email.trim())) return setError("invalidId");
    if (step === "reset") return sendCode();
    const data = new FormData(event.currentTarget);
    setBusy(true); setError(""); setNotice("");
    try {
      if (login) {
        const { employee } = await loginWithPassword(email, data.get("password"));
        onLogin(employee);
      } else {
        const password = data.get("newPassword");
        const invalid = validateNewPassword(password, data.get("confirm"));
        if (invalid) return setError(({ TOO_SHORT:"tooShort", TOO_WEAK:"tooWeak", MISMATCH:"mismatch" })[invalid]);
        if (change) {
          await changePassword(data.get("password"), password);
          onChanged();
        } else {
          const result = confirm
            ? await confirmPasswordReset(email, code, password)
            : await activateAccount(email, initial.current, password);
          onLogin(result.employee);
        }
      }
    } catch (err) {
      const key = passwordError(err);
      if (login && key === "activate") {
        initial.current = data.get("password");
        go("activate");
      } else handleError(err, change ? "changeFailed" : confirm ? "resetFailed" : setting ? "activateFailed" : "failed");
    } finally { setBusy(false); }
  }
  async function guest() {
    setBusy(true); setError("");
    try { onLogin((await loginGuest()).employee); }
    catch (err) { handleError(err, "failed"); }
    finally { setBusy(false); }
  }
  const state = busy ? "working" : error ? "error" : "ready";
  const heading = login ? "Meibook" : change ? text.change : step === "activate" ? text.firstTitle : text.resetTitle;
  const hint = login ? text.welcome : change ? text.changeHint : step === "activate" ? text.firstHint : confirm ? text.resetHintConfirm : text.resetHint;
  return <section className="login-panel agent-workspace" data-motion={String(motion)}>
    {!account && <div className="agent-presence stage"><div className="agent-stage-visual" data-robot-anchor="home">
      <NeuralCore kind="dock" state={state} motion={motion}/><AgentRobot state={state} motion={motion}/>
    </div></div>}
    <h1 id="login-title">{heading}</h1><p>{hint}</p>
    {insecure ? <p>{text.insecure} <a href={secureLanUrl(window.location)}>{secureLanUrl(window.location)}</a></p> :
    <form key={step} className="password-login" onSubmit={submit} aria-busy={busy}>
      <fieldset disabled={busy}>
        {!change && <label className="login-field">{text.email}
          <input type="text" name="email" value={email} autoFocus={!setting} readOnly={setting}
            onChange={e => { setEmail(e.target.value); setError(""); setRetryAt(0); }} required maxLength={254}
            autoComplete="username" autoCapitalize="none" spellCheck={false} placeholder="name@meiko.vn / 000123" />
        </label>}
        {login && <><Secret label={text.password} name="password" text={text}/><small>{text.firstLogin}</small></>}
        {change && <Secret label={text.current} name="password" text={text} focus/>}
        {confirm && <>
          <label className="login-field">{text.resetCode}
            <input name="code" required autoFocus inputMode="numeric" pattern="[0-9]{6}" value={code}
              autoComplete="one-time-code" onChange={e => { setCode(normalizeCode(e.target.value)); setError(""); }} />
          </label>
          <div className="login-code-actions">
            <small>{remaining ? `${text.remaining}: ${Math.floor(remaining / 60)}:${String(remaining % 60).padStart(2, "0")}` : text.codeExpired}</small>
            <button type="button" disabled={!!resendWait || !!retryWait} onClick={sendCode}>
              {text.resend}{resendWait ? ` (${resendWait}s)` : ""}
            </button>
          </div>
        </>}
        {setting && <><Secret label={text.newPassword} name="newPassword" text={text} focus={step === "activate"}/>
          <Secret label={text.confirm} name="confirm" text={text}/></>}
        {error ? <span role="alert">{text[error]}{retryWait ? ` ${text.retry} ${retryWait} ${text.seconds}.` : ""}</span>
          : notice && <span role="status">{text[notice]}</span>}
        {login && resetEnabled && <button className="login-forgot" type="button" onClick={() => go("reset")}>{text.forgotLink}</button>}
        {login && !resetEnabled && <small>{text.forgot}</small>}
        <button className="login-primary" type="submit" disabled={!!retryWait}>
          {busy && <Loader2 size={16} className="spin"/>}
          {busy ? text.busy : login ? text.signIn : change ? text.changeSave : step === "activate" ? text.save : step === "reset" ? text.resetSend : text.resetSave}
        </button>
        {login && guestEnabled && <button type="button" onClick={guest}>{text.guest}</button>}
        {confirm && <button type="button" onClick={() => go("reset")}>{text.changeEmail}</button>}
        {!login && <button type="button" onClick={account ? onClose : () => go("login")}>{account ? text.cancel : text.back}</button>}
      </fieldset>
    </form>}
    {!account && <img className="login-wordmark" src="/mkac-logo.png" alt="Meiko Automation"/>}
  </section>;
}
