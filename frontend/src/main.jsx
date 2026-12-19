import React, { StrictMode, Suspense, lazy, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import "./styles.css";
import "./robot.css";
import "./intro.css";
import IntroSplash from "./components/IntroSplash.jsx";
import { PasswordLogin } from "./components/PasswordLogin.jsx";
import ChatWorkspace from "./chat/ChatWorkspace.jsx";
import { clearDraft } from "./session-draft.js";
import { clearChatStore } from "./chat/chat-store.js";
import { clearWorkStore, WORK_MODEL_KEY } from "./chat/work-helpers.js";
import { applyTheme, nextTheme, storedTheme } from "./theme-preference.js";
import { readStoredSurface, resolveInitialSurface, writeStoredSurface } from "./surface.js";
import { resolveQaSurveyRoute } from "./qa-survey-route.js";
import { isExternalSource, previewParams } from "./source-preview.js";
import { loginGuest, logoutPasswordSession, restorePasswordSession } from "./password-login.js";

const Admin = lazy(() => import("./admin/Admin.jsx"));
const adminRoute = /^\/admin\/?$/.test(location.pathname);
const Survey = lazy(() => import("./components/QaSurveyApp.jsx"));
const EMPLOYEE = "meibook-mkac-employee";
const GUEST = "000000";

function preference(key) {
  try { return localStorage.getItem(key); } catch { return null; }
}
function remember(key, value) {
  try {
    if (value == null) localStorage.removeItem(key);
    else localStorage.setItem(key, value);
  } catch { /* Preferences are optional. */ }
}
async function getJson(path, signal) {
  const res = await fetch(path, { signal, cache: "no-store" });
  if (!res.ok) {
    const error = new Error(`HTTP ${res.status}`);
    error.status = res.status;
    throw error;
  }
  return res.json();
}
async function restoreEmployee() {
  try { return (await restorePasswordSession()).employee; }
  catch (error) {
    if (error.status !== 401) throw error;
    if (preference("meibook-guest") === "1") return (await loginGuest()).employee;
    return null;
  }
}
function PasswordDialog({ employee, language, config, onClose, onChanged, onExpired }) {
  const ref = useRef(null);
  useEffect(() => {
    const dialog = ref.current;
    dialog.showModal();
    return () => dialog.close();
  }, []);
  return <dialog ref={ref} className="password-dialog" aria-labelledby="login-title" onCancel={onClose}>
    <PasswordLogin account={employee} language={language} config={config} onClose={onClose} onChanged={onChanged} onExpired={onExpired}/>
  </dialog>;
}

function App() {
  const [theme, setTheme] = useState(storedTheme);
  const [language, setLanguage] = useState(() => preference("meibook-language") === "ja" ? "ja" : "vi");
  const [motion, setMotion] = useState(() => preference("meibook-motion") !== "off");
  const [employee, setEmployee] = useState(null);
  const [config, setConfig] = useState(null);
  const [problem, setProblem] = useState("");
  const [retry, setRetry] = useState(0);
  const [changing, setChanging] = useState(false);
  const [access, setAccess] = useState(null);
  useEffect(() => {
    setAccess(null);
    if (!employee || employee.id === GUEST || employee.initial_password) return;
    const controller = new AbortController();
    getJson("/admin/api/me", controller.signal)
      .then(data => { if (!controller.signal.aborted) setAccess({employee, role:data.role}); })
      .catch(() => { if (!controller.signal.aborted) setAccess({employee, role:null}); });
    return () => controller.abort();
  }, [employee]);
  const checking = useRef(null);
  const personRef = useRef(null);
  const [notice, setNotice] = useState("");
  const [online, setOnline] = useState(navigator.onLine);
  useEffect(() => {
    const refresh = () => setOnline(navigator.onLine);
    window.addEventListener("online", refresh);
    window.addEventListener("offline", refresh);
    return () => {
      window.removeEventListener("online", refresh);
      window.removeEventListener("offline", refresh);
    };
  }, []);
  const [surface, setSurface] = useState(() => {
    try { return resolveInitialSurface({chatEnabled:true, stored:readStoredSurface(sessionStorage)}); }
    catch { return "chat"; }
  });
  const ja = language === "ja";
  const guest = employee?.id === GUEST;
  useEffect(() => { applyTheme(theme); }, [theme]);
  useEffect(() => { document.documentElement.lang = language; remember("meibook-language", language); }, [language]);
  useEffect(() => { remember("meibook-motion", motion ? "on" : "off"); }, [motion]);
  useEffect(() => {
    const controller = new AbortController();
    const {signal} = controller;
    async function start() {
      const ui = await getJson("/ui/config", signal);
      if (!ui.chat?.enabled || !ui.password_auth) {
        if (!signal.aborted) setProblem("disabled");
        return;
      }
      const [auth, current] = await Promise.all([getJson("/auth/password/config", signal), restoreEmployee()]);
      if (signal.aborted) return;
      setConfig({...ui, auth});
      identify(current);
    }
    start().catch((error) => {
      if (signal.aborted) return;
      setProblem(Number(error?.status) >= 500 ? "server" : "offline");
    });
    return () => controller.abort();
  }, [retry]);

  function identify(person) {
    // Survey prefill only. Never restore permissions from a browser profile.
    remember(EMPLOYEE, person ? JSON.stringify({id:person.id, name:person.name, department:person.department}) : null);
    remember("meibook-guest", person?.id === GUEST ? "1" : null);
    personRef.current = person;
    setEmployee(person); setNotice("");
  }
  function clearIdentity(expired = false) {
    if (!expired) clearDraft(sessionStorage);
    try {
      clearChatStore(sessionStorage);
      clearWorkStore(sessionStorage, employee?.id);
      sessionStorage.removeItem(WORK_MODEL_KEY);
      sessionStorage.removeItem("meibook-chat-model");
    } catch { /* blocked storage */ }
    setChanging(false); identify(null);
  }
  async function checkSession(beforeExpire) {
    const owner = personRef.current;
    if (!owner || owner.id === GUEST) return;
    if (checking.current) return checking.current;
    checking.current = (async () => {
      try {
        const {employee: restored} = await restorePasswordSession();
        if (restored?.id === owner.id) {
          if (personRef.current === owner && restored.initial_password !== owner.initial_password) identify(restored);
          return;
        }
      } catch (err) {
        if (err.status !== 401) {
          setNotice(ja ? "接続を確認してください。" : "Không thể kiểm tra phiên. Vui lòng kiểm tra kết nối.");
          return;
        }
      }
      if (personRef.current !== owner) return;
      beforeExpire?.();
      clearIdentity(true);
      setNotice(ja ? "セッションが終了しました。再度ログインしてください。" : "Phiên đã hết hạn hoặc tài khoản đã thay đổi. Vui lòng đăng nhập lại.");
    })().finally(() => { checking.current = null; });
    return checking.current;
  }
  async function logout() {
    try {
      if (!guest) await logoutPasswordSession();
      clearIdentity();
    } catch {
      setNotice(ja ? "ログアウトできませんでした。再試行してください。" : "Chưa đăng xuất được. Vui lòng thử lại.");
    }
  }
  function switchTo(next) {
    setSurface(next);
    try { writeStoredSurface(sessionStorage, next); } catch { /* optional */ }
  }
  function preview(source) {
    if (isExternalSource(source)) {
      window.open(source.url, "_blank", "noopener,noreferrer");
      return;
    }
    window.open(previewParams(source, { language }), "_blank", "noopener,noreferrer");
  }
  const unavailable = problem === "disabled" || (guest && !config?.work_agent.enabled);
  const work = config?.work_agent;
  const health = problem || !online ? "offline" : config ? "online" : "checking";
  const translate = (key) => {
    if (key === "theme.dark") return ja ? "ダーク" : "Tối";
    if (key === "theme.light") return ja ? "ライト" : "Sáng";
    return ja ? "テーマを切り替え" : "Đổi giao diện sáng / tối";
  };
  if (adminRoute) {
    const adminDialog = changing && employee && !guest && <PasswordDialog employee={employee} language={language} config={config.auth}
      onClose={() => setChanging(false)} onExpired={checkSession} onChanged={() => {
        identify({ ...employee, initial_password: false });
        setChanging(false); setNotice(ja ? "パスワードを変更しました。" : "Đã đổi mật khẩu.");
      }}/>;
    if (!employee) {
      const login = config ? <PasswordLogin language={language} motion={motion} config={config.auth}
        guestEnabled={false} onLogin={identify}/> : <p role="status">Meibook…</p>;
      return <main className="workspace-fallback">
        <h1>{ja ? "管理画面" : "Trang quản trị"}</h1>
        <p>{ja ? "管理画面を見るには会社アカウントでログインしてください。" : "Vui lòng đăng nhập bằng tài khoản công ty để vào trang quản trị."}</p>
        {problem === "server" || problem === "offline" ? (
          <p role="alert">{problem === "server"
            ? (ja ? "サーバーでエラーが発生しました。" : "Máy chủ đang gặp lỗi. Vui lòng thử lại.")
            : (ja ? "サーバーに接続できません。" : "Không thể kết nối máy chủ.")}</p>
        ) : login}
        <a href="/">← Meibook</a>
      </main>;
    }
    if (employee.initial_password) {
      return <>
        <main className="workspace-fallback">
          <h1>{ja ? "管理画面" : "Trang quản trị"}</h1>
          <p>{ja ? "管理画面を使う前に初期パスワードを変更してください。" : "Hãy đổi mật khẩu ban đầu trước khi vào trang quản trị."}</p>
          <button type="button" onClick={() => setChanging(true)}>{ja ? "パスワードを変更" : "Đổi mật khẩu"}</button>
          <a href="/">← Meibook</a>
        </main>
        {adminDialog}
      </>;
    }
    if (!guest && access?.employee !== employee) return <main className="workspace-fallback">Meibook…</main>;
    if (guest || !access?.role) return <main className="workspace-fallback"><h1>Meibook</h1>
      <p>{ja ? "管理者権限が必要です。" : "Bạn không có quyền quản trị hoặc phiên đã hết hạn."}</p><a href="/">← Meibook</a></main>;
    return <><Suspense fallback="Meibook…"><Admin owner={access.role === "owner"} ja={ja} theme={theme}
      onLanguage={() => setLanguage(ja ? "vi" : "ja")} onTheme={() => setTheme(nextTheme)} onLogout={logout}/></Suspense>{adminDialog}</>;
  }
  return <>
    {motion && <IntroSplash language={language} health={health}/>}
    {notice && <button className="workspace-notice" role="alert" onClick={() => setNotice("")}>{notice} ×</button>}
    {problem || unavailable ? <main className="workspace-fallback">
      <h1>Meibook</h1>
      <p>{unavailable ? (ja ? "ワークスペースは無効です。" : "Không gian làm việc chưa được bật trên máy chủ.")
        : problem === "server" ? (ja ? "サーバーでエラーが発生しました。" : "Máy chủ đang gặp lỗi. Vui lòng thử lại.")
        : (ja ? "サーバーに接続できません。" : "Không thể kết nối máy chủ.")}</p>
      <button onClick={() => { setProblem(""); setRetry(value => value + 1); }}>{ja ? "再試行" : "Thử lại"}</button>
      {guest && <button onClick={() => clearIdentity()}>{ja ? "戻る" : "Trở về đăng nhập"}</button>}
    </main> : config ? <ChatWorkspace active
      beta={Boolean(work.enabled && (guest || surface === "work"))}
      onOpenBeta={work.enabled ? () => switchTo("work") : null} onOpenChat={() => switchTo("chat")}
      workCatalog={work.models} mmsReady={work.mms_tools} capabilities={config.chat} onOpenSource={preview}
      language={language} theme={theme} motion={motion} onMotionChange={setMotion} employee={employee}
      t={translate} health={health} onLogout={logout} onCycleTheme={() => setTheme(nextTheme)}
      onCycleLanguage={() => setLanguage(ja ? "vi" : "ja")} onChangePassword={() => setChanging(true)}
      adminAccess={access?.employee === employee && Boolean(access?.role)} onSessionCheck={checkSession}
      loginView={<PasswordLogin language={language} motion={motion} config={config.auth} guestEnabled={work.enabled}
        onLogin={person => { if (person.id === GUEST) setLanguage("ja"); identify(person); }}/>}
    /> : <main className="workspace-fallback" role="status">Meibook…</main>}
    {changing && employee && !guest && <PasswordDialog employee={employee} language={language} config={config.auth}
      onClose={() => setChanging(false)} onExpired={checkSession} onChanged={() => {
        identify({ ...employee, initial_password: false });
        setChanging(false); setNotice(ja ? "パスワードを変更しました。" : "Đã đổi mật khẩu. Bạn có thể tiếp tục làm việc.");
      }}/>}
  </>;
}

const survey = resolveQaSurveyRoute(location.pathname, location.search);
createRoot(document.getElementById("root")).render(<StrictMode>
  {survey ? <Suspense fallback="Meibook…"><Survey initialView={survey}/></Suspense> : <App/>}
</StrictMode>);
