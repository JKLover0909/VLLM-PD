// Email + password employee login against /auth/password (server-side session cookie).
const HEADERS = { "Content-Type": "application/json", "X-Requested-With": "employee-password-auth" };

export function isInitialPassword(value) {
  return /^\d{6}$/.test(String(value || "").trim());
}

export function validateNewPassword(password, confirm) {
  if (String(password || "").length < 12) return "TOO_SHORT";
  if (isInitialPassword(password)) return "TOO_WEAK";
  if (password !== confirm) return "MISMATCH";
  return "";
}

async function parse(response) {
  let data = {};
  try { data = await response.json(); } catch { /* generic failure */ }
  if (!response.ok) {
    const error = new Error("Password login failed.");
    error.status = response.status;
    const detail = data && typeof data.detail === "object" && data.detail ? data.detail : {};
    if (typeof detail.code === "string") error.code = detail.code;
    const wait = Number(detail.retry_after ?? response.headers?.get?.("Retry-After"));
    if (Number.isFinite(wait) && wait > 0) error.retryAfter = Math.ceil(wait);
    throw error;
  }
  return data;
}

async function post(path, body, extraHeaders, fetchImpl) {
  return parse(await fetchImpl(path, {
    method: "POST",
    credentials: "same-origin",
    headers: { ...HEADERS, ...(extraHeaders || {}) },
    body: body === undefined ? undefined : JSON.stringify(body),
  }));
}

export function isCompanyEmail(value) {
  return /^[^\s@]+@meiko\.vn$/i.test(normalizeIdentifier(value));
}
export function normalizeIdentifier(value) {
  return String(value || "").trim();
}

export function normalizeCode(value) {
  return String(value || "").replace(/\D/g, "").slice(0, 6);
}

export async function loginWithPassword(identifier, password, fetchImpl = fetch) {
  if (!isCompanyEmail(identifier)) throw Object.assign(new Error("Invalid company email"), { code: "INVALID_EMAIL" });
  return post("/auth/password/login", { identifier: normalizeIdentifier(identifier), password: String(password || "") }, null, fetchImpl);
}

export function showPasswordReminder(employee) {
  return Boolean(employee?.id && employee.id !== "000000" && employee.initial_password === true);
}

export async function changePassword(current, next, fetchImpl = fetch) {
  const { csrf_token } = await post("/auth/password/session", undefined, null, fetchImpl);
  await post("/auth/password/change", { password: String(current || ""), new_password: String(next || "") },
    { "X-CSRF-Token": csrf_token }, fetchImpl);
}

export async function restorePasswordSession(fetchImpl = fetch) {
  const response = await fetchImpl("/auth/password/session", { credentials: "same-origin" });
  return parse(response);
}

export function isSessionExpired(error) {
  return error?.code === "AUTH_REQUIRED" || (Number(error?.status) === 401 && !error.code);
}

export function passwordError(error, fallback = "failed") {
  const codes = {
    PASSWORD_SAVED: "resetDone", RESET_PENDING: "pending", CODE_INVALID: "codeInvalid", CODE_EXPIRED: "codeExpired", CODE_EXHAUSTED: "codeExhausted",
    CODE_USED: "codeUsed", RESET_MAIL_FAILED: "mailFailed", RESET_FAILED: "resetFailed",
  };
  if (codes[error.code]) return codes[error.code];
  if (error.status === 403) return "origin";
  if (error.status === 429) return "limited";

  if (!error.status || error.status >= 500) return "network";
  return fallback;
}

export async function loginGuest(fetchImpl = fetch) {
  return post("/auth/employee", { employee_id: "000000" }, null, fetchImpl);
}

export async function logoutPasswordSession(fetchImpl = fetch) {
  try {
    const { csrf_token } = await post("/auth/password/session", undefined, null, fetchImpl);
    await post("/auth/password/logout", undefined, { "X-CSRF-Token": csrf_token }, fetchImpl);
  } catch (error) {
    if (error.status !== 401) throw error;
  }
}

export async function fetchPasswordConfig(fetchImpl = fetch) {
  try {
    const response = await fetchImpl("/auth/password/config", { credentials: "same-origin" });
    return response.ok ? await response.json() : { enabled: false, reset_enabled: false };
  } catch {
    return { enabled: false, reset_enabled: false };
  }
}

export async function requestPasswordReset(identifier, fetchImpl = fetch) {
  return post("/auth/password/reset/request", { identifier: normalizeIdentifier(identifier) }, null, fetchImpl);
}

export async function confirmPasswordReset(identifier, code, newPassword, fetchImpl = fetch) {
  return post("/auth/password/reset/confirm", {
    identifier: normalizeIdentifier(identifier), code: normalizeCode(code), new_password: String(newPassword || ""),
  }, null, fetchImpl);
}

// Passwords and reset codes must not travel over plain HTTP on the LAN.
export function insecureLanOrigin(location) {
  return location.protocol === "http:" && !["localhost", "127.0.0.1"].includes(location.hostname);
}

export function secureLanUrl(location, port = 8443) {
  return `https://${location.hostname}:${port}${location.pathname}`;
}
