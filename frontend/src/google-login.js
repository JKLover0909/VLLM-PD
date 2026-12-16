// Minimal Google Identity Services bridge. The backend verifies the signed
// credential, cookie CSRF pair, nonce, domain claims, and employee-directory mapping.
export const GOOGLE_SCRIPT_URL = "https://accounts.google.com/gsi/client";
export const GOOGLE_SCRIPT_ID = "meibook-google-identity-services";
export const GOOGLE_CSRF_COOKIE = "meibook_google_csrf";

export function googleLoginConfig(value) {
  const clientId = typeof value?.client_id === "string" ? value.client_id.trim() : "";
  const enabled = value?.enabled === true && Boolean(clientId);
  return { enabled, clientId: enabled ? clientId : "" };
}

export function normalizeEmployeeId(value) {
  const normalized = String(value || "").trim();
  return /^\d{6}$/.test(normalized) && normalized !== "000000" ? normalized : "";
}

export function readGoogleCsrfCookie(cookieString = "") {
  const prefix = `${GOOGLE_CSRF_COOKIE}=`;
  const item = String(cookieString).split(";").map((part) => part.trim()).find((part) => part.startsWith(prefix));
  return item ? decodeURIComponent(item.slice(prefix.length)) : "";
}

async function parseResponse(response) {
  let data = {};
  try { data = await response.json(); } catch { /* use the generic failure */ }
  if (!response.ok) {
    const detail = data.detail && typeof data.detail === "object" ? data.detail : {};
    const error = new Error("Google sign-in failed.");
    error.status = response.status;
    error.code = detail.code || "GOOGLE_SIGN_IN_FAILED";
    throw error;
  }
  return data;
}

export async function fetchGoogleConfig(fetchImpl = fetch) {
  const response = await fetchImpl("/auth/google/config", { credentials: "same-origin" });
  return parseResponse(response);
}

export async function fetchGoogleSession(fetchImpl = fetch) {
  const response = await fetchImpl("/auth/google/me", { credentials: "same-origin" });
  return parseResponse(response);
}

export async function submitGoogleCredential({ credential, nonce, csrfToken }, fetchImpl = fetch) {
  const response = await fetchImpl("/auth/google", {
    method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      credential: String(credential || ""),
      nonce: String(nonce || ""),
      g_csrf_token: String(csrfToken || ""),
    }),
  });
  return parseResponse(response);
}

export async function submitGoogleEmployeeId(employeeId, csrfToken, fetchImpl = fetch) {
  const normalized = normalizeEmployeeId(employeeId);
  if (!normalized) {
    const error = new Error("Mã nhân viên phải gồm 6 chữ số hợp lệ.");
    error.code = "INVALID_EMPLOYEE_ID";
    throw error;
  }
  const response = await fetchImpl("/auth/google/employee-id", {
    method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json", "X-CSRF-Token": String(csrfToken || "") },
    body: JSON.stringify({ employee_id: normalized }),
  });
  return parseResponse(response);
}

export async function googleLogout(csrfToken, fetchImpl = fetch) {
  try {
    await fetchImpl("/auth/google/logout", {
      method: "POST",
      credentials: "same-origin",
      headers: { "X-CSRF-Token": String(csrfToken || "") },
    });
  } catch { /* local sign-out must not depend on the network */ }
}
