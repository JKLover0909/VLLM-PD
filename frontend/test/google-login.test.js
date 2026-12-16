import assert from "node:assert/strict";
import test from "node:test";
import { GOOGLE_SCRIPT_URL, googleLoginConfig, readGoogleCsrfCookie, normalizeEmployeeId, submitGoogleCredential, submitGoogleEmployeeId } from "../src/google-login.js";

test("Google Identity Services is loaded only from the official account origin", () => {
  assert.equal(GOOGLE_SCRIPT_URL, "https://accounts.google.com/gsi/client");
});

test("Google login config fails closed unless enabled with a client ID", () => {
  assert.deepEqual(googleLoginConfig({ enabled: true, client_id: "abc.apps.googleusercontent.com" }), {
    enabled: true, clientId: "abc.apps.googleusercontent.com",
  });
  assert.deepEqual(googleLoginConfig({ enabled: true, client_id: "" }), { enabled: false, clientId: "" });
  assert.deepEqual(googleLoginConfig({ enabled: false, client_id: "abc" }), { enabled: false, clientId: "" });
});

test("credential verification posts credential, nonce and double-submit CSRF value", async () => {
  let request;
  const result = await submitGoogleCredential({ credential: "signed-id-token", nonce: "n1", csrfToken: "csrf" }, async (url, options) => {
    request = { url, options };
    return { ok: true, json: async () => ({ status: "employee_id_required" }) };
  });
  assert.equal(request.url, "/auth/google");
  assert.equal(request.options.method, "POST");
  assert.equal(request.options.credentials, "same-origin");
  assert.deepEqual(JSON.parse(request.options.body), { credential: "signed-id-token", nonce: "n1", g_csrf_token: "csrf" });
  assert.deepEqual(result, { status: "employee_id_required" });
});

test("employee code normalization accepts exactly six digits", () => {
  assert.equal(normalizeEmployeeId(" 123456 "), "123456");
  for (const value of ["", "12345", "1234567", "12a456", "000000"]) assert.equal(normalizeEmployeeId(value), "");
});

test("completing employee lookup uses code plus CSRF header and same-origin cookie", async () => {
  let request;
  const result = await submitGoogleEmployeeId("123456", "csrf", async (url, options) => {
    request = { url, options };
    return { ok: true, json: async () => ({ status: "authenticated", employee: { id: "123456", name: "Employee" } }) };
  });
  assert.equal(request.url, "/auth/google/employee-id");
  assert.equal(request.options.headers["X-CSRF-Token"], "csrf");
  assert.equal(request.options.credentials, "same-origin");
  assert.deepEqual(JSON.parse(request.options.body), { employee_id: "123456" });
  assert.equal(result.status, "authenticated");
});

test("CSRF cookie reader returns the double-submit value only", () => {
  assert.equal(readGoogleCsrfCookie("a=1; meibook_google_csrf=abc%3D1; b=2"), "abc=1");
  assert.equal(readGoogleCsrfCookie("a=1"), "");
});

test("Google login errors preserve only safe code and status", async () => {
  await assert.rejects(
    submitGoogleCredential({ credential: "x", csrfToken: "c" }, async () => ({
      ok: false, status: 403, json: async () => ({ detail: { code: "GOOGLE_DOMAIN_REQUIRED", message: "private" } }),
    })),
    error => error.status === 403 && error.code === "GOOGLE_DOMAIN_REQUIRED",
  );
});
