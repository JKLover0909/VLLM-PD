import test from "node:test";
import assert from "node:assert/strict";

import {
  normalizeRegistrationEmail,
  submitAccountRegistration,
  validateAccountRegistration,
} from "../src/account-registration.js";

test("accepts only the exact company email domain and normalizes case", () => {
  assert.equal(normalizeRegistrationEmail("  A.User@MEIKO.VN "), "a.user@meiko.vn");
  assert.equal(validateAccountRegistration({
    email: "a.user@meiko.vn",
    employeeId: "123456",
    password: "Correct-Horse-42!",
    passwordConfirm: "Correct-Horse-42!",
  }).valid, true);
  for (const email of ["user@gmail.com", "user@meiko.vn.attacker.example", "@meiko.vn"]) {
    assert.equal(validateAccountRegistration({
      email,
      employeeId: "123456",
      password: "Correct-Horse-42!",
      passwordConfirm: "Correct-Horse-42!",
    }).errors.email, "email_domain");
  }
});

test("requires employee id, 12-character password, and matching confirmation", () => {
  const result = validateAccountRegistration({
    email: "worker@meiko.vn",
    employeeId: " ",
    password: "short",
    passwordConfirm: "different",
  });
  assert.deepEqual(result.errors, {
    employeeId: "employee_id_required",
    password: "password_too_short",
    passwordConfirm: "password_mismatch",
  });
});

test("submits registration without persisting password client-side", async () => {
  let request;
  const result = await submitAccountRegistration({
    email: " Worker@meiko.vn ",
    employeeId: " 123456 ",
    password: "Correct-Horse-42!",
    passwordConfirm: "Correct-Horse-42!",
  }, async (url, options) => {
    request = { url, options };
    return { ok: true, json: async () => ({ email: "worker@meiko.vn", created: true }) };
  });
  assert.equal(request.url, "/auth/register");
  assert.deepEqual(JSON.parse(request.options.body), {
    email: "worker@meiko.vn",
    employee_id: "123456",
    password: "Correct-Horse-42!",
    password_confirm: "Correct-Horse-42!",
  });
  assert.deepEqual(result, { email: "worker@meiko.vn", created: true });
});

test("maps duplicate-account API response to an error with status and code", async () => {
  await assert.rejects(
    submitAccountRegistration({
      email: "worker@meiko.vn",
      employeeId: "123456",
      password: "Correct-Horse-42!",
      passwordConfirm: "Correct-Horse-42!",
    }, async () => ({
      ok: false,
      status: 409,
      json: async () => ({
        detail: { code: "ACCOUNT_EMAIL_EXISTS", message: "Already registered" },
      }),
    })),
    (error) => error.status === 409 && error.code === "ACCOUNT_EMAIL_EXISTS",
  );
});
