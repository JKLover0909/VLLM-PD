export function normalizeRegistrationEmail(value) {
  return String(value || "").trim().toLowerCase();
}

export function validateAccountRegistration({
  email,
  employeeId,
  password,
  passwordConfirm,
}) {
  const normalizedEmail = normalizeRegistrationEmail(email);
  const errors = {};
  if (!/^[^\s@]+@meiko\.vn$/i.test(normalizedEmail)) {
    errors.email = "email_domain";
  }
  if (!String(employeeId || "").trim()) errors.employeeId = "employee_id_required";
  if (String(password || "").length < 12) errors.password = "password_too_short";
  if (password !== passwordConfirm) errors.passwordConfirm = "password_mismatch";
  return { valid: Object.keys(errors).length === 0, email: normalizedEmail, errors };
}

export async function submitAccountRegistration(payload, fetchImpl = fetch) {
  const response = await fetchImpl("/auth/register", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      email: normalizeRegistrationEmail(payload.email),
      employee_id: String(payload.employeeId || "").trim(),
      password: payload.password,
      password_confirm: payload.passwordConfirm,
    }),
  });
  let body = {};
  try { body = await response.json(); } catch { /* Non-JSON server errors. */ }
  if (!response.ok) {
    const error = new Error(body.detail?.message || body.detail || "Registration failed.");
    error.status = response.status;
    error.code = body.detail?.code || body.code || "";
    throw error;
  }
  return body;
}
