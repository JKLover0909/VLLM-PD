const STORAGE_KEY = "meibook-theme";

// A missing, invalid or legacy system preference uses the new dark default.
export function resolveStoredTheme(stored) {
  return stored === "light" ? "light" : "dark";
}

export function storedTheme() {
  try {
    return resolveStoredTheme(localStorage.getItem(STORAGE_KEY));
  } catch {
    return "dark";
  }
}

export function nextTheme(current) {
  return current === "dark" ? "light" : "dark";
}

export function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  document.documentElement.style.colorScheme = theme;
  document.querySelector('meta[name="theme-color"]')?.setAttribute("content", theme === "dark" ? "#101114" : "#ffffff");
  try {
    localStorage.setItem(STORAGE_KEY, theme);
  } catch {
    // Theme still works for this page if storage is blocked.
  }
}
