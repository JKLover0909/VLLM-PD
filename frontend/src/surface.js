// Top-level surfaces: "chat" (general ChatGPT-like assistant) and "work"
// (every existing business module). The choice is remembered per tab only.
export const SURFACE_STORAGE_KEY = "meibook-surface";

export function normalizeSurface(value) {
  return value === "chat" || value === "work" ? value : "";
}

export function resolveInitialSurface({ chatEnabled = false, stored = "" } = {}) {
  if (!chatEnabled) return "work";
  return normalizeSurface(stored) === "work" ? "work" : "chat";
}

export function readStoredSurface(storage) {
  try {
    return normalizeSurface(storage?.getItem(SURFACE_STORAGE_KEY));
  } catch {
    return "";
  }
}

export function writeStoredSurface(storage, surface) {
  try {
    storage?.setItem(SURFACE_STORAGE_KEY, normalizeSurface(surface) || "work");
  } catch {
    // Private mode or blocked storage: the surface simply is not remembered.
  }
}
