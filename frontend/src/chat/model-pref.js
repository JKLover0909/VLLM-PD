// Chat model choice, remembered per browser tab. Only an id from the server's
// public catalog is ever stored or sent; anything else falls back to the default.
export const MODEL_PREF_KEY = "meibook-chat-model";
export const DEFAULT_MODEL_ID = "vtea";

export function modelOptions(capabilities) {
  const list = Array.isArray(capabilities?.models) ? capabilities.models : [];
  return list
    .filter((item) => item && typeof item.id === "string" && typeof item.label === "string" && item.id && item.label)
    .map((item) => ({ id: item.id, label: item.label }));
}

export function resolveModelId(options, stored) {
  if (options.some((item) => item.id === stored)) return stored;
  if (options.some((item) => item.id === DEFAULT_MODEL_ID)) return DEFAULT_MODEL_ID;
  return options[0]?.id || "";
}

export function readModelPreference(storage, options) {
  let stored = "";
  try {
    stored = storage?.getItem(MODEL_PREF_KEY) || "";
  } catch {
    stored = "";
  }
  return resolveModelId(options, stored);
}

export function writeModelPreference(storage, id) {
  try {
    if (id) storage?.setItem(MODEL_PREF_KEY, id);
    else storage?.removeItem(MODEL_PREF_KEY);
  } catch {
    // Optional per-tab preference.
  }
}

// A different person starts from the default again.
export function resetModelPreference(storage) {
  try {
    storage?.removeItem(MODEL_PREF_KEY);
  } catch {
    // Ignore blocked storage.
  }
}
