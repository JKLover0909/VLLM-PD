// One tab-local draft after an interrupted session. No files or credentials.
const KEY = 'meibook-interrupted-draft';
export function clearDraft(storage) {
  try { storage.removeItem(KEY); } catch { /* storage may be disabled */ }
}
export function saveDraft(storage, owner, work, text, files) {
  if (!owner || owner === '000000') return clearDraft(storage);
  try {
    storage.setItem(KEY, JSON.stringify({owner, work, text: String(text || '').slice(0, 4000), files: !!files}));
  } catch { /* optional recovery */ }
}
export function takeDraft(storage, owner, work) {
  if (!owner) return null;
  try {
    const draft = JSON.parse(storage.getItem(KEY) || 'null');
    if (!draft) return null;
    if (owner === '000000' || draft.owner !== owner || typeof draft.text !== 'string') {
      clearDraft(storage);
      return null;
    }
    if (draft.work !== work) return null;
    clearDraft(storage);
    return {text: draft.text, files: !!draft.files};
  } catch { return null; }
}
