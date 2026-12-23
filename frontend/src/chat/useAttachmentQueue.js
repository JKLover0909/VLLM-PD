import { useEffect, useRef, useState } from "react";
import { isSessionExpired } from "../password-login.js";
import { deleteChatAttachment, formatFileError, uploadChatAttachment, validateFile } from "./chat-files.js";
import { newId } from "./chat-store.js";

export function createAttachmentQueue(publish, upload = uploadChatAttachment, discard = deleteChatAttachment) {
  let items = [];
  const controllers = new Map();

  function update(next) {
    items = next;
    publish(items);
  }

  function patch(localId, changes) {
    update(items.map((item) => item.localId === localId ? { ...item, ...changes } : item));
  }

  function removePending(localId) {
    const item = items.find((entry) => entry.localId === localId);
    controllers.get(localId)?.abort();
    controllers.delete(localId);
    if (item?.id) discard(item.id, item.owner);
    update(items.filter((entry) => entry.localId !== localId));
  }

  function clear() {
    for (const controller of controllers.values()) controller.abort();
    controllers.clear();
    for (const item of items) {
      if (item.id) discard(item.id, item.owner);
    }
    update([]);
  }

  async function addFiles(list, { owner, vision, maxMb, language, onExpired }) {
    if (!owner) return;
    const queued = [];
    for (const file of Array.from(list || [])) {
      const existing = items.filter((item) => item.status !== "error").length;
      const verdict = validateFile(file, { vision, maxMb, existing });
      const localId = newId("f");
      const item = { localId, owner, name: file.name, size: file.size, kind: verdict.kind || "document" };
      if (!verdict.ok) {
        update([...items, { ...item, status: "error", error: formatFileError(verdict, language, maxMb) }]);
        continue;
      }
      const controller = new AbortController();
      controllers.set(localId, controller);
      queued.push({ file, localId, controller });
      update([...items, { ...item, status: "uploading" }]);
    }

    for (const { file, localId, controller } of queued) {
      if (controller.signal.aborted) continue;
      try {
        const data = await upload(file, owner, undefined, controller.signal);
        if (controller.signal.aborted) {
          discard(data.id, owner);
          continue;
        }
        patch(localId, { status: "ready", id: data.id, truncated: data.truncated, ocr: Number(data.ocr_pages) > 0 });
      } catch (err) {
        if (controller.signal.aborted) continue;
        patch(localId, { status: "error", error: formatFileError(err, language, maxMb) });
        if (isSessionExpired(err) || err?.code === "INVALID_EMPLOYEE_ID") await onExpired?.();
      } finally {
        controllers.delete(localId);
      }
    }
  }

  return {
    get current() { return items; },
    addFiles,
    removePending,
    clear,
    // Ready files now belong to the message and remain usable for follow-ups.
    sent: () => update([]),
  };
}

export function useAttachmentQueue({ ownerId, capabilities, language, onExpired }) {
  const [pending, setPending] = useState([]);
  const ref = useRef(null);
  if (!ref.current) ref.current = createAttachmentQueue(setPending);
  const queue = ref.current;
  useEffect(() => () => queue.clear(), [queue]);

  function addFiles(list) {
    if (!capabilities.files) return;
    return queue.addFiles(list, {
      owner: ownerId, vision: capabilities.vision, maxMb: capabilities.max_file_mb || 10,
      language, onExpired,
    });
  }

  return { pending, queue, addFiles, removePending: queue.removePending };
}
