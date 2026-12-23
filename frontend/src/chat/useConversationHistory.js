import { useCallback, useEffect, useRef, useState } from "react";
import { clearChatStore, emptyStore, loadChatStore, saveChatStore } from "./chat-store.js";
import { clearWorkStore, readWorkStore, writeWorkStore } from "./work-helpers.js";

export function useConversationHistory(ownerRef, beta) {
  const [store, setStore] = useState(() => emptyStore(""));
  const [workStore, setWorkStore] = useState(() => emptyStore(""));
  const storeRef = useRef(store);
  const workRef = useRef(workStore);
  const saveTimerRef = useRef(0);

  const persist = useCallback(() => {
    window.clearTimeout(saveTimerRef.current);
    saveTimerRef.current = 0;
    const owner = ownerRef.current;
    if (!owner) return;
    try {
      saveChatStore(window.sessionStorage, { ...storeRef.current, owner });
    } catch {
      // sessionStorage can be blocked; history then lives in memory only.
    }
    try { writeWorkStore(window.sessionStorage, owner, workRef.current); } catch { /* blocked storage */ }
  }, []);

  const schedulePersist = useCallback(() => {
    if (saveTimerRef.current) return;
    saveTimerRef.current = window.setTimeout(persist, 800);
  }, [persist]);

  const update = useCallback((fn) => {
    const next = fn(storeRef.current);
    storeRef.current = next;
    setStore(next);
    schedulePersist();
    return next;
  }, [schedulePersist]);

  const updateWork = useCallback((fn) => {
    const next = fn(workRef.current);
    workRef.current = next;
    setWorkStore(next);
    schedulePersist();
    return next;
  }, [schedulePersist]);

  const updateActive = beta ? updateWork : update;

  function restore(ownerId) {
    let loaded = emptyStore(ownerId);
    let loadedWork = emptyStore(ownerId);
    try {
      if (ownerId) {
        loaded = loadChatStore(window.sessionStorage, ownerId);
        loadedWork = readWorkStore(window.sessionStorage, ownerId);
      } else {
        clearChatStore(window.sessionStorage);
        clearWorkStore(window.sessionStorage, "");
      }
    } catch {
      // Blocked storage: start empty.
    }
    storeRef.current = loaded;
    workRef.current = loadedWork;
    setStore(loaded);
    setWorkStore(loadedWork);
  }

  useEffect(() => {
    const flush = () => persist();
    window.addEventListener("pagehide", flush);
    return () => {
      window.removeEventListener("pagehide", flush);
      window.clearTimeout(saveTimerRef.current);
    };
  }, [persist]);

  return { currentStore: beta ? workStore : store, updateActive, updateWork, storeRef, workRef, persist, restore };
}
