import React, { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { Check } from "lucide-react";

const GAP = 6;
const MARGIN = 8;

// Small accessible popover menu (button + role="menu"). The panel is portaled
// into the nearest .chat-surface so sidebar overflow/backdrop-filter never clip
// it and the surface's CSS tokens still apply. Closes on outside press, Escape,
// scroll and resize; arrow keys move between items.
export default function ChatMenu({
  label,
  trigger,
  className = "",
  buttonClassName = "chat-icon-btn",
  panelClassName = "",
  direction = "down",
  align = "end",
  disabled = false,
  children,
}) {
  const [open, setOpen] = useState(false);
  const [place, setPlace] = useState(null);
  const buttonRef = useRef(null);
  const panelRef = useRef(null);

  const close = useCallback((restoreFocus = false) => {
    setOpen(false);
    if (restoreFocus) buttonRef.current?.focus();
  }, []);

  const reposition = useCallback(() => {
    const button = buttonRef.current;
    const panel = panelRef.current;
    if (!button || !panel) return;
    const rect = button.getBoundingClientRect();
    const width = panel.offsetWidth;
    const height = panel.offsetHeight;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    let left = align === "start" ? rect.left : rect.right - width;
    left = Math.max(MARGIN, Math.min(left, vw - width - MARGIN));
    const below = rect.bottom + GAP;
    const above = rect.top - GAP - height;
    let top = direction === "up" ? above : below;
    if (direction === "up" && top < MARGIN) top = below;
    if (direction !== "up" && top + height > vh - MARGIN && above >= MARGIN) top = above;
    top = Math.max(MARGIN, Math.min(top, vh - height - MARGIN));
    setPlace({ top, left });
  }, [align, direction]);

  useLayoutEffect(() => {
    if (open) reposition();
  }, [open, reposition]);

  useEffect(() => {
    if (!open) return undefined;
    const first = panelRef.current?.querySelector('[role^="menuitem"]:not([disabled])');
    first?.focus({ preventScroll: true });
    function onPointerDown(event) {
      if (panelRef.current?.contains(event.target) || buttonRef.current?.contains(event.target)) return;
      setOpen(false);
    }
    function onKeyDown(event) {
      if (event.key === "Escape") {
        event.stopPropagation();
        close(true);
        return;
      }
      if (event.key === "Tab") {
        setOpen(false);
        return;
      }
      if (!["ArrowDown", "ArrowUp", "Home", "End"].includes(event.key)) return;
      const items = [...(panelRef.current?.querySelectorAll('[role^="menuitem"]:not([disabled])') || [])];
      if (!items.length) return;
      event.preventDefault();
      const index = items.indexOf(document.activeElement);
      let next = index;
      if (event.key === "ArrowDown") next = (index + 1) % items.length;
      else if (event.key === "ArrowUp") next = (index - 1 + items.length) % items.length;
      else next = event.key === "Home" ? 0 : items.length - 1;
      items[next].focus();
    }
    // Mobile browsers resize while the URL bar or keyboard moves: follow the
    // trigger instead of closing. Only a scroll of something that contains the
    // trigger moves it away from the panel.
    const onScroll = (event) => {
      if (panelRef.current?.contains(event.target)) return;
      if (event.target?.contains?.(buttonRef.current)) setOpen(false);
    };
    document.addEventListener("pointerdown", onPointerDown, true);
    document.addEventListener("keydown", onKeyDown, true);
    window.addEventListener("resize", reposition);
    window.addEventListener("scroll", onScroll, true);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown, true);
      document.removeEventListener("keydown", onKeyDown, true);
      window.removeEventListener("resize", reposition);
      window.removeEventListener("scroll", onScroll, true);
    };
  }, [open, close, reposition]);

  const container = open ? buttonRef.current?.closest(".chat-surface") || document.body : null;

  return (
    <span className={`chat-menu-wrap ${className}`}>
      <button
        ref={buttonRef}
        type="button"
        className={buttonClassName}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-label={label}
        title={label}
        disabled={disabled}
        onClick={() => {
          setPlace(null);
          setOpen((value) => !value);
        }}
      >
        {trigger}
      </button>
      {open && container && createPortal(
        <div
          ref={panelRef}
          role="menu"
          aria-label={label}
          className={`chat-menu-panel ${panelClassName}`}
          style={place ? { top: place.top, left: place.left } : { top: 0, left: 0, visibility: "hidden" }}
          onClick={(event) => {
            // Toggle items keep the menu open so several can be flipped in one visit.
            const item = event.target.closest?.('[role^="menuitem"]');
            if (item && item.getAttribute("role") === "menuitem") setOpen(false);
          }}
        >
          {typeof children === "function" ? children({ close }) : children}
        </div>,
        container,
      )}
    </span>
  );
}

export function MenuItem({ icon: Icon, children, danger = false, checked, onClick, href, ...rest }) {
  const className = `chat-menu-item${danger ? " is-danger" : ""}`;
  const body = (
    <>
      {Icon ? <Icon size={16} aria-hidden="true" /> : <span className="chat-menu-icon-gap" aria-hidden="true" />}
      <span className="chat-menu-text">{children}</span>
      {checked !== undefined && (
        <span className="chat-menu-state" aria-hidden="true">{checked ? <Check size={15} /> : null}</span>
      )}
    </>
  );
  if (href) {
    return <a role="menuitem" className={className} href={href} onClick={onClick} {...rest}>{body}</a>;
  }
  return checked !== undefined ? (
    <button type="button" role="menuitemcheckbox" aria-checked={checked} className={className} onClick={onClick} {...rest}>{body}</button>
  ) : (
    <button type="button" role="menuitem" className={className} onClick={onClick} {...rest}>{body}</button>
  );
}
