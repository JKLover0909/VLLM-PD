import React from "react";
import { ChevronDown, Download, Loader2 } from "lucide-react";
import ChatMenu, { MenuItem } from "./ChatMenu.jsx";

// One "Download" dropdown per answer instead of a row of four buttons.
export default function ExportMenu({ label, items, busyFormat = "", locked = false, exportingLabel, onSelect }) {
  const busy = Boolean(busyFormat);
  return (
    <ChatMenu
      label={label}
      buttonClassName="chat-action-btn chat-export-trigger"
      direction="up"
      align="start"
      trigger={(
        <>
          {busy ? <Loader2 className="chat-spin" size={15} aria-hidden="true" /> : <Download size={15} aria-hidden="true" />}
          <span>{busy ? exportingLabel : label}</span>
          <ChevronDown size={13} aria-hidden="true" />
        </>
      )}
    >
      {items.map(({ format, label: itemLabel, tip, Icon }) => (
        <MenuItem
          key={format}
          icon={Icon}
          data-export={format}
          title={tip}
          aria-label={tip}
          disabled={locked}
          onClick={() => onSelect(format)}
        >
          {itemLabel}
        </MenuItem>
      ))}
    </ChatMenu>
  );
}
