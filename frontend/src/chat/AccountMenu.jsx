import React from "react";
import { ShieldCheck, ClipboardList, Eraser, KeyRound, Languages, LogOut, Pause, Play } from "lucide-react";
import ChatMenu, { MenuItem } from "./ChatMenu.jsx";
import { qaSurveyHref } from "../qa-survey-route.js";

// Sidebar footer account menu: identity, language, motion, QA survey link,
// change password (employees only) and logout.
export default function AccountMenu({
  copy,
  language,
  employee,
  isGuest,
  motion,
  adminAccess,
  canChangePassword,
  onCycleLanguage,
  onMotionChange,
  onChangePassword,
  onLogout,
  onClearWork,
}) {
  const name = isGuest ? copy.guest : employee?.name || "";
  const initial = (employee?.name || "?").trim().charAt(0).toUpperCase();
  return (
    <ChatMenu
      label={copy.account}
      className="chat-account"
      buttonClassName="chat-user"
      panelClassName="chat-account-panel"
      direction="up"
      align="start"
      trigger={(
        <>
          <span className="chat-avatar" aria-hidden="true">{initial}</span>
          <span className="chat-label">{name}</span>
        </>
      )}
    >
      <div className="chat-menu-head" aria-hidden="true">
        <strong>{name}</strong>
        {!isGuest && employee?.company_email ? <small>{employee.company_email}</small> : null}
      </div>
      <MenuItem icon={Languages} onClick={onCycleLanguage}>
        {copy.language}: {language === "ja" ? "日本語" : "Tiếng Việt"}
      </MenuItem>
      {onMotionChange ? (
        <MenuItem icon={motion ? Pause : Play} onClick={() => onMotionChange(!motion)}>
          {motion ? copy.motionOn : copy.motionOff}
        </MenuItem>
      ) : null}
      {adminAccess && !isGuest && <MenuItem icon={ShieldCheck} href="/admin">{language === "ja" ? "管理画面" : "Trang quản trị"}</MenuItem>}
      <MenuItem icon={ClipboardList} href={qaSurveyHref(language)}>{copy.survey}</MenuItem>
      {canChangePassword && onChangePassword ? (
        <MenuItem icon={KeyRound} onClick={onChangePassword}>{copy.changePassword}</MenuItem>
      ) : null}
      {onClearWork ? <MenuItem icon={Eraser} onClick={onClearWork}>{copy.workClear}</MenuItem> : null}
      <div className="chat-menu-sep" role="separator" />
      <MenuItem icon={LogOut} danger onClick={onLogout}>{copy.logout}</MenuItem>
    </ChatMenu>
  );
}
