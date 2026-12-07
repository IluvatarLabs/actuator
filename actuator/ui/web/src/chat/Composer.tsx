// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

// The one composer docked at the foot (Unsloth's composer and "+" menu, Ollama's single
// field): a message, a picture when the model takes one, Compare, Thinking, Send or Stop.

import { useLayoutEffect, useRef, type ReactNode } from "react";
import { IconArrowUp, IconPlus, IconStop, IconX } from "../components/Icons";
import { usePopover } from "./Toolbar";

interface ComposerProps {
  draft: string;
  onDraft: (text: string) => void;
  placeholder: string;
  disabled: boolean;
  busy: boolean;
  blocked: string | null;
  onSend: () => void;
  onStop: () => void;
  image: { url: string; name: string } | null;
  onImage: (image: { url: string; name: string } | null) => void;
  canAttach: boolean;
  onTryExample: (() => void) | null;
  compare: boolean;
  onToggleCompare: (() => void) | null;
  thinking: boolean | null | undefined;
  onToggleThinking: (() => void) | null;
  settings: ReactNode;
  /** The settings sit in the inspector: the menu item goes there instead of opening here. */
  onSettingsElsewhere: (() => void) | null;
  settingsPopover: ReturnType<typeof usePopover>;
  meter: ReactNode;
}

export function Composer(props: ComposerProps) {
  const {
    draft,
    onDraft,
    placeholder,
    disabled,
    busy,
    blocked,
    onSend,
    onStop,
    image,
    onImage,
    canAttach,
    onTryExample,
    compare,
    onToggleCompare,
    thinking,
    onToggleThinking,
    settings,
    onSettingsElsewhere,
    settingsPopover,
    meter,
  } = props;
  const plus = usePopover();
  const field = useRef<HTMLTextAreaElement | null>(null);
  const file = useRef<HTMLInputElement | null>(null);

  useLayoutEffect(() => {
    const el = field.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
  }, [draft]);

  const canSend = !disabled && !busy && !blocked && draft.trim().length > 0;
  const openSettings = () => {
    if (onSettingsElsewhere) onSettingsElsewhere();
    else settingsPopover.setOpen(true);
  };
  const send = () => {
    if (canSend) onSend();
  };

  return (
    <div className="cv-composer-stage">
      <div className="cv-composer">
        {plus.open && (
          <div className="cv-menu cv-plus-menu" role="menu" ref={plus.ref}>
            {canAttach && (
              <button
                type="button"
                role="menuitem"
                className="cv-menu-item"
                onClick={() => {
                  plus.setOpen(false);
                  file.current?.click();
                }}
              >
                Attach a Picture…
              </button>
            )}
            {onTryExample && (
              <button
                type="button"
                role="menuitem"
                className="cv-menu-item"
                onClick={() => {
                  plus.setOpen(false);
                  onTryExample();
                  field.current?.focus();
                }}
              >
                Try a Held-Back Example
              </button>
            )}
            <button
              type="button"
              role="menuitem"
              className="cv-menu-item"
              onClick={() => {
                plus.setOpen(false);
                openSettings();
              }}
            >
              Chat Settings…
            </button>
          </div>
        )}
        {settingsPopover.open && !onSettingsElsewhere && (
          <div className="cv-menu cv-settings-pop" ref={settingsPopover.ref}>
            {settings}
          </div>
        )}

        {image && (
          <div className="cv-attachment">
            <img src={image.url} alt="" />
            <span className="cv-attachment-name">{image.name}</span>
            <button type="button" className="cv-icon-button" aria-label="Remove picture" onClick={() => onImage(null)}>
              <IconX size={12} />
            </button>
          </div>
        )}

        <textarea
          ref={field}
          className="cv-input"
          rows={1}
          placeholder={placeholder}
          aria-label="Message"
          disabled={disabled}
          value={draft}
          onChange={(e) => onDraft(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault();
              send();
            }
          }}
        />

        <input
          ref={file}
          type="file"
          accept="image/*"
          hidden
          onChange={(e) => {
            const picked = e.target.files?.[0];
            e.target.value = "";
            if (!picked) return;
            const reader = new FileReader();
            reader.onload = () => {
              if (typeof reader.result === "string") onImage({ url: reader.result, name: picked.name });
            };
            reader.readAsDataURL(picked);
          }}
        />

        <div className="cv-composer-bar">
          <div className="cv-composer-left">
            <button
              type="button"
              className="cv-round"
              aria-label="More"
              aria-haspopup="menu"
              aria-expanded={plus.open}
              title="Picture, examples and settings"
              onMouseDown={(e) => {
                // Opening is this button's job; the menu's outside-click closing would reopen it.
                if (plus.open) e.stopPropagation();
              }}
              onClick={() => plus.setOpen((v) => !v)}
            >
              <IconPlus size={14} />
            </button>
            {onToggleCompare && (
              <button
                type="button"
                className={`cv-chip ${compare ? "is-on" : ""}`}
                aria-pressed={compare}
                onClick={onToggleCompare}
              >
                Compare with Original
              </button>
            )}
            {onToggleThinking && (
              <button
                type="button"
                className={`cv-chip ${thinking ? "is-on" : ""}`}
                aria-pressed={Boolean(thinking)}
                title="Whether the model thinks before it answers"
                onClick={onToggleThinking}
              >
                Thinking · {thinking === true ? "On" : thinking === false ? "Off" : "Auto"}
              </button>
            )}
          </div>
          <div className="cv-composer-right">
            {blocked ? (
              <button type="button" className="cv-blocked" onClick={openSettings}>
                {blocked}
              </button>
            ) : (
              meter
            )}
            {busy ? (
              <button type="button" className="cv-send is-stop" aria-label="Stop" title="Stop" onClick={onStop}>
                <IconStop size={13} />
              </button>
            ) : (
              <button
                type="button"
                className="cv-send"
                aria-label="Send"
                title="Send (Enter)"
                disabled={!canSend}
                onClick={send}
              >
                <IconArrowUp size={15} />
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
