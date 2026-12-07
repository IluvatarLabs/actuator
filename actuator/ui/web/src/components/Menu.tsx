// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useEffect, useLayoutEffect, useRef, useState } from "react";

export interface MenuItem {
  label: string;
  detail?: string;
  disabled?: boolean;
  danger?: boolean;
  run: () => void;
}

export type MenuEntry = MenuItem | "separator";

interface MenuProps {
  /** Screen position to open at (a button's corner, or the pointer for a right-click). */
  at: { x: number; y: number; alignRight?: boolean };
  items: MenuEntry[];
  onClose: () => void;
  label: string;
}

/** A native-style pull-down / context menu: arrows move, Return chooses, Escape closes. */
export function Menu({ at, items, onClose, label }: MenuProps) {
  const ref = useRef<HTMLDivElement | null>(null);
  const [pos, setPos] = useState({ left: at.x, top: at.y });
  const enabled = items.flatMap((it, i) => (it !== "separator" && !it.disabled ? [i] : []));
  const [active, setActive] = useState(enabled[0] ?? -1);

  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    let left = at.alignRight ? at.x - rect.width : at.x;
    let top = at.y;
    left = Math.max(8, Math.min(left, window.innerWidth - rect.width - 8));
    if (top + rect.height > window.innerHeight - 8) top = Math.max(8, at.y - rect.height);
    setPos({ left, top });
    el.focus();
  }, [at.x, at.y, at.alignRight]);

  useEffect(() => {
    const onDown = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) onClose();
    };
    const onBlur = () => onClose();
    window.addEventListener("mousedown", onDown, true);
    window.addEventListener("blur", onBlur);
    return () => {
      window.removeEventListener("mousedown", onDown, true);
      window.removeEventListener("blur", onBlur);
    };
  }, [onClose]);

  const choose = (idx: number) => {
    const item = items[idx];
    if (!item || item === "separator" || item.disabled) return;
    onClose();
    item.run();
  };

  return (
    <div
      ref={ref}
      className="menu"
      role="menu"
      aria-label={label}
      tabIndex={-1}
      style={{ left: pos.left, top: pos.top }}
      onKeyDown={(e) => {
        const at = enabled.indexOf(active);
        if (e.key === "Escape") {
          e.preventDefault();
          e.stopPropagation();
          onClose();
        } else if (e.key === "ArrowDown") {
          e.preventDefault();
          setActive(enabled[Math.min(enabled.length - 1, at + 1)] ?? active);
        } else if (e.key === "ArrowUp") {
          e.preventDefault();
          setActive(enabled[Math.max(0, at - 1)] ?? active);
        } else if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          choose(active);
        }
      }}
    >
      {items.map((item, idx) =>
        item === "separator" ? (
          <div key={`sep-${idx}`} className="menu-sep" role="separator" />
        ) : (
          <button
            key={item.label}
            type="button"
            role="menuitem"
            className={`menu-item ${idx === active ? "is-active" : ""} ${item.danger ? "is-danger" : ""}`}
            disabled={item.disabled}
            onMouseEnter={() => !item.disabled && setActive(idx)}
            onClick={() => choose(idx)}
          >
            <span>{item.label}</span>
            {item.detail && <span className="menu-detail">{item.detail}</span>}
          </button>
        ),
      )}
    </div>
  );
}

/** Open state for a menu anchored under a button. */
export function useMenu() {
  const [at, setAt] = useState<{ x: number; y: number; alignRight?: boolean } | null>(null);
  return {
    at,
    openUnder: (el: HTMLElement, alignRight = false) => {
      const r = el.getBoundingClientRect();
      setAt({ x: alignRight ? r.right : r.left, y: r.bottom + 4, alignRight });
    },
    openAt: (x: number, y: number) => setAt({ x, y }),
    close: () => setAt(null),
  };
}
