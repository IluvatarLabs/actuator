// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useEffect, useMemo, useRef, useState } from "react";
import { IconSearch } from "./Icons";

export interface PaletteItem {
  id: string;
  group: string;
  label: string;
  detail?: string;
  /** Words it is also found by, not shown (a setting's command-line name). */
  keywords?: string;
  key?: string;
  run: () => void;
}

interface CommandPaletteProps {
  open: boolean;
  items: PaletteItem[];
  onClose: () => void;
}

/** ⌘K finds projects, runs, settings and commands. */
export function CommandPalette({ open, items, onClose }: CommandPaletteProps) {
  const [query, setQuery] = useState("");
  const [active, setActive] = useState(0);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const listRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (open) {
      setQuery("");
      setActive(0);
      setTimeout(() => inputRef.current?.focus(), 0);
    }
  }, [open]);

  const shown = useMemo(() => {
    const words = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
    if (words.length === 0) return items.filter((i) => i.group === "Commands" || i.group === "Projects");
    return items.filter((i) => {
      const hay = `${i.label} ${i.detail || ""} ${i.keywords || ""} ${i.group}`.toLowerCase();
      return words.every((w) => hay.includes(w));
    });
  }, [items, query]);

  useEffect(() => setActive(0), [query]);
  useEffect(() => {
    listRef.current?.querySelector(`[data-index="${active}"]`)?.scrollIntoView({ block: "nearest" });
  }, [active]);

  if (!open) return null;

  const choose = (item: PaletteItem | undefined) => {
    if (!item) return;
    onClose();
    item.run();
  };

  let lastGroup = "";
  return (
    <div className="sheet-backdrop is-top" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="palette" role="dialog" aria-modal="true" aria-label="Find">
        <div className="palette-search">
          <IconSearch size={16} />
          <input
            ref={inputRef}
            value={query}
            placeholder="Find a project, run, setting or command"
            aria-label="Find"
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Escape") {
                e.preventDefault();
                onClose();
              } else if (e.key === "ArrowDown") {
                e.preventDefault();
                setActive((a) => Math.min(shown.length - 1, a + 1));
              } else if (e.key === "ArrowUp") {
                e.preventDefault();
                setActive((a) => Math.max(0, a - 1));
              } else if (e.key === "Enter") {
                e.preventDefault();
                choose(shown[active]);
              }
            }}
          />
        </div>
        <div ref={listRef} className="palette-list" role="listbox" aria-label="Results">
          {shown.length === 0 && <p className="palette-empty">Nothing matches “{query}”.</p>}
          {shown.map((item, idx) => {
            const head = item.group !== lastGroup ? item.group : null;
            lastGroup = item.group;
            return (
              <div key={item.id}>
                {head && <div className="palette-group">{head}</div>}
                <button
                  type="button"
                  role="option"
                  aria-selected={idx === active}
                  data-index={idx}
                  className={`palette-item ${idx === active ? "is-active" : ""}`}
                  onMouseMove={() => setActive(idx)}
                  onClick={() => choose(item)}
                >
                  <span className="palette-label">{item.label}</span>
                  {item.detail && <span className="palette-detail">{item.detail}</span>}
                  {item.key && <kbd>{item.key}</kbd>}
                </button>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
