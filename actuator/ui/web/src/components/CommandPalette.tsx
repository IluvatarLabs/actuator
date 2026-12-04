import { useEffect, useMemo, useRef, useState } from "react";
import { IconSearch } from "./Icons";

export interface PaletteCommand {
  id: string;
  group: string;
  label: string;
  detail?: string;
  shortcut?: string;
  run: () => void;
}

interface CommandPaletteProps {
  open: boolean;
  commands: PaletteCommand[];
  onClose: () => void;
}

const MAX_VISIBLE = 14;

export function CommandPalette({ open, commands, onClose }: CommandPaletteProps) {
  const [query, setQuery] = useState("");
  const [selectedIndex, setSelectedIndex] = useState(0);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const previousFocusRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (open) {
      previousFocusRef.current = document.activeElement as HTMLElement | null;
      setQuery("");
      setSelectedIndex(0);
      inputRef.current?.focus();
      const onGlobalKey = (ev: KeyboardEvent) => {
        if (ev.key === "Escape") {
          ev.preventDefault();
          onClose();
        }
      };
      window.addEventListener("keydown", onGlobalKey);
      return () => window.removeEventListener("keydown", onGlobalKey);
    } else if (previousFocusRef.current) {
      previousFocusRef.current.focus();
      previousFocusRef.current = null;
    }
  }, [open, onClose]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return commands;
    return commands.filter(
      (c) =>
        c.label.toLowerCase().includes(q) ||
        c.group.toLowerCase().includes(q) ||
        (c.detail && c.detail.toLowerCase().includes(q)),
    );
  }, [commands, query]);

  const visible = useMemo(() => filtered.slice(0, MAX_VISIBLE), [filtered]);

  useEffect(() => {
    setSelectedIndex((prev) =>
      visible.length === 0 ? 0 : Math.min(prev, visible.length - 1),
    );
  }, [visible.length]);

  useEffect(() => {
    setSelectedIndex(0);
  }, [query]);

  if (!open) return null;

  const clampedIdx = visible.length > 0 ? Math.min(selectedIndex, visible.length - 1) : 0;
  const active = visible[clampedIdx];

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Escape") {
      e.preventDefault();
      onClose();
    } else if (e.key === "ArrowDown") {
      e.preventDefault();
      setSelectedIndex((i) => (visible.length > 0 ? Math.min(visible.length - 1, i + 1) : 0));
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setSelectedIndex((i) => (visible.length > 0 ? Math.max(0, i - 1) : 0));
    } else if (e.key === "Enter" && active) {
      e.preventDefault();
      onClose();
      active.run();
    } else if (e.key === "Tab") {
      e.preventDefault();
      inputRef.current?.focus();
    }
  };

  return (
    <div
      className="palette-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Command Palette"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
      onKeyDown={handleKeyDown}
    >
      <div className="palette-card">
        <div className="palette-input-row">
          <IconSearch size={15} className="muted" />
          <input
            ref={inputRef}
            autoFocus
            className="palette-input"
            placeholder="Jump to a project, run, stage, or command..."
            aria-label="Search commands"
            aria-activedescendant={active ? `cmd-${active.id}` : undefined}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          <kbd className="kbd">Esc</kbd>
        </div>
        <div className="palette-list" role="listbox" aria-label="Matching commands">
          {visible.length === 0 ? (
            <div className="palette-empty">No matching commands for &ldquo;{query}&rdquo;</div>
          ) : (
            visible.map((cmd, idx) => {
              const isSelected = idx === clampedIdx;
              return (
                <button
                  key={cmd.id}
                  id={`cmd-${cmd.id}`}
                  type="button"
                  role="option"
                  aria-selected={isSelected}
                  className={`palette-item ${isSelected ? "is-selected" : ""}`}
                  onMouseEnter={() => setSelectedIndex(idx)}
                  onClick={() => {
                    onClose();
                    cmd.run();
                  }}
                >
                  <span className="palette-item-main">
                    <span className="palette-item-label">{cmd.label}</span>
                    {cmd.detail && <span className="palette-item-detail">{cmd.detail}</span>}
                  </span>
                  <span className="palette-item-meta">
                    <span className="palette-item-group">{cmd.group}</span>
                    {cmd.shortcut && <kbd className="kbd">{cmd.shortcut}</kbd>}
                  </span>
                </button>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
}
