// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useEffect, useRef, type ReactNode } from "react";

interface SheetProps {
  title: string;
  children: ReactNode;
  actions: ReactNode;
  onClose: () => void;
  wide?: boolean;
}

/** A sheet over the window (Apple's modal sheet): Escape closes, focus returns where it was. */
export function Sheet({ title, children, actions, onClose, wide }: SheetProps) {
  const ref = useRef<HTMLDivElement | null>(null);
  const close = useRef(onClose);
  close.current = onClose;

  useEffect(() => {
    const prev = document.activeElement as HTMLElement | null;
    const first = ref.current?.querySelector<HTMLElement>("[data-autofocus], .btn-primary, button");
    first?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        close.current();
      }
    };
    window.addEventListener("keydown", onKey, true);
    return () => {
      window.removeEventListener("keydown", onKey, true);
      prev?.focus?.();
    };
  }, []);

  return (
    <div className="sheet-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div ref={ref} className={`sheet ${wide ? "is-wide" : ""}`} role="dialog" aria-modal="true" aria-label={title}>
        <h2 className="sheet-title">{title}</h2>
        <div className="sheet-body">{children}</div>
        <div className="sheet-actions">{actions}</div>
      </div>
    </div>
  );
}

export interface ConfirmRequest {
  title: string;
  message: string;
  confirm: string;
  cancel?: string;
  danger?: boolean;
  run: () => void;
}

export function Confirm({ request, onClose }: { request: ConfirmRequest; onClose: () => void }) {
  return (
    <Sheet
      title={request.title}
      onClose={onClose}
      actions={
        <>
          <button type="button" className="btn" data-autofocus onClick={onClose}>
            {request.cancel || "Cancel"}
          </button>
          <button
            type="button"
            className={`btn ${request.danger ? "btn-danger" : "btn-primary"}`}
            onClick={() => {
              onClose();
              request.run();
            }}
          >
            {request.confirm}
          </button>
        </>
      }
    >
      <p>{request.message}</p>
    </Sheet>
  );
}
