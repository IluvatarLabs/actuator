// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useEffect, useState } from "react";
import { parseValue, showValue, switchDefaultOn } from "../settings";
import { productName } from "../strings";
import type { TrainOption } from "../types";

interface SettingControlProps {
  opt: TrainOption;
  /** The person's value; undefined means the setting's default. */
  value: unknown;
  onChange: (value: unknown) => void;
  id?: string;
  label?: string;
  placeholder?: string;
  disabled?: boolean;
  listId?: string;
}

/** One `actuator train` setting as the control its type calls for. */
export function SettingControl({ opt, value, onChange, id, label, placeholder, disabled, listId }: SettingControlProps) {
  const name = label || opt.name;
  if (opt.type === "switch") {
    const on = value === undefined ? switchDefaultOn(opt) : value === true;
    return (
      <input
        id={id}
        type="checkbox"
        role="switch"
        className="switch"
        aria-label={name}
        disabled={disabled}
        checked={on}
        onChange={(e) => onChange(parseValue(opt, e.target.checked))}
      />
    );
  }
  if (opt.type === "choice" && opt.choices) {
    const labelOf = (c: string | number) => (opt.name === "engine" ? productName(String(c)) : String(c));
    return (
      <select
        id={id}
        className="select"
        aria-label={name}
        disabled={disabled}
        value={value === undefined ? "" : String(value)}
        onChange={(e) => onChange(parseValue(opt, e.target.value))}
      >
        <option value="">{opt.default != null ? `Default (${labelOf(showValue(opt.default))})` : "Default"}</option>
        {opt.choices.map((c) => (
          <option key={String(c)} value={String(c)}>
            {labelOf(c)}
          </option>
        ))}
      </select>
    );
  }
  return <TextSetting opt={opt} value={value} onChange={onChange} id={id} name={name} placeholder={placeholder} disabled={disabled} listId={listId} />;
}

/** Typed text keeps what is typed ("0.", "2e-") while the value it parses to is sent. */
function TextSetting({ opt, value, onChange, id, name, placeholder, disabled, listId }: SettingControlProps & { name: string }) {
  const [text, setText] = useState(value === undefined ? "" : showValue(value));
  useEffect(() => {
    setText((prev) => (parseValue(opt, prev) === value ? prev : value === undefined ? "" : showValue(value)));
  }, [opt, value]);
  return (
    <input
      id={id}
      list={listId}
      className={`input ${opt.type === "number" ? "is-number" : ""}`}
      aria-label={name}
      disabled={disabled}
      inputMode={opt.type === "number" ? "decimal" : undefined}
      spellCheck={false}
      placeholder={
        placeholder ??
        (opt.default == null || (Array.isArray(opt.default) && opt.default.length === 0) || opt.default === ""
          ? "Default"
          : showValue(opt.default))
      }
      value={text}
      onChange={(e) => {
        setText(e.target.value);
        onChange(parseValue(opt, e.target.value));
      }}
    />
  );
}
