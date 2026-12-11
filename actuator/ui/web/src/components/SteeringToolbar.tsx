// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { words } from "../strings";
import type { SteeringChatInfo } from "../types";

interface SteeringToolbarProps {
  steeringInfo: SteeringChatInfo | null;
  reversibleSurgery: boolean;
  strength: number;
  onStrengthChange: (value: number) => void;
  disabled?: boolean;
  onBake?: () => void;
  baking?: boolean;
  bakeLabel?: string;
  bakeError?: string | null;
}

export function SteeringToolbar({
  steeringInfo,
  reversibleSurgery,
  strength,
  onStrengthChange,
  disabled = false,
  onBake,
  baking = false,
  bakeLabel = "Bake into Model",
  bakeError = null,
}: SteeringToolbarProps) {
  if (!steeringInfo && !reversibleSurgery) return null;

  const defaultStrength = steeringInfo ? steeringInfo.default_strength : 1.0;
  const clamped = Math.max(-2.0, Math.min(2.0, Number.isFinite(strength) ? strength : defaultStrength));
  const formatted = `${clamped > 0 ? "+" : ""}${clamped.toFixed(1)}`;

  return (
    <div className="v3-steer-bar" role="region" aria-label="Steering controls">
      <div className="v3-steer-main">
        {steeringInfo ? (
          <>
            <span className="v3-steer-label">
              Steering{steeringInfo.preset ? ` · ${words(steeringInfo.preset)}` : ""}
            </span>
            <label className="v3-steer-slider">
              <span className="muted">Strength</span>
              <input
                type="range"
                min={-2.0}
                max={2.0}
                step={0.1}
                value={clamped}
                disabled={disabled}
                aria-label="Steering strength"
                onChange={(e) => onStrengthChange(Number(e.target.value))}
              />
              <span className="mono v3-steer-val">{formatted}</span>
            </label>
            {Math.abs(clamped - defaultStrength) > 0.05 && (
              <button
                type="button"
                className="link"
                disabled={disabled}
                onClick={() => onStrengthChange(Math.max(-2.0, Math.min(2.0, defaultStrength)))}
              >
                Reset
              </button>
            )}
          </>
        ) : (
          <span className="v3-steer-label">
            Reversible surgery adapter <span className="muted">· Toggle Compare with Original for instant comparison</span>
          </span>
        )}
      </div>

      {onBake && (
        <div className="v3-steer-actions">
          <button type="button" className="btn btn-sm" disabled={disabled || baking} onClick={onBake}>
            {baking ? "Baking…" : bakeLabel}
          </button>
        </div>
      )}

      {bakeError && <div className="v3-steer-err tone-bad">{bakeError}</div>}
    </div>
  );
}
