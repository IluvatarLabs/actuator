// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useMemo, useState } from "react";
import { IconPlus } from "../Icons";
import type { PipelineBlockMeta, PipelineStageGroup } from "../../types";

interface PaletteProps {
  blocks: PipelineBlockMeta[];
  stages: PipelineStageGroup[];
  allowAbliteration: boolean;
  error: string | null;
  busy: boolean;
  onAdd: (block: PipelineBlockMeta) => void;
}

export function Palette({ blocks, stages, allowAbliteration, error, busy, onAdd }: PaletteProps) {
  const [query, setQuery] = useState("");
  const [stageFilter, setStageFilter] = useState<number | "all">("all");

  const groups = useMemo(() => {
    const q = query.trim().toLowerCase();
    const filtered = blocks.filter((b) => {
      if (stageFilter !== "all" && b.stage_index !== stageFilter) return false;
      if (!q) return true;
      return (
        b.label.toLowerCase().includes(q) ||
        b.kind.toLowerCase().includes(q) ||
        b.description.toLowerCase().includes(q) ||
        b.stage_label.toLowerCase().includes(q)
      );
    });
    const byStage = new Map<number, PipelineBlockMeta[]>();
    for (const b of filtered) {
      const list = byStage.get(b.stage_index) ?? [];
      list.push(b);
      byStage.set(b.stage_index, list);
    }
    return stages
      .filter((s) => byStage.has(s.index))
      .map((s) => ({ ...s, items: byStage.get(s.index)! }));
  }, [blocks, stages, query, stageFilter]);

  return (
    <section className="panel pb-palette-panel" aria-label="Block palette">
      <div className="panel-head">
        <h2>Blocks</h2>
        <span className="muted">{blocks.length} available</span>
      </div>
      <div className="pb-palette-tools">
        <input
          className="input input-sm"
          type="search"
          aria-label="Filter blocks"
          placeholder="Search blocks…"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
        <select
          className="select input-sm"
          aria-label="Filter stage"
          value={String(stageFilter)}
          onChange={(e) => setStageFilter(e.target.value === "all" ? "all" : Number(e.target.value))}
        >
          <option value="all">All stages</option>
          {stages.map((s) => (
            <option key={s.index} value={s.index}>
              Stage {s.index} · {s.label}
            </option>
          ))}
        </select>
      </div>
      {error && <div className="banner banner-warn">Could not load blocks: {error}</div>}
      {groups.length === 0 ? (
        <p className="muted note">{blocks.length === 0 ? "Loading blocks…" : "No matching blocks."}</p>
      ) : (
        <div className="pb-palette-scroll">
          {groups.map((g) => (
            <div key={g.index} className="pb-palette-group">
              <div className="pb-palette-head">
                Stage {g.index} · {g.label}
              </div>
              <div className="pb-palette-list">
                {g.items.map((block) => {
                  const locked = block.requires_expert_abliteration && !allowAbliteration;
                  return (
                    <div key={block.kind} className={`pb-palette-item ${locked ? "is-locked" : ""}`}>
                      <div className="pb-palette-item-top">
                        <strong>{block.label}</strong>
                        <button
                          type="button"
                          className="btn btn-sm"
                          disabled={locked || busy}
                          title={locked ? "Unlock in Settings → For Experts" : `Add ${block.label}`}
                          onClick={() => onAdd(block)}
                        >
                          <IconPlus size={12} /> Add
                        </button>
                      </div>
                      <div className="pb-palette-item-desc muted">
                        {locked ? "Locked — enable in Settings → For Experts" : block.description}
                      </div>
                      <div className="pb-palette-chips">
                        <code className="pb-hw-chip mono">{block.kind}</code>
                        {block.requires_linux_docker && <span className="pb-hw-chip">Linux + Docker</span>}
                        {block.requires_cuda_gpus > 0 && (
                          <span className="pb-hw-chip">
                            {block.requires_cuda_gpus}× CUDA
                          </span>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}
