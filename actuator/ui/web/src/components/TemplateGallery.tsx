// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useMemo, useState } from "react";
import { useApp } from "../context";
import { modelShort, words } from "../strings";
import type { CatalogRecipe } from "../types";

const CATEGORY_LABELS: Record<string, string> = {
  sft: "SFT",
  preference: "Preference",
  safety: "Safety",
  rl: "RL",
  science: "Science",
  compress: "Compress",
  vision: "Vision",
  distill: "Distill",
  embed: "Embeddings",
  harness: "Agent Harnesses",
};

const CATEGORY_ORDER = ["sft", "preference", "safety", "rl", "science", "compress", "vision", "distill", "embed", "harness"];

interface TemplateGalleryProps {
  onUseTemplate: (recipe: CatalogRecipe) => void;
}

export function TemplateGallery({ onUseTemplate }: TemplateGalleryProps) {
  const { recipes } = useApp();
  const catalog = recipes?.catalog ?? [];
  const [category, setCategory] = useState<string>("all");
  const [query, setQuery] = useState("");
  const [expanded, setExpanded] = useState(false);

  const categories = useMemo(() => {
    const present = new Set(catalog.map((r) => (r.category || "other").toLowerCase()));
    const ordered = CATEGORY_ORDER.filter((c) => present.has(c));
    for (const c of present) {
      if (!ordered.includes(c)) ordered.push(c);
    }
    return ordered;
  }, [catalog]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return catalog.filter((r) => {
      const cat = (r.category || "other").toLowerCase();
      if (category !== "all" && cat !== category) return false;
      if (!q) return true;
      const haystack = `${r.title || ""} ${r.id} ${r.model || ""} ${r.method || ""} ${r.description || ""} ${r.hardware || ""}`.toLowerCase();
      return haystack.includes(q);
    });
  }, [catalog, category, query]);

  if (catalog.length === 0) return null;

  const visible = expanded ? filtered : filtered.slice(0, 6);

  return (
    <section className="panel template-gallery" aria-label="Recipe templates">
      <div className="panel-head">
        <div>
          <h2>Recipe Templates</h2>
          <span className="muted">
            {catalog.length} ready-to-run templates across {categories.length} categories — pick one to prefill Setup.
          </span>
        </div>
        <input
          type="search"
          className="input template-search"
          placeholder="Filter templates…"
          aria-label="Filter recipe templates"
          value={query}
          onChange={(e) => {
            setQuery(e.target.value);
            if (e.target.value.trim()) setExpanded(true);
          }}
        />
      </div>

      <div className="chips" role="tablist" aria-label="Template categories">
        <button
          type="button"
          role="tab"
          aria-selected={category === "all"}
          className={`chip ${category === "all" ? "is-on" : ""}`}
          onClick={() => setCategory("all")}
        >
          All ({catalog.length})
        </button>
        {categories.map((cat) => {
          const count = catalog.filter((r) => (r.category || "other").toLowerCase() === cat).length;
          return (
            <button
              key={cat}
              type="button"
              role="tab"
              aria-selected={category === cat}
              className={`chip ${category === cat ? "is-on" : ""}`}
              onClick={() => setCategory(cat)}
            >
              {CATEGORY_LABELS[cat] ?? words(cat)} ({count})
            </button>
          );
        })}
      </div>

      {filtered.length === 0 ? (
        <p className="muted">No recipe templates match that filter.</p>
      ) : (
        <>
          <div className="template-grid">
            {visible.map((recipe) => {
              const cat = (recipe.category || "other").toLowerCase();
              const isStagePipeline = Array.isArray(recipe.stages) && recipe.stages.length > 0;
              const stepCount = Array.isArray(recipe.steps?.steps) ? recipe.steps.steps.length : 0;
              return (
                <article key={recipe.id} className="template-card">
                  <div className="template-card-head">
                    <span className="template-badge">{CATEGORY_LABELS[cat] ?? words(cat)}</span>
                    {stepCount > 0 && <span className="template-badge">{stepCount} steps</span>}
                    {isStagePipeline && <span className="template-badge">{recipe.stages!.length} stages</span>}
                    {typeof recipe.min_vram_gb === "number" && (
                      <span className="muted template-vram">{recipe.min_vram_gb} GB</span>
                    )}
                    {recipe.available === false && (
                      <span className="tone-warn template-vram" title={recipe.hardware_note || undefined}>
                        Hardware mismatch
                      </span>
                    )}
                  </div>
                  <h3 className="template-title">{recipe.title || recipe.id}</h3>
                  {recipe.description && <p className="template-desc">{recipe.description}</p>}
                  <div className="template-foot">
                    <span className="mono muted truncate" title={recipe.model || recipe.id}>
                      {recipe.model
                        ? modelShort(recipe.model)
                        : stepCount > 0
                          ? `${stepCount} steps`
                          : isStagePipeline
                            ? `${recipe.stages!.length} stages`
                            : recipe.method || "recipe"}
                    </span>
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() => onUseTemplate(recipe)}
                    >
                      Use Template
                    </button>
                  </div>
                </article>
              );
            })}
          </div>
          {filtered.length > 6 && (
            <div className="row-actions">
              <button
                type="button"
                className="link"
                onClick={() => setExpanded((v) => !v)}
              >
                {expanded ? "Show fewer templates" : `Show all ${filtered.length} templates`}
              </button>
            </div>
          )}
        </>
      )}
    </section>
  );
}
