// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useEffect, useMemo, useState } from "react";
import { useApp } from "../context";
import { PathAction } from "../components/PathAction";
import { Failure } from "../components/Refusal";
import { FIT_WORDS, needsMark } from "../draft";
import { formatBytes, formatWhen, modelShort } from "../strings";
import type { CacheReport } from "../types";

interface ModelsViewProps {
  onUseModel: (id: string) => void;
}

/** The models to start from: size on disk, whether each fits, last used, Remove, Show in Finder (after LM Studio's My Models). */
export function ModelsView({ onUseModel }: ModelsViewProps) {
  const { client, catalog, doctor, jobs, ask, usable } = useApp();
  const [cache, setCache] = useState<CacheReport | null>(null);
  const [cacheError, setCacheError] = useState<unknown>(null);
  const [query, setQuery] = useState("");
  const [found, setFound] = useState<{ id: string; downloads: number | null; gated: boolean; size_bytes: number | null }[]>([]);
  const [searchError, setSearchError] = useState<unknown>(null);
  const [error, setError] = useState<unknown>(null);

  const readCache = () =>
    client.cache().then(
      (c) => (setCache(c), setCacheError(null)),
      (err) => setCacheError(err),
    );
  // Read again once an add-on can be used (the engine brings Hugging Face's library).
  useEffect(() => {
    void readCache();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [client, usable]);

  useEffect(() => {
    if (query.trim().length < 2) {
      setFound([]);
      setSearchError(null);
      return;
    }
    let live = true;
    const t = setTimeout(() => {
      client.hubModels(query.trim()).then(
        (r) => live && (setFound(r.models.slice(0, 12)), setSearchError(null)),
        (err) => live && setSearchError(err),
      );
    }, 350);
    return () => {
      live = false;
      clearTimeout(t);
    };
  }, [client, query, usable]);

  const lastUsed = useMemo(() => {
    const out = new Map<string, string>();
    for (const j of jobs) {
      const m = (j.request || {}).model;
      if (typeof m !== "string") continue;
      const id = m.split("@")[0];
      if (!out.has(id) || j.created_at > out.get(id)!) out.set(id, j.created_at);
    }
    return out;
  }, [jobs]);

  const rows = useMemo(() => {
    const ids = new Set<string>([...(catalog?.models || []).map((m) => m.id), ...(cache?.models || []).map((m) => m.id)]);
    return Array.from(ids).map((id) => ({
      id,
      entry: catalog?.models.find((m) => m.id === id) ?? null,
      cached: cache?.models.find((m) => m.id === id) ?? null,
      fit: doctor?.models?.find((m) => m.id === id) ?? null,
    }));
  }, [catalog, cache, doctor]);

  const remove = (id: string) =>
    ask({
      title: `Remove ${modelShort(id)} from this computer?`,
      message: "Its downloaded files are deleted. It downloads again the next time a run starts from it.",
      confirm: "Remove",
      danger: true,
      run: () => {
        client.deleteCachedModel(id).then(
          (c) => setCache(c),
          (err) => setError(err),
        );
      },
    });

  return (
    <div className="view">
      <header className="view-head">
        <div>
          <h1>Starting Models</h1>
          <p className="subline">
            {cache ? `${formatBytes(cache.size_bytes)} downloaded` : "The models a run can start from"}
            {catalog?.default?.id ? ` · recommended here: ${modelShort(catalog.default.id)}` : ""}
          </p>
        </div>
      </header>
      {error !== null && <Failure error={error} where={{ failed: "Can't remove the model" }} />}
      {cacheError !== null && <Failure error={cacheError} where={{ failed: "Can't list the downloaded models" }} />}

      <div className="table-wrap">
        <table className="table">
          <thead>
            <tr>
              <th>Model</th>
              <th className="num">Size</th>
              <th className="num">On disk</th>
              <th>On this computer</th>
              <th>Last used</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {rows.map(({ id, entry, cached, fit }) => (
              <tr key={id}>
                <td>
                  <div className="cell-strong">{entry?.name || modelShort(id)}</div>
                  <div className="muted mono">{id}</div>
                </td>
                <td className="num">{entry?.size_label ?? ""}</td>
                <td className="num">{cached ? formatBytes(cached.size_bytes) : ""}</td>
                <td className={needsMark(entry, catalog?.device) ? "tone-warn" : fit?.fit === "too_big" ? "tone-bad" : ""}>
                  {needsMark(entry, catalog?.device) ?? (fit ? FIT_WORDS[fit.fit] ?? fit.fit : "")}
                </td>
                <td>{lastUsed.has(id) ? formatWhen(lastUsed.get(id)) : ""}</td>
                <td className="cell-actions">
                  <button type="button" className="btn btn-sm" onClick={() => onUseModel(id)}>
                    Use
                  </button>
                  {cached?.path && <PathAction path={cached.path} onError={setError} />}
                  {cached && (
                    <button type="button" className="btn btn-sm" onClick={() => remove(id)}>
                      Remove…
                    </button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <section className="panel">
        <div className="panel-head">
          <h2>Find Another on Hugging Face</h2>
        </div>
        <input className="input" type="search" placeholder="Search models" aria-label="Search Hugging Face models" value={query} onChange={(e) => setQuery(e.target.value)} />
        {/* Said once: a refusal the list above already shows is not repeated here. */}
        {searchError !== null && cacheError === null && <Failure error={searchError} where={{ failed: "Can't search Hugging Face" }} />}
        {found.length > 0 && (
          <div className="list">
            {found.map((m) => (
              <div key={m.id} className="list-row">
                <span className="list-main mono">{m.id}</span>
                <span className="muted">
                  {[m.size_bytes != null ? formatBytes(m.size_bytes) : null, m.downloads != null ? `${m.downloads.toLocaleString()} downloads` : null, m.gated ? "needs access" : null]
                    .filter(Boolean)
                    .join(" · ")}
                </span>
                <button type="button" className="btn btn-sm" onClick={() => onUseModel(m.id)}>
                  Use
                </button>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
