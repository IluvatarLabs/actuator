import { IconCheck, IconPuzzle } from "../components/Icons";
import type { AddonInfo } from "../types";

interface AddonsViewProps {
  addons: AddonInfo[];
  onInstall: (addonName: string) => void;
  onRefresh: () => void;
}

export function AddonsView({ addons, onInstall, onRefresh }: AddonsViewProps) {
  return (
    <div className="workspace-page">
      <div className="page-header">
        <div>
          <h1 className="page-title">Add-ons</h1>
          <p className="page-sub">
            Install optional tools in one click with live progress — no terminal commands needed.
          </p>
        </div>
        <button type="button" className="btn btn-secondary" onClick={onRefresh}>
          Refresh Status
        </button>
      </div>

      <div className="addons-grid">
        {addons.map((addon) => (
          <section key={addon.name} className="panel addon-card">
            <div className="panel-head">
              <div className="modal-title-row">
                <IconPuzzle size={16} />
                <h2>{addon.title}</h2>
              </div>
              <span className={`pill ${addon.installed ? "pill-good" : "pill-neutral"}`}>
                {addon.installed
                  ? addon.version && addon.version !== "installed"
                    ? `Installed (${addon.version})`
                    : "Installed"
                  : addon.status === "installing"
                    ? "Installing..."
                    : addon.category}
              </span>
            </div>
            <p className="muted">{addon.description}</p>
            <div className="row-between">
              <span className="muted">
                {addon.bundled_desktop ? "Bundled in desktop app" : "Optional install"}
              </span>
              {addon.installed ? (
                <span className="status-inline status-good">
                  <IconCheck size={14} /> Ready
                </span>
              ) : (
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  onClick={() => onInstall(addon.name)}
                >
                  {addon.status === "installing" ? "View Progress" : "Install Add-on"}
                </button>
              )}
            </div>
          </section>
        ))}
      </div>
    </div>
  );
}
