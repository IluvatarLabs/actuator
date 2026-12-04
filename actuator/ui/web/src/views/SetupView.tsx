import { useEffect, useRef, useState } from "react";
import type { ActuatorClient } from "../api";
import {
  BUILTIN_RL_ENVIRONMENTS,
  BUILTIN_RL_REWARDS,
  GOAL_OPTIONS,
  SHAPE_LABELS,
  TARGET_LABELS,
  describeRefusal,
  formatBytes,
} from "../strings";
import type {
  AddonInfo,
  DataPreviewResponse,
  DoctorReport,
  LocalModelsResponse,
  ModelCatalogEntry,
  QaPair,
  RemedyItem,
  SetupDraft,
  TrainPreviewResponse,
} from "../types";
import type { InspectorTab } from "../components/Inspector";
import {
  IconAlert,
  IconCheck,
  IconPlay,
  IconPlus,
  IconTrash,
  IconUpload,
} from "../components/Icons";

interface SetupViewProps {
  client: ActuatorClient;
  draft: SetupDraft;
  onChangeDraft: (patch: Partial<SetupDraft>) => void;
  models: ModelCatalogEntry[];
  doctor: DoctorReport | null;
  addons: AddonInfo[];
  preview: TrainPreviewResponse | null;
  previewError: string | null;
  previewLoading: boolean;
  changedCount: number;
  onOpenInspector: (tab?: InspectorTab) => void;
  onRequestAddon: (addonName: string, onReady?: () => void) => void;
  onOpenAddons: () => void;
  onOpenModels: () => void;
  onOpenServer: () => void;
  onStartTrain: () => Promise<void>;
  onStartGenerateDocs: () => Promise<void>;
  submitting: boolean;
  submitError: string | null;
}

const SAMPLE_SYSTEM = "You are a concise, accurate customer support assistant.";

const SAMPLE_QA: QaPair[] = [
  { id: "sample-01", system: SAMPLE_SYSTEM, prompt: "How do I reset my account password if I no longer have access to my old email?", completion: "Contact support with your account ID and a recent invoice number. Once verified, we update your primary email and send a one-time reset link." },
  { id: "sample-02", system: SAMPLE_SYSTEM, prompt: "What is the standard return window for hardware orders?", completion: "Hardware orders can be returned within 30 calendar days of delivery in original packaging for a full refund." },
  { id: "sample-03", system: SAMPLE_SYSTEM, prompt: "How can I export my billing history as a CSV file?", completion: "Open Settings, choose Billing, select the date range you need, and click Export CSV in the top-right corner." },
  { id: "sample-04", system: SAMPLE_SYSTEM, prompt: "Can I pause a monthly subscription instead of canceling it?", completion: "Yes. Under Billing > Plan, choose Pause Subscription for up to 60 days. Your workspace data stays intact while paused." },
  { id: "sample-05", system: SAMPLE_SYSTEM, prompt: "Why did my webhook delivery fail with status 408?", completion: "Status 408 means your endpoint did not respond within 10 seconds. Return HTTP 200 immediately and process the event payload asynchronously." },
  { id: "sample-06", system: SAMPLE_SYSTEM, prompt: "How do I add a second administrator to our team workspace?", completion: "Go to Settings > Members, invite the person by email, and set their role to Administrator." },
  { id: "sample-07", system: SAMPLE_SYSTEM, prompt: "Does the desktop client work offline without an internet connection?", completion: "Yes. Local models and cached projects run completely offline; an internet connection is only needed when downloading new checkpoints or pushing to a hub." },
  { id: "sample-08", system: SAMPLE_SYSTEM, prompt: "How do I rotate my API access key without downtime?", completion: "Create a second active key under Settings > API Keys, update your clients to the new key, confirm traffic switches over, and revoke the previous key." },
  { id: "sample-09", system: SAMPLE_SYSTEM, prompt: "What file formats are accepted for bulk customer imports?", completion: "Bulk imports accept UTF-8 encoded CSV, JSON, and JSON Lines files up to 2 GB per upload." },
  { id: "sample-10", system: SAMPLE_SYSTEM, prompt: "Why is my invoice showing VAT when our company is tax-exempt?", completion: "Add your tax exemption certificate under Billing > Tax Details. Future invoices automatically reflect the exemption, and support can credit the recent charge." },
  { id: "sample-11", system: SAMPLE_SYSTEM, prompt: "How long are audit logs retained on standard plans?", completion: "Standard plans retain searchable audit logs for 90 days. Enterprise plans retain logs for 365 days with optional archive export." },
  { id: "sample-12", system: SAMPLE_SYSTEM, prompt: "Can I transfer ownership of a project to another team member?", completion: "Yes. Open Project Settings, choose Transfer Ownership, and select any existing workspace administrator." },
  { id: "sample-13", system: SAMPLE_SYSTEM, prompt: "What happens to scheduled reports when a user leaves the organization?", completion: "Reports owned by a deactivated account pause automatically until an administrator reassigns them to an active member." },
  { id: "sample-14", system: SAMPLE_SYSTEM, prompt: "How do I enable two-factor authentication using an authenticator app?", completion: "Visit Profile > Security, click Enable Two-Factor Auth, scan the QR code with your authenticator app, and save the recovery codes offline." },
  { id: "sample-15", system: SAMPLE_SYSTEM, prompt: "Why did my CSV upload report a column mismatch error?", completion: "Verify that the first row contains column headers with no trailing empty commas and that the file is saved as UTF-8 without a BOM." },
  { id: "sample-16", system: SAMPLE_SYSTEM, prompt: "Is there a rate limit on the REST API?", completion: "Standard workspaces allow 120 requests per minute per key. Responses include X-RateLimit-Remaining and Retry-After headers." },
  { id: "sample-17", system: SAMPLE_SYSTEM, prompt: "How can I change the default timezone for workspace timestamps?", completion: "Open Workspace Settings > Localization and select your preferred IANA timezone. All charts and exports update immediately." },
  { id: "sample-18", system: SAMPLE_SYSTEM, prompt: "Can we restrict login access to our corporate single sign-on provider?", completion: "Yes. Configure SAML or OIDC under Settings > Identity and toggle Enforce SSO once you verify a test sign-in." },
  { id: "sample-19", system: SAMPLE_SYSTEM, prompt: "How do I restore a deleted project?", completion: "Deleted projects stay in Trash for 14 days. Open Trash from the sidebar and click Restore to recover files and history." },
  { id: "sample-20", system: SAMPLE_SYSTEM, prompt: "Why are email notifications landing in our spam folder?", completion: "Add our sending domain to your mail server allowlist and verify that SPF and DKIM records pass in your email gateway logs." },
  { id: "sample-21", system: SAMPLE_SYSTEM, prompt: "What is the maximum number of rows allowed in one dataset upload?", completion: "There is no hard row cap, provided the file stays under the 2 GB upload limit and fits available disk space." },
  { id: "sample-22", system: SAMPLE_SYSTEM, prompt: "How do I verify the integrity of a downloaded release installer?", completion: "Compare the SHA-256 hash of the downloaded installer against the checksums-sha256.txt file published alongside the release." },
  { id: "sample-23", system: SAMPLE_SYSTEM, prompt: "Can I connect the app to a remote Linux GPU workstation over SSH?", completion: "Yes. Forward the server port over SSH or bind with --allow-remote, then enter the URL and bearer token under Hardware & Remote." },
  { id: "sample-24", system: SAMPLE_SYSTEM, prompt: "How do I clear cached model weights to free disk space?", completion: "Open Starting Models, scroll to Downloaded Local Models, and click the trash icon next to any checkpoint you no longer need." },
  { id: "sample-25", system: SAMPLE_SYSTEM, prompt: "Why does the upload reject a binary Excel file with an unsupported format notice?", completion: "Ensure the file uses the .xlsx extension rather than the older .xls binary format, then re-upload." },
  { id: "sample-26", system: SAMPLE_SYSTEM, prompt: "How can I switch between light and dark appearance?", completion: "Click the sun or moon icon in the top-left sidebar, or choose System, Light, or Dark under Hardware & Remote." },
  { id: "sample-27", system: SAMPLE_SYSTEM, prompt: "What should I do if a scheduled job stays in the queued state?", completion: "Only one GPU job executes at a time. Wait for the active job to finish, or cancel an unneeded active job from the Training view." },
  { id: "sample-28", system: SAMPLE_SYSTEM, prompt: "How do I compare outputs from two different runs side by side?", completion: "Open the project overview, check two to four runs in the table, and click Compare Runs to overlay loss curves and diff settings." },
  { id: "sample-29", system: SAMPLE_SYSTEM, prompt: "Can I cancel a run and still keep the weights trained so far?", completion: "Use Stop & Save during an active run to finish the current step cleanly, save the weights, and compute a verdict. Cancel aborts immediately." },
  { id: "sample-30", system: SAMPLE_SYSTEM, prompt: "How do I report a bug with enough detail for engineering to reproduce it?", completion: "Run the built-in diagnostics check, copy the hardware and version summary, and include the exact steps and error message." },
  { id: "sample-31", system: SAMPLE_SYSTEM, prompt: "Do you support annual billing with a purchase order?", completion: "Yes. Annual plans over 10 seats support invoicing and purchase orders with net-30 payment terms." },
  { id: "sample-32", system: SAMPLE_SYSTEM, prompt: "How do I update my credit card without interrupting service?", completion: "Open Billing > Payment Methods, add the new card, mark it as default, and remove the expired card." },
  { id: "sample-33", system: SAMPLE_SYSTEM, prompt: "Why did my API request return HTTP 401 Unauthorized?", completion: "Confirm that you sent the Authorization: Bearer header with the current session token and no extra trailing whitespace." },
  { id: "sample-34", system: SAMPLE_SYSTEM, prompt: "Can multiple team members share a read-only link to a report?", completion: "Export the report summary as Markdown or JSON and share it directly, or grant Viewer permissions to team members in the workspace." },
  { id: "sample-35", system: SAMPLE_SYSTEM, prompt: "How do I filter training examples before starting a run?", completion: "Click Preview rows in the Training Data card to inspect detected columns, remap fields, and confirm row counts before launching." },
  { id: "sample-36", system: SAMPLE_SYSTEM, prompt: "What happens if my laptop sleeps during a long local run?", completion: "The desktop app requests an active sleep-prevention assertion while jobs are running, and rolling checkpoints allow resuming if interrupted." },
];

const DEPTH_META: Record<SetupDraft["preset"], { label: string; desc: string }> = {
  fast: {
    label: "Quick try",
    desc: "20-step smoke run to confirm data format and memory fit.",
  },
  balanced: {
    label: "Balanced",
    desc: "1 full pass with coherent LoRA defaults and rolling checkpoints.",
  },
  best: {
    label: "Thorough",
    desc: "Multi-epoch schedule with best development checkpoint selection.",
  },
  "low-memory": {
    label: "Low Memory",
    desc: "4-bit QLoRA + paged 8-bit AdamW for smaller GPUs.",
  },
};

export function qaPairsToJsonl(pairs: SetupDraft["qaPairs"]): string {
  return pairs
    .filter((p) => p.prompt.trim() || p.completion.trim())
    .map((p) => {
      if (p.system.trim()) {
        return JSON.stringify({
          messages: [
            { role: "system", content: p.system.trim() },
            { role: "user", content: p.prompt.trim() },
            { role: "assistant", content: p.completion.trim() },
          ],
        });
      }
      return JSON.stringify({ prompt: p.prompt.trim(), completion: p.completion.trim() });
    })
    .join("\n");
}

function findSetting(
  preview: TrainPreviewResponse | null,
  key: string,
): { key: string; value: unknown; why?: string } | undefined {
  return preview?.settings?.find((s) => s.key === key);
}

export function SetupView({
  client,
  draft,
  onChangeDraft,
  models,
  doctor,
  addons,
  preview,
  previewError,
  previewLoading,
  changedCount,
  onOpenInspector,
  onRequestAddon,
  onOpenAddons,
  onOpenModels,
  onOpenServer,
  onStartTrain,
  onStartGenerateDocs,
  submitting,
  submitError,
}: SetupViewProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const docInputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [uploadPct, setUploadPct] = useState<number | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [dataPreview, setDataPreview] = useState<DataPreviewResponse | null>(null);
  const [dataPreviewErr, setDataPreviewErr] = useState<string | null>(null);
  const [showRowPreview, setShowRowPreview] = useState(false);
  const [showAllQa, setShowAllQa] = useState(false);
  const [paramMode, setParamMode] = useState<"basic" | "advanced">("basic");
  const [showModelPicker, setShowModelPicker] = useState(false);
  const [rlMode, setRlMode] = useState<"env" | "reward">(() =>
    draft.rlReward && !draft.rlEnvironment ? "reward" : "env",
  );

  const [hubQuery, setHubQuery] = useState("");
  const [hubResults, setHubResults] = useState<
    { id: string; revision: string | null; downloads: number | null; gated: boolean }[]
  >([]);
  const [hubSearching, setHubSearching] = useState(false);
  const [localModels, setLocalModels] = useState<LocalModelsResponse | null>(null);

  useEffect(() => {
    if (draft.inputMode !== "documents") return;
    let active = true;
    client
      .localModels()
      .then((res) => {
        if (!active) return;
        setLocalModels(res);
        if (!draft.docLocalModel && res.recommended) {
          onChangeDraft({
            docLocalModel: res.recommended.spec || res.recommended.id,
            docBackend: res.recommended.backend,
            docEndpoint: res.recommended.endpoint || "http://127.0.0.1:11434",
          });
        }
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [draft.inputMode, client]);

  useEffect(() => {
    let cancelled = false;
    const timer = setTimeout(async () => {
      const payload: Record<string, unknown> = {
        columns: Object.keys(draft.columns).length > 0 ? draft.columns : undefined,
        goal:
          draft.goal === "auto" || draft.goal === "grpo" ? undefined : draft.goal,
      };
      if (draft.inputMode === "upload" && draft.uploadedFile) {
        if (draft.uploadedFile.kind === "document") {
          setDataPreview(null);
          return;
        }
        payload.source = draft.uploadedFile.path;
      } else if (draft.inputMode === "paste") {
        const text =
          draft.pasteSubMode === "qa" ? qaPairsToJsonl(draft.qaPairs) : draft.rawText.trim();
        if (!text) {
          setDataPreview(null);
          setDataPreviewErr(null);
          return;
        }
        payload.source_text = text;
        payload.source_name = draft.pasteSubMode === "qa" ? "examples.jsonl" : draft.rawFormat;
      } else if (draft.inputMode === "hub" && draft.hubDataset.trim()) {
        payload.source = draft.hubDataset.trim();
      } else {
        setDataPreview(null);
        setDataPreviewErr(null);
        return;
      }

      try {
        const res = await client.dataPreview(payload);
        if (!cancelled) {
          setDataPreview(res);
          setDataPreviewErr(null);
        }
      } catch (err) {
        if (!cancelled) {
          setDataPreview(null);
          setDataPreviewErr((err as Error).message);
        }
      }
    }, 280);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [
    client,
    draft.inputMode,
    draft.pasteSubMode,
    draft.uploadedFile,
    draft.qaPairs,
    draft.rawText,
    draft.rawFormat,
    draft.hubDataset,
    draft.columns,
    draft.goal,
  ]);

  const handleUpload = async (file: File, target: "dataset" | "document") => {
    setUploadError(null);
    setUploadPct(0.05);
    try {
      const record = await client.uploadFile(file, draft.project, (p) => setUploadPct(p));
      if (target === "document" || record.kind === "document") {
        onChangeDraft({
          uploadedDoc: record,
          inputMode: "documents",
          project: draft.project || record.filename.replace(/\.[^.]+$/, ""),
        });
      } else {
        onChangeDraft({
          uploadedFile: record,
          inputMode: "upload",
          project: draft.project || record.filename.replace(/\.[^.]+$/, ""),
        });
      }
    } catch (err) {
      setUploadError((err as Error).message);
    } finally {
      setUploadPct(null);
    }
  };

  const loadSampleProject = () => {
    setShowAllQa(false);
    onChangeDraft({
      project: draft.project || "Support Replies",
      inputMode: "paste",
      pasteSubMode: "qa",
      qaPairs: SAMPLE_QA,
    });
  };

  const searchHub = async () => {
    if (!hubQuery.trim()) return;
    setHubSearching(true);
    try {
      const res = await client.hubDatasets(hubQuery.trim());
      setHubResults(res.datasets);
    } catch (err) {
      setDataPreviewErr((err as Error).message);
    } finally {
      setHubSearching(false);
    }
  };

  const applyRemedy = (remedy: RemedyItem) => {
    if (remedy.recipe) {
      if (remedy.recipe === "low-memory") {
        onChangeDraft({ preset: "low-memory", adaptation: "qlora" });
      } else if (
        remedy.recipe === "fast" ||
        remedy.recipe === "balanced" ||
        remedy.recipe === "best"
      ) {
        onChangeDraft({ preset: remedy.recipe });
      }
    } else if (remedy.set) {
      onChangeDraft({ overrides: { ...draft.overrides, ...remedy.set } });
    } else if (remedy.choose === "model") {
      onOpenModels();
    } else if (remedy.choose === "data") {
      fileInputRef.current?.click();
    } else if (remedy.choose === "reward") {
      setRlMode("reward");
      onChangeDraft({ goal: "grpo", rlReward: draft.rlReward || "trl:accuracy_reward" });
    }
  };

  const setOverride = (key: string, raw: string) => {
    const next = { ...draft.overrides };
    const trimmed = raw.trim();
    if (!trimmed) {
      delete next[key];
    } else {
      const num = Number(trimmed);
      next[key] = !Number.isNaN(num) ? num : trimmed;
    }
    onChangeDraft({ overrides: next });
  };

  // Real detected engine availability from /v0/doctor (null means ready, string means missing reason)
  const trainingEngines = doctor?.engines
    ? Object.entries(doctor.engines).filter(([name]) => name !== "vllm")
    : [];
  const availableEngines = trainingEngines
    .filter(([, reason]) => reason === null)
    .map(([name]) => name);
  const noEngineInstalled = trainingEngines.length > 0 && availableEngines.length === 0;

  const previewEngineSetting = findSetting(preview, "training.engine")?.value;
  const resolvedEngineLabel = (() => {
    if (noEngineInstalled) return "None installed";
    if (typeof previewEngineSetting === "string" && previewEngineSetting) {
      return previewEngineSetting;
    }
    if (draft.engine !== "actuator") return draft.engine;
    if (doctor?.engines?.mlx === null && doctor.device === "mps") return "mlx (Apple Silicon)";
    if (doctor?.engines?.actuator === null) return "actuator";
    if (availableEngines.length > 0) return availableEngines[0];
    return "Auto";
  })();

  const documentsAddon = addons.find((a) => a.name === "documents");
  const fitByModel = new Map((doctor?.models || []).map((m) => [m.id, m]));
  const selectedModelEntry = models.find((m) => m.id === draft.model);
  const selectedFit = fitByModel.get(draft.model);
  const refused = preview?.refused;
  const refusedCopy = refused ? describeRefusal(refused) : null;

  const filledQaCount = draft.qaPairs.filter((p) => p.prompt.trim() && p.completion.trim()).length;
  const hasRlEnv = draft.goal === "grpo" && Boolean(draft.rlEnvironment.trim());
  const hasTrainingData =
    hasRlEnv ||
    (draft.inputMode === "upload" && Boolean(draft.uploadedFile)) ||
    (draft.inputMode === "paste" &&
      (draft.pasteSubMode === "qa" ? filledQaCount > 0 : Boolean(draft.rawText.trim()))) ||
    (draft.inputMode === "hub" && Boolean(draft.hubDataset.trim())) ||
    (draft.inputMode === "documents" && Boolean(draft.uploadedDoc));

  const distillNeedsTeacher = draft.goal === "distill" && !draft.teacherModel.trim();
  const canTrain =
    draft.inputMode === "documents"
      ? Boolean(draft.uploadedDoc && draft.docLocalModel)
      : hasTrainingData && !distillNeedsTeacher;

  const peakGib = (preview?.estimate as { peak_gib?: number } | null | undefined)?.peak_gib;
  const estPeakGib =
    peakGib ?? selectedModelEntry?.peak_memory_gib ?? selectedModelEntry?.min_vram_gib;
  const hostMem =
    (doctor && Array.isArray(doctor.gpus) && doctor.gpus[0]?.memory_gib) ||
    doctor?.host_memory_gib ||
    null;
  const memPct =
    estPeakGib !== undefined && hostMem
      ? Math.min(100, Math.max(8, Math.round((estPeakGib / hostMem) * 100)))
      : 0;

  const primaryDataLabel = hasRlEnv
    ? draft.rlEnvironment.trim()
    : draft.inputMode === "upload" && draft.uploadedFile
      ? draft.uploadedFile.filename
      : draft.inputMode === "documents" && draft.uploadedDoc
        ? draft.uploadedDoc.filename
        : draft.inputMode === "hub" && draft.hubDataset.trim()
          ? draft.hubDataset.trim()
          : draft.inputMode === "paste" && hasTrainingData
            ? draft.pasteSubMode === "qa"
              ? `${filledQaCount} Q&A examples`
              : draft.rawFormat
            : null;

  const detectedRows =
    typeof dataPreview?.rows === "number"
      ? dataPreview.rows
      : draft.inputMode === "paste" && draft.pasteSubMode === "qa" && filledQaCount > 0
        ? filledQaCount
        : null;

  const primaryDataSub = hasRlEnv
    ? "Built-in / managed RL environment"
    : draft.inputMode === "upload" && draft.uploadedFile
      ? `${dataPreview?.rows ? `${dataPreview.rows} rows · ` : ""}${formatBytes(draft.uploadedFile.size_bytes)}`
      : draft.inputMode === "documents" && draft.uploadedDoc
        ? `Document · ${formatBytes(draft.uploadedDoc.size_bytes)}`
        : detectedRows !== null
          ? `${detectedRows} rows detected`
          : "JSONL, CSV, Parquet, PDF, DOCX";

  const activeGoal = GOAL_OPTIONS.find((g) => g.id === draft.goal) || GOAL_OPTIONS[0];
  const depthInfo = DEPTH_META[draft.preset] || DEPTH_META.balanced;

  // Real compiled planned length & method from /v0/train/preview (NEVER hardcoded "~200 steps" / "~4m 20s"!)
  const stepsSetting = findSetting(preview, "budget.steps");
  const epochsSetting = findSetting(preview, "budget.epochs");
  const kindSetting = findSetting(preview, "transform.kind");

  const plannedLengthLabel = (() => {
    if (previewLoading) return "Calculating…";
    if (typeof stepsSetting?.value === "number") {
      return `${stepsSetting.value} ${stepsSetting.value === 1 ? "step" : "steps"}`;
    }
    if (typeof epochsSetting?.value === "number") {
      return `${epochsSetting.value} ${epochsSetting.value === 1 ? "epoch" : "epochs"}`;
    }
    if (previewError || refused) return "Needs fix";
    if (!hasTrainingData) return "Add data to plan";
    return "Run preview pending";
  })();

  const resolvedMethodLabel = (() => {
    const kind =
      typeof kindSetting?.value === "string"
        ? kindSetting.value.toUpperCase()
        : draft.goal === "auto"
          ? "Auto"
          : draft.goal === "preference"
            ? "DPO"
            : draft.goal.toUpperCase();
    const adapt =
      draft.adaptation === "qlora"
        ? "4-bit QLoRA"
        : draft.adaptation === "full"
          ? "Full"
          : "LoRA";
    return `${kind} · ${adapt}`;
  })();

  const splitSummaryLabel = (() => {
    if (draft.evalMode === "none") return "100% train (no split)";
    if (hasRlEnv) return "Environment tasks";
    if (preview?.split?.train != null && preview?.split?.unseen != null) {
      return `${preview.split.train} train · ${preview.split.unseen} held out`;
    }
    if (detectedRows !== null) {
      if (detectedRows < 30) {
        return `${detectedRows} rows (need ≥30 for Verdict)`;
      }
      const held = Math.max(1, Math.round(detectedRows * 0.1));
      return `${detectedRows - held} train · ~${held} held out`;
    }
    return "Run preview pending";
  })();

  const well2SubLabel = (() => {
    if (draft.evalMode === "none") return "Train only without paired check";
    if (hasRlEnv) return "Evaluated on held-out environment tasks";
    if (preview?.split?.unseen) return `${preview.split.unseen} unseen examples held back`;
    if (detectedRows !== null) {
      if (detectedRows < 30) {
        return `${detectedRows} rows — add ≥30 rows for a held-out Verdict`;
      }
      return `~${Math.max(1, Math.round(detectedRows * 0.1))} of ${detectedRows} rows held out (10%)`;
    }
    return "Holds 10% out automatically when ≥30 rows";
  })();

  const lrValue =
    draft.overrides["training.learning_rate"] !== undefined
      ? String(draft.overrides["training.learning_rate"])
      : "";
  const loraRValue =
    draft.overrides["lora.r"] !== undefined ? String(draft.overrides["lora.r"]) : "";
  const batchValue =
    draft.overrides["training.per_device_train_batch_size"] !== undefined
      ? String(draft.overrides["training.per_device_train_batch_size"])
      : "";

  const visibleQaPairs = showAllQa ? draft.qaPairs : draft.qaPairs.slice(0, 6);
  const inlineSummaryError =
    submitError ||
    previewError ||
    (refused && refusedCopy ? `${refusedCopy.title}: ${refusedCopy.body}` : null) ||
    (distillNeedsTeacher ? "Enter a teacher model ID to run distillation." : null);

  return (
    <div className="workspace-page">
      <div className="page-header">
        <div>
          <h1 className="page-title">Setup Training</h1>
          <p className="page-sub">
            Drop examples, leave the rest on Auto, or switch to Advanced or Inspector for full
            control.
          </p>
        </div>
      </div>

      {noEngineInstalled && (
        <div className="banner banner-warn" role="alert" style={{ justifyContent: "space-between", flexWrap: "wrap" }}>
          <span className="row-inline-gap">
            <IconAlert size={15} />
            <span>
              <strong>No training engine installed.</strong> Install PyTorch/TRL or Apple Silicon
              MLX before starting local training, or attach to a remote GPU server.
            </span>
          </span>
          <div className="btn-group">
            <button type="button" className="btn btn-secondary btn-sm" onClick={onOpenAddons}>
              Install Engine / Add-ons
            </button>
            <button type="button" className="btn btn-ghost btn-sm" onClick={onOpenServer}>
              Hardware &amp; Remote
            </button>
          </div>
        </div>
      )}

      {submitError && <div className="banner banner-bad">{submitError}</div>}
      {previewError && (
        <div className="banner banner-bad" role="alert">
          <IconAlert size={15} />
          <span>Preview error: {previewError}</span>
        </div>
      )}

      {/* Structured Refusal with Clickable Remedies */}
      {refused && refusedCopy && (
        <div className="refusal-panel" role="alert">
          <div className="refusal-head">
            <IconAlert size={16} />
            <strong>{refusedCopy.title}</strong>
          </div>
          <p className="refusal-body">{refusedCopy.body}</p>
          <div className="remedy-row">
            {(refused.remedies || []).map((rem, idx) => {
              const label = rem.recipe
                ? `Apply ${rem.recipe}`
                : rem.choose === "model"
                  ? "Choose Another Model"
                  : rem.choose === "data"
                    ? "Choose Other Examples"
                    : rem.choose === "reward"
                      ? "Configure Reward / Environment"
                      : rem.set
                        ? `Set ${Object.entries(rem.set)
                            .map(([k, v]) => `${k}=${String(v)}`)
                            .join(", ")}`
                        : null;
              if (!label) return null;
              return (
                <button
                  key={idx}
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => applyRemedy(rem)}
                >
                  {label}
                </button>
              );
            })}
            {(refused.code === "gated_model" || refused.code === "hub_denied") && (
              <button type="button" className="btn btn-secondary btn-sm" onClick={onOpenServer}>
                Sign In to Hugging Face
              </button>
            )}
            {refused.code === "out_of_memory" && (
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() =>
                  onChangeDraft({
                    preset:
                      draft.engine === "mlx" ? draft.preset : "low-memory",
                    adaptation: "qlora",
                  })
                }
              >
                Switch to 4-bit QLoRA
              </button>
            )}
          </div>
        </div>
      )}

      {/* ==================== 3 TACTILE DATA WELLS ==================== */}
      <div className="section-kicker">
        <span>Data &amp; Objective</span>
        <span className="muted" style={{ fontWeight: 450, fontSize: 12 }}>
          Drag any JSONL, CSV, Parquet, or PDF onto Training Data
        </span>
      </div>

      <input
        ref={fileInputRef}
        type="file"
        hidden
        accept=".jsonl,.json,.csv,.parquet,.txt,.md,.pdf,.docx,.pptx,.xlsx"
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) void handleUpload(file, "dataset");
        }}
      />
      <input
        ref={docInputRef}
        type="file"
        hidden
        accept=".pdf,.docx,.pptx,.xlsx,.md,.txt"
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) void handleUpload(file, "document");
        }}
      />

      <div className="wells-3">
        {/* Well 1: Training Data */}
        <div
          className={`data-well is-primary ${dragging ? "is-dragging" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            e.stopPropagation();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            e.stopPropagation();
            setDragging(false);
            const file = e.dataTransfer.files?.[0];
            if (file) void handleUpload(file, "dataset");
          }}
        >
          <div className="well-top">
            <span>Training Data</span>
            {hasTrainingData && !hasRlEnv ? (
              <button
                type="button"
                className="link-btn"
                onClick={() => setShowRowPreview((v) => !v)}
              >
                {showRowPreview ? "Hide preview" : "Preview rows"}
              </button>
            ) : (
              <button type="button" className="link-btn" onClick={loadSampleProject}>
                Try Sample ({SAMPLE_QA.length} rows)
              </button>
            )}
          </div>

          <div
            className="well-center"
            style={{ cursor: "pointer" }}
            onClick={() => {
              if (draft.inputMode === "upload") fileInputRef.current?.click();
              else if (draft.inputMode === "documents") docInputRef.current?.click();
            }}
          >
            <span className={`well-icon ${hasTrainingData ? "is-good" : ""}`}>
              {hasTrainingData ? <IconCheck size={17} /> : <IconUpload size={17} />}
            </span>
            <div className="well-main-val" title={primaryDataLabel || undefined}>
              {primaryDataLabel || "Drop file or documents"}
            </div>
            <div className="well-sub-val">{primaryDataSub}</div>
          </div>

          <div className="well-foot">
            <select
              className="input input-sm"
              aria-label="Training data source"
              value={draft.inputMode}
              onChange={(e) => {
                const mode = e.target.value as SetupDraft["inputMode"];
                onChangeDraft({ inputMode: mode });
              }}
            >
              <option value="upload">Local File</option>
              <option value="paste">Q&amp;A / Paste</option>
              <option value="hub">Hugging Face</option>
              <option value="documents">Documents (PDF, DOCX)</option>
            </select>
            {draft.inputMode === "upload" && (
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => fileInputRef.current?.click()}
              >
                Choose…
              </button>
            )}
          </div>
        </div>

        {/* Well 2: Held-Out Verdict Split */}
        <div className="data-well">
          <div className="well-top">
            <span>Held-Out Verdict</span>
            <span
              className={
                draft.evalMode === "none"
                  ? "muted"
                  : detectedRows !== null && detectedRows < 30 && !hasRlEnv
                    ? "tone-warn"
                    : "tone-good"
              }
            >
              {draft.evalMode === "none"
                ? "Skipped"
                : detectedRows !== null && detectedRows < 30 && !hasRlEnv
                  ? "Small dataset"
                  : "Automatic"}
            </span>
          </div>

          <div className="well-center">
            <span className="well-icon is-neutral">
              <IconCheck size={17} />
            </span>
            <div className="well-main-val">
              {draft.evalMode === "fast"
                ? "Auto · In-Process Verdict"
                : draft.evalMode === "strict"
                  ? "Strict · Full Export Eval"
                  : "Skip Held-Out Verdict"}
            </div>
            <div className="well-sub-val">{well2SubLabel}</div>
          </div>

          <div className="well-foot">
            <select
              className="input input-sm"
              aria-label="Held-out verdict mode"
              value={draft.evalMode}
              onChange={(e) =>
                onChangeDraft({ evalMode: e.target.value as SetupDraft["evalMode"] })
              }
            >
              <option value="fast">Auto — Fast in-process</option>
              <option value="strict">Strict — Fresh 16-bit verification</option>
              <option value="none">None — Skip verdict</option>
            </select>
          </div>
        </div>

        {/* Well 3: Training Objective */}
        <div className="data-well">
          <div className="well-top">
            <span>Objective</span>
            <span className="muted">
              {draft.goal === "auto" ? "Auto-detected" : "Manual"}
            </span>
          </div>

          <div className="well-center">
            <span className="well-icon is-neutral">
              <IconPlay size={16} />
            </span>
            <div className="well-main-val">{activeGoal.label}</div>
            <div className="well-sub-val">
              {dataPreview?.shape
                ? SHAPE_LABELS[dataPreview.shape] || dataPreview.shape
                : activeGoal.detail}
            </div>
          </div>

          <div className="well-foot">
            <select
              className="input input-sm"
              aria-label="Training objective"
              value={draft.goal}
              onChange={(e) => {
                const nextGoal = e.target.value as SetupDraft["goal"];
                const patch: Partial<SetupDraft> = { goal: nextGoal };
                if (nextGoal === "grpo" && !draft.rlEnvironment && !draft.rlReward) {
                  patch.rlEnvironment = "env:math-verify";
                  setRlMode("env");
                }
                if (nextGoal === "distill" && !draft.teacherModel) {
                  patch.teacherModel = "Qwen/Qwen3-8B";
                }
                onChangeDraft(patch);
              }}
            >
              {GOAL_OPTIONS.map((g) => (
                <option key={g.id} value={g.id}>
                  {g.label}
                </option>
              ))}
            </select>
          </div>
        </div>
      </div>

      {/* Contextual Distill Teacher Configuration */}
      {draft.goal === "distill" && (
        <section className="panel">
          <div className="panel-head">
            <h2>Distillation Teacher Model</h2>
            <span className="muted">Required for --goal distill</span>
          </div>
          <div className="grid-2">
            <label className="field">
              <span>Teacher model (Hugging Face ID or local path)</span>
              <input
                className="input"
                placeholder="e.g. Qwen/Qwen3-8B or meta-llama/Llama-3.1-8B-Instruct"
                value={draft.teacherModel}
                onChange={(e) => onChangeDraft({ teacherModel: e.target.value })}
              />
            </label>
            <div className="field">
              <span>Quick teacher picks</span>
              <div className="chip-row">
                {["Qwen/Qwen3-8B", "Qwen/Qwen3-14B", "Qwen/Qwen3-32B"].map((id) => (
                  <button
                    key={id}
                    type="button"
                    className={`compare-chip ${draft.teacherModel === id ? "is-active" : ""}`}
                    onClick={() => onChangeDraft({ teacherModel: id })}
                  >
                    {id.split("/").pop()}
                  </button>
                ))}
              </div>
            </div>
          </div>
        </section>
      )}

      {/* Contextual RL (GRPO) Environment or Reward Configuration */}
      {draft.goal === "grpo" && (
        <section className="panel">
          <div className="panel-head">
            <h2>RL (GRPO) Environment &amp; Reward</h2>
            <div className="segmented segmented-sm">
              <button
                type="button"
                className={`seg-btn ${rlMode === "env" ? "is-active" : ""}`}
                onClick={() => {
                  setRlMode("env");
                  onChangeDraft({
                    rlEnvironment: draft.rlEnvironment || "env:math-verify",
                    rlReward: "",
                  });
                }}
              >
                Managed Environment
              </button>
              <button
                type="button"
                className={`seg-btn ${rlMode === "reward" ? "is-active" : ""}`}
                onClick={() => {
                  setRlMode("reward");
                  onChangeDraft({
                    rlEnvironment: "",
                    rlReward: draft.rlReward || "trl:accuracy_reward",
                  });
                }}
              >
                Prompt Data + Reward
              </button>
            </div>
          </div>

          {rlMode === "env" ? (
            <div className="grid-2">
              <label className="field">
                <span>Built-in starter environment</span>
                <select
                  className="input"
                  value={
                    BUILTIN_RL_ENVIRONMENTS.some((e) => e.spec === draft.rlEnvironment)
                      ? draft.rlEnvironment
                      : ""
                  }
                  onChange={(e) => {
                    if (e.target.value) onChangeDraft({ rlEnvironment: e.target.value });
                  }}
                >
                  <option value="">Custom env:/vf:/harbor: spec…</option>
                  {BUILTIN_RL_ENVIRONMENTS.map((env) => (
                    <option key={env.spec} value={env.spec}>
                      {env.label} — {env.detail}
                    </option>
                  ))}
                </select>
              </label>
              <label className="field">
                <span>Environment spec (env:, vf:, or harbor:)</span>
                <input
                  className="input mono-area"
                  placeholder="env:math-verify or vf:wordle"
                  value={draft.rlEnvironment}
                  onChange={(e) => onChangeDraft({ rlEnvironment: e.target.value })}
                />
              </label>
            </div>
          ) : (
            <div className="grid-2">
              <label className="field">
                <span>Reward verifier preset</span>
                <select
                  className="input"
                  value={
                    BUILTIN_RL_REWARDS.some((r) => r.spec === draft.rlReward)
                      ? draft.rlReward
                      : ""
                  }
                  onChange={(e) => {
                    if (e.target.value) onChangeDraft({ rlReward: e.target.value });
                  }}
                >
                  <option value="">Custom reward spec…</option>
                  {BUILTIN_RL_REWARDS.map((r) => (
                    <option key={r.spec} value={r.spec}>
                      {r.label} — {r.detail}
                    </option>
                  ))}
                </select>
              </label>
              <label className="field">
                <span>Reward specification (--reward)</span>
                <input
                  className="input mono-area"
                  placeholder="trl:accuracy_reward, format-invariants, or reward.py:score"
                  value={draft.rlReward}
                  onChange={(e) => onChangeDraft({ rlReward: e.target.value })}
                />
              </label>
            </div>
          )}
        </section>
      )}

      {uploadPct !== null && (
        <div className="progress-track">
          <div className="progress-fill" style={{ width: `${Math.round(uploadPct * 100)}%` }} />
        </div>
      )}
      {uploadError && <div className="banner banner-bad">{uploadError}</div>}
      {dataPreviewErr && <div className="banner banner-warn">{dataPreviewErr}</div>}

      {/* Contextual Source Editor Drawer */}
      {draft.inputMode === "paste" && (
        <section className="panel">
          <div className="panel-head">
            <div className="segmented segmented-sm">
              <button
                type="button"
                className={`seg-btn ${draft.pasteSubMode === "qa" ? "is-active" : ""}`}
                onClick={() => onChangeDraft({ pasteSubMode: "qa" })}
              >
                Q&amp;A Editor ({draft.qaPairs.length})
              </button>
              <button
                type="button"
                className={`seg-btn ${draft.pasteSubMode === "raw" ? "is-active" : ""}`}
                onClick={() => onChangeDraft({ pasteSubMode: "raw" })}
              >
                Raw JSONL / CSV
              </button>
            </div>
            <div className="btn-group">
              <button type="button" className="btn btn-ghost btn-sm" onClick={loadSampleProject}>
                Load Sample ({SAMPLE_QA.length} rows)
              </button>
              {draft.pasteSubMode === "qa" && (
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => {
                    setShowAllQa(true);
                    onChangeDraft({
                      qaPairs: [
                        ...draft.qaPairs,
                        { id: `qa-${Date.now()}`, system: "", prompt: "", completion: "" },
                      ],
                    });
                  }}
                >
                  <IconPlus size={13} />
                  Add Pair
                </button>
              )}
            </div>
          </div>

          {draft.pasteSubMode === "qa" ? (
            <div className="stack-sm">
              {visibleQaPairs.map((pair, index) => (
                <div key={pair.id} className="qa-card">
                  <div className="row-between">
                    <span className="muted">Example {index + 1}</span>
                    {draft.qaPairs.length > 1 && (
                      <button
                        type="button"
                        className="icon-btn-subtle"
                        aria-label={`Remove example ${index + 1}`}
                        onClick={() =>
                          onChangeDraft({
                            qaPairs: draft.qaPairs.filter((p) => p.id !== pair.id),
                          })
                        }
                      >
                        <IconTrash size={13} />
                      </button>
                    )}
                  </div>
                  <div className="grid-2">
                    <textarea
                      className="input"
                      rows={2}
                      placeholder="User prompt / question…"
                      value={pair.prompt}
                      onChange={(e) =>
                        onChangeDraft({
                          qaPairs: draft.qaPairs.map((p) =>
                            p.id === pair.id ? { ...p, prompt: e.target.value } : p,
                          ),
                        })
                      }
                    />
                    <textarea
                      className="input"
                      rows={2}
                      placeholder="Desired assistant response…"
                      value={pair.completion}
                      onChange={(e) =>
                        onChangeDraft({
                          qaPairs: draft.qaPairs.map((p) =>
                            p.id === pair.id ? { ...p, completion: e.target.value } : p,
                          ),
                        })
                      }
                    />
                  </div>
                </div>
              ))}
              {draft.qaPairs.length > 6 && (
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  style={{ alignSelf: "flex-start" }}
                  onClick={() => setShowAllQa((v) => !v)}
                >
                  {showAllQa
                    ? "Show fewer examples"
                    : `Show all ${draft.qaPairs.length} examples`}
                </button>
              )}
            </div>
          ) : (
            <div className="stack-sm">
              <select
                className="input input-sm"
                style={{ maxWidth: 200 }}
                value={draft.rawFormat}
                onChange={(e) =>
                  onChangeDraft({ rawFormat: e.target.value as SetupDraft["rawFormat"] })
                }
              >
                <option value="source.jsonl">JSONL (recommended)</option>
                <option value="source.csv">CSV</option>
                <option value="source.txt">Plain Text</option>
              </select>
              <textarea
                className="input mono-area"
                rows={5}
                placeholder='{"prompt": "Question...", "completion": "Answer..."}'
                value={draft.rawText}
                onChange={(e) => onChangeDraft({ rawText: e.target.value })}
              />
            </div>
          )}
        </section>
      )}

      {draft.inputMode === "hub" && (
        <section className="panel">
          <div className="panel-head">
            <h2>Hugging Face Dataset</h2>
          </div>
          <div className="grid-2">
            <label className="field">
              <span>Dataset repository ID</span>
              <input
                className="input"
                placeholder="e.g. tatsu-lab/alpaca or HuggingFaceH4/ultrafeedback_binarized"
                value={draft.hubDataset}
                onChange={(e) => onChangeDraft({ hubDataset: e.target.value })}
              />
            </label>
            <label className="field">
              <span>Search Hugging Face Hub</span>
              <div className="row-inline-gap">
                <input
                  className="input"
                  placeholder="Search datasets…"
                  value={hubQuery}
                  onChange={(e) => setHubQuery(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      e.preventDefault();
                      void searchHub();
                    }
                  }}
                />
                <button
                  type="button"
                  className="btn btn-secondary"
                  disabled={hubSearching}
                  onClick={() => void searchHub()}
                >
                  {hubSearching ? "…" : "Search"}
                </button>
              </div>
            </label>
          </div>
          {hubResults.length > 0 && (
            <div className="hub-list">
              {hubResults.slice(0, 6).map((ds) => (
                <button
                  key={ds.id}
                  type="button"
                  className="hub-row"
                  onClick={() =>
                    onChangeDraft({
                      hubDataset: ds.id,
                      project: draft.project || ds.id.split("/").pop() || "",
                    })
                  }
                >
                  <span className="strong">{ds.id}</span>
                  <span className="muted">
                    {ds.downloads ? `${ds.downloads.toLocaleString()} downloads` : ""}
                  </span>
                </button>
              ))}
            </div>
          )}
        </section>
      )}

      {draft.inputMode === "documents" && (
        <section className="panel">
          <div className="panel-head">
            <h2>Turn Documents into Training Examples</h2>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => docInputRef.current?.click()}
            >
              {draft.uploadedDoc ? "Replace Document…" : "Choose PDF / DOCX…"}
            </button>
          </div>
          <div className="grid-2">
            <label className="field">
              <span>Local generator model</span>
              <select
                className="input"
                value={draft.docLocalModel}
                onChange={(e) => {
                  const val = e.target.value;
                  const isOllama =
                    Array.isArray(localModels?.ollama) &&
                    localModels.ollama.some((m) => m.id === val);
                  onChangeDraft({
                    docLocalModel: val,
                    docBackend: isOllama ? "ollama" : "transformers",
                  });
                }}
              >
                <option value="">Select a local model…</option>
                {Array.isArray(localModels?.ollama) && localModels.ollama.length > 0 && (
                  <optgroup label="Installed in Ollama">
                    {localModels.ollama.map((m) => (
                      <option key={`ollama-${m.id}`} value={m.id}>
                        Ollama: {m.id}
                      </option>
                    ))}
                  </optgroup>
                )}
                {Array.isArray(localModels?.cached_hf) && localModels.cached_hf.length > 0 && (
                  <optgroup label="Downloaded Local Models">
                    {localModels.cached_hf.map((m) => (
                      <option key={`hf-${m.id}`} value={m.spec || m.id}>
                        Local: {m.id}
                      </option>
                    ))}
                  </optgroup>
                )}
                <optgroup label="Starting Models">
                  {models.slice(0, 6).map((m) => (
                    <option key={`cat-${m.id}`} value={m.id}>
                      {m.name || m.id}
                    </option>
                  ))}
                </optgroup>
              </select>
            </label>
            <div className="grid-2-tight">
              <label className="field">
                <span>Max tokens (max_new_tokens)</span>
                <input
                  className="input"
                  type="number"
                  min={64}
                  max={8192}
                  step={64}
                  value={draft.docMaxTokens}
                  onChange={(e) =>
                    onChangeDraft({ docMaxTokens: Math.max(64, Number(e.target.value) || 1024) })
                  }
                />
              </label>
              <label className="field">
                <span>Passes per chunk (samples)</span>
                <input
                  className="input"
                  type="number"
                  min={1}
                  max={8}
                  value={draft.docSamples}
                  onChange={(e) =>
                    onChangeDraft({ docSamples: Math.max(1, Number(e.target.value) || 1) })
                  }
                />
              </label>
            </div>
          </div>
          <p className="muted" style={{ fontSize: 12 }}>
            Generates ~25 Q&amp;A pairs per document pass locally using your selected model.
          </p>
        </section>
      )}

      {showRowPreview && dataPreview && (
        <section className="panel">
          <div className="panel-head">
            <div className="row-inline-gap">
              <strong>Detected format:</strong>
              <span>{SHAPE_LABELS[dataPreview.shape || ""] || dataPreview.shape || "Examples"}</span>
              {typeof dataPreview.rows === "number" && (
                <span className="pill pill-neutral">{dataPreview.rows.toLocaleString()} rows</span>
              )}
            </div>
            <button type="button" className="link-btn" onClick={() => setShowRowPreview(false)}>
              Close preview
            </button>
          </div>
          {dataPreview.targets && dataPreview.targets.length > 0 && dataPreview.columns && (
            <div className="grid-2-tight">
              {dataPreview.targets.map((t) => (
                <label key={t} className="field">
                  <span>{TARGET_LABELS[t] || t}</span>
                  <select
                    className="input input-sm"
                    value={draft.columns[t] || dataPreview.mapping?.[t] || ""}
                    onChange={(e) =>
                      onChangeDraft({ columns: { ...draft.columns, [t]: e.target.value } })
                    }
                  >
                    <option value="">Auto ({dataPreview.mapping?.[t] || "detect"})</option>
                    {dataPreview.columns!.map((c) => (
                      <option key={c} value={c}>
                        {c}
                      </option>
                    ))}
                  </select>
                </label>
              ))}
            </div>
          )}
          {dataPreview.sample && dataPreview.sample.length > 0 && (
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    {Object.keys(dataPreview.sample[0])
                      .slice(0, 4)
                      .map((k) => (
                        <th key={k}>{k}</th>
                      ))}
                  </tr>
                </thead>
                <tbody>
                  {dataPreview.sample.slice(0, 3).map((row, idx) => (
                    <tr key={idx}>
                      {Object.keys(dataPreview.sample![0])
                        .slice(0, 4)
                        .map((k) => (
                          <td key={k}>{String(row[k] ?? "").slice(0, 120)}</td>
                        ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {/* ==================== LOWER SPLIT: MODEL & PARAMS + STICKY RUN PREVIEW ==================== */}
      <div className="setup-lower">
        <div className="stack-sm">
          <div className="section-kicker" style={{ marginTop: 0 }}>
            <span>Model &amp; Parameters</span>
            <div className="row-inline-gap">
              <div className="segmented segmented-sm" role="radiogroup" aria-label="Parameter level">
                <button
                  type="button"
                  className={`seg-btn ${paramMode === "basic" ? "is-active" : ""}`}
                  onClick={() => setParamMode("basic")}
                >
                  Basic
                </button>
                <button
                  type="button"
                  className={`seg-btn ${paramMode === "advanced" ? "is-active" : ""}`}
                  onClick={() => setParamMode("advanced")}
                >
                  Advanced
                </button>
              </div>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => onOpenInspector("yaml")}
              >
                All (YAML)
              </button>
            </div>
          </div>

          <div className="apple-group-box">
            <div className="g-row">
              <div className="g-label">Project name</div>
              <div>
                <input
                  className="input input-sm"
                  style={{ maxWidth: 320 }}
                  placeholder="Untitled project"
                  value={draft.project}
                  onChange={(e) => onChangeDraft({ project: e.target.value })}
                />
              </div>
              <span />
            </div>

            <div className="g-row">
              <div className="g-label">Starting model</div>
              <div>
                <div className="g-val">{selectedModelEntry?.name || draft.model}</div>
                <div className="g-meta">
                  {draft.model}
                  {selectedModelEntry?.size_label ? ` · ${selectedModelEntry.size_label}` : ""}
                  {selectedFit?.fit === "fits" && (
                    <span className="tone-good" style={{ fontWeight: 550 }}>
                      {" "}
                      · Fits cleanly
                    </span>
                  )}
                  {selectedFit?.fit === "fits_low_memory" && (
                    <span className="tone-warn" style={{ fontWeight: 550 }}>
                      {" "}
                      · Fits in 4-bit
                    </span>
                  )}
                  {selectedFit?.fit === "too_big" && (
                    <span className="tone-bad" style={{ fontWeight: 550 }}>
                      {" "}
                      · Tight on memory
                    </span>
                  )}
                </div>
              </div>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => setShowModelPicker((v) => !v)}
              >
                {showModelPicker ? "Done" : "Change…"}
              </button>
            </div>

            {showModelPicker && (
              <div className="model-quick-popover">
                <div className="row-between">
                  <input
                    className="input input-sm"
                    style={{ maxWidth: 320 }}
                    placeholder="Hugging Face ID or local folder…"
                    value={draft.model}
                    onChange={(e) => onChangeDraft({ model: e.target.value })}
                  />
                  <button type="button" className="link-btn" onClick={onOpenModels}>
                    Browse all models →
                  </button>
                </div>
                <div className="quick-models">
                  {models.slice(0, 6).map((m) => {
                    const fit = fitByModel.get(m.id);
                    const active = draft.model === m.id;
                    return (
                      <button
                        key={m.id}
                        type="button"
                        className={`model-chip ${active ? "is-active" : ""}`}
                        onClick={() => {
                          onChangeDraft({ model: m.id });
                          setShowModelPicker(false);
                        }}
                      >
                        <span className="model-chip-name">{m.name || m.id}</span>
                        <span className="model-chip-meta">
                          {m.size_label}
                          {fit?.fit === "fits" ? " · Fits" : fit?.fit === "too_big" ? " · Tight" : ""}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            <div className="g-row">
              <div className="g-label">Training depth</div>
              <div>
                <div className="segmented segmented-sm" role="radiogroup" aria-label="Training depth">
                  {(["fast", "balanced", "best", "low-memory"] as const).map((id) => (
                    <button
                      key={id}
                      type="button"
                      className={`seg-btn ${draft.preset === id ? "is-active" : ""}`}
                      onClick={() =>
                        onChangeDraft({
                          preset: id,
                          adaptation: id === "low-memory" ? "qlora" : draft.adaptation,
                        })
                      }
                    >
                      {DEPTH_META[id].label}
                    </button>
                  ))}
                </div>
                <div className="g-meta">{depthInfo.desc}</div>
              </div>
              <span />
            </div>

            {/* Inline Advanced Grid — exact schema keys only */}
            {paramMode === "advanced" && (
              <div className="adv-grid">
                <label className="field">
                  <span>Learning rate</span>
                  <input
                    className="input input-sm mono-area"
                    placeholder="2e-4"
                    value={lrValue}
                    onChange={(e) => setOverride("training.learning_rate", e.target.value)}
                  />
                </label>
                <label className="field">
                  <span>LoRA rank (r)</span>
                  <input
                    className="input input-sm mono-area"
                    placeholder="16"
                    value={loraRValue}
                    onChange={(e) => setOverride("lora.r", e.target.value)}
                  />
                </label>
                <label className="field">
                  <span>Per-device batch</span>
                  <input
                    className="input input-sm mono-area"
                    placeholder="2"
                    value={batchValue}
                    onChange={(e) =>
                      setOverride("training.per_device_train_batch_size", e.target.value)
                    }
                  />
                </label>
                <label className="field">
                  <span>Adaptation</span>
                  <select
                    className="input input-sm"
                    value={draft.adaptation}
                    onChange={(e) =>
                      onChangeDraft({ adaptation: e.target.value as SetupDraft["adaptation"] })
                    }
                  >
                    <option value="qlora">4-bit QLoRA</option>
                    <option value="lora">16-bit LoRA</option>
                    <option value="full">Full Fine-Tune</option>
                  </select>
                </label>
                <label className="field">
                  <span>Engine</span>
                  <select
                    className="input input-sm"
                    value={draft.engine}
                    onChange={(e) =>
                      onChangeDraft({ engine: e.target.value as SetupDraft["engine"] })
                    }
                  >
                    <option value="actuator">Actuator (auto)</option>
                    <option value="mlx">Apple MLX</option>
                    <option value="unsloth">Unsloth</option>
                    <option value="trl">TRL</option>
                  </select>
                </label>
                <label className="field">
                  <span>Closed-loop control</span>
                  <select
                    className="input input-sm"
                    value={
                      draft.controlAdaptiveKl
                        ? "kl"
                        : draft.controlSafetyGuard
                          ? "guard"
                          : "off"
                    }
                    onChange={(e) => {
                      const v = e.target.value;
                      if (v === "kl") {
                        onChangeDraft({
                          controlSafetyGuard: true,
                          controlAdaptiveKl: true,
                          controlPreserveKl: draft.controlPreserveKl || "0.1",
                          controlAdaptiveKlTarget: draft.controlAdaptiveKlTarget || "0.15",
                        });
                      } else if (v === "guard") {
                        onChangeDraft({
                          controlSafetyGuard: true,
                          controlAdaptiveKl: false,
                        });
                      } else {
                        onChangeDraft({
                          controlSafetyGuard: false,
                          controlAdaptiveKl: false,
                          controlPreserveKl: "",
                        });
                      }
                    }}
                  >
                    <option value="guard">Safety Interlock</option>
                    <option value="kl">Adaptive KL Anchor</option>
                    <option value="off">Off</option>
                  </select>
                </label>
              </div>
            )}
          </div>
        </div>

        {/* Sticky Run Preview Card — Live Values Only, Errors Surfaced Right Above CTA */}
        <aside className="run-summary">
          <div className="rs-head">
            <span className="rs-title">Run Preview</span>
            <span
              className={`pill ${
                refused || previewError || selectedFit?.fit === "too_big"
                  ? "pill-bad"
                  : noEngineInstalled
                    ? "pill-warn"
                    : previewLoading || !canTrain
                      ? "pill-neutral"
                      : "pill-good"
              }`}
            >
              {previewLoading
                ? "Checking…"
                : refused || previewError
                  ? "Needs fix"
                  : noEngineInstalled
                    ? "Engine missing"
                    : selectedFit?.fit === "too_big"
                      ? "Tight VRAM"
                      : !canTrain
                        ? "Add data"
                        : peakGib !== undefined && hostMem
                          ? `Fits · ${memPct}%`
                          : "Ready"}
            </span>
          </div>

          <div>
            <div className="row-between" style={{ fontSize: 12, marginBottom: 6 }}>
              <span className="muted">Estimated peak memory</span>
              <strong>
                {estPeakGib !== undefined
                  ? `${peakGib === undefined ? "~" : ""}${estPeakGib.toFixed(1)} GB${hostMem ? ` / ${Math.round(hostMem)} GB` : ""}`
                  : hostMem
                    ? `${Math.round(hostMem)} GB available`
                    : "Pending"}
              </strong>
            </div>
            {estPeakGib !== undefined && hostMem && (
              <div className="sb-mini-bar is-good" style={{ marginTop: 0, height: 6 }}>
                <span style={{ width: `${memPct}%` }} />
              </div>
            )}
          </div>

          <div className="rs-kv">
            <div className="rs-kv-row">
              <span>Engine</span>
              <strong className={noEngineInstalled ? "tone-warn" : undefined}>
                {resolvedEngineLabel}
              </strong>
            </div>
            <div className="rs-kv-row">
              <span>Method</span>
              <strong>{resolvedMethodLabel}</strong>
            </div>
            <div className="rs-kv-row">
              <span>Planned length</span>
              <strong>{plannedLengthLabel}</strong>
            </div>
            <div className="rs-kv-row">
              <span>Data split</span>
              <strong>{splitSummaryLabel}</strong>
            </div>
            <div className="rs-kv-row">
              <span>Verdict check</span>
              <strong>
                {draft.evalMode === "fast"
                  ? "Fast in-process"
                  : draft.evalMode === "strict"
                    ? "Strict export"
                    : "Skipped"}
              </strong>
            </div>
            <div className="rs-kv-row">
              <span>Settings</span>
              <strong>{changedCount > 0 ? `${changedCount} customized` : "Defaults"}</strong>
            </div>
          </div>

          {inlineSummaryError && (
            <div className="rs-inline-error" role="alert">
              <IconAlert size={14} />
              <span>{inlineSummaryError}</span>
            </div>
          )}

          {noEngineInstalled && (
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              style={{ width: "100%" }}
              onClick={onOpenAddons}
            >
              Install Engine in Add-ons
            </button>
          )}

          {draft.inputMode === "documents" ? (
            <button
              type="button"
              className="rs-start-btn"
              disabled={!canTrain || submitting}
              onClick={() => {
                if (documentsAddon && !documentsAddon.installed) {
                  onRequestAddon("documents", () => void onStartGenerateDocs());
                } else {
                  void onStartGenerateDocs();
                }
              }}
            >
              <IconPlay size={14} />
              {submitting ? "Starting…" : "Generate Examples"}
            </button>
          ) : (
            <button
              type="button"
              className="rs-start-btn"
              disabled={!canTrain || submitting || Boolean(refused) || Boolean(previewError)}
              onClick={() => void onStartTrain()}
            >
              <IconPlay size={14} />
              {submitting ? "Starting…" : "Start Training"}
            </button>
          )}

          <div className="rs-yaml-row">
            <button type="button" className="link-btn" onClick={() => onOpenInspector("settings")}>
              Open Inspector
            </button>
            <button
              type="button"
              className="link-btn"
              onClick={() => setParamMode(paramMode === "advanced" ? "basic" : "advanced")}
            >
              {paramMode === "advanced" ? "Hide Advanced" : "Tune parameters"}
            </button>
          </div>
        </aside>
      </div>
    </div>
  );
}
