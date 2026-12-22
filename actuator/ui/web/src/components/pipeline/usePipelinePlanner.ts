// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ApiError } from "../../api";
import { useApp } from "../../context";
import { dumpStepsYaml, recipeName, shrinkStepsYaml, starterSteps, stepsOf } from "../../exportHelpers";
import { errorText } from "../../strings";
import type { CatalogRecipe, PipelineBlockMeta, PipelineDocument, PipelineStageGroup, PipelineStepDraft, ValidateResponse } from "../../types";

export interface PlannerInit {
  project: string | null;
  from: string | null;
  recipe?: string | null;
  initialYaml?: string | null;
  shrinkStarter?: boolean;
}

const DEFAULT_STAGES: PipelineStageGroup[] = [
  { index: 0, label: "Prep & Data" },
  { index: 1, label: "Train & Refine" },
  { index: 2, label: "Behavioral Surgery" },
  { index: 3, label: "Compose & Merge" },
  { index: 4, label: "Pre-PTQ Transforms" },
  { index: 5, label: "Quantize" },
  { index: 6, label: "Post-PTQ Recovery" },
  { index: 7, label: "Verify & Deliver" },
];

function emptyStarterYaml(model?: string | null): string {
  return `model: ${JSON.stringify(model || "Qwen/Qwen3-4B")}\nsteps: []\n`;
}

const LORA_DEFAULT_RECIPE_KINDS = new Set([
  "sft", "dpo", "kto", "orpo", "grpo", "reward", "distill", "sdft", "sdpo", "mopd", "harness_adapter", "coopt",
]);
const SPECIALIST_KINDS = new Set(["decision", "router", "cartridge", "reward_head"]);

function defaultRecipeFor(block: PipelineBlockMeta): Record<string, unknown> | undefined {
  if (!block.requires_recipe && block.kind !== "coopt") return undefined;
  if (block.kind === "abliterate") return { transform: { kind: "abliterate" } };
  if (block.kind === "qat") return { transform: { kind: "sft" }, budget: { steps: 100 } };
  if (block.kind === "circuit_breaker") return { transform: { kind: "circuit_breaker" }, budget: { steps: 100 } };
  if (SPECIALIST_KINDS.has(block.kind)) return { transform: { kind: block.kind } };
  const transformKind = block.kind === "sdft" ? "self_distill" : block.kind === "harness_adapter" || block.kind === "coopt" ? "grpo" : block.kind;
  return {
    transform: { kind: transformKind },
    ...(LORA_DEFAULT_RECIPE_KINDS.has(block.kind) ? { lora: { r: 16, alpha: 16 } } : {}),
    budget: { steps: 100 },
  };
}

export function usePipelinePlanner({ from, recipe = null, initialYaml = null, shrinkStarter = false }: PlannerInit) {
  const { client, jobs, catalog, recipes, doctor, usable } = useApp();
  const [blocks, setBlocks] = useState<PipelineBlockMeta[]>([]);
  const [stages, setStages] = useState<PipelineStageGroup[]>(DEFAULT_STAGES);
  const [blocksError, setBlocksError] = useState<string | null>(null);

  const [yamlText, setYamlText] = useState<string>(initialYaml ?? "");
  const [doc, setDoc] = useState<PipelineDocument | null>(null);
  const [validation, setValidation] = useState<ValidateResponse | null>(null);
  const [selectedStepId, setSelectedStepId] = useState<string | null>(null);
  const [mode, setMode] = useState<"visual" | "yaml">("visual");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [chosenTitle, setChosenTitle] = useState<string | null>(null);
  const [recheck, setRecheck] = useState(0);

  const lastPlannedYamlRef = useRef<string | null>(null);
  const yamlRef = useRef<string>(yamlText);
  yamlRef.current = yamlText;
  const planQueueRef = useRef<Promise<unknown>>(Promise.resolve());
  const pendingPlansRef = useRef(0);
  const hydratedRef = useRef(false);
  const defaultModel = catalog?.default?.id ?? "Qwen/Qwen3-4B";

  useEffect(() => {
    let live = true;
    client.fetchPipelineBlocks().then(
      (res) => {
        if (!live) return;
        setBlocks(Array.isArray(res.blocks) ? res.blocks : []);
        if (Array.isArray(res.stages) && res.stages.length > 0) setStages(res.stages);
        setBlocksError(null);
      },
      (err) => live && setBlocksError(errorText(err)),
    );
    return () => { live = false; };
  }, [client]);

  const blockByKind = useMemo(() => new Map(blocks.map((b) => [b.kind, b])), [blocks]);

  const applyValidation = useCallback((res: ValidateResponse, nextYaml?: string) => {
    setValidation(res);
    setError(null);
    if (nextYaml !== undefined) {
      lastPlannedYamlRef.current = nextYaml;
      yamlRef.current = nextYaml;
      setYamlText(nextYaml);
    }
    if (res.pipeline) {
      setDoc(res.pipeline);
      setSelectedStepId((cur) => (cur && res.pipeline!.steps.some((s) => s.id === cur) ? cur : res.pipeline!.steps[0]?.id ?? null));
    } else if (res.ok && !/^steps\s*:/m.test(nextYaml ?? "")) {
      setDoc(null);
      setMode("yaml");
    }
  }, []);

  const hydratePath = useCallback(
    (path: string, title?: string) => {
      setBusy(true);
      setError(null);
      if (title) setChosenTitle(title);
      client.validateRecipePath(path).then(
        (res) => {
          setBusy(false);
          if (typeof res.source_yaml === "string" && res.source_yaml.trim()) {
            applyValidation(res, res.source_yaml);
            setMode(res.pipeline ? "visual" : "yaml");
          } else if (res.pipeline) {
            void client.planPipeline({ doc: res.pipeline }).then(
              (planned) => {
                applyValidation(planned.validation, planned.yaml);
                setDoc(planned.pipeline);
                setMode("visual");
              },
              (err) => setError(errorText(err)),
            );
          } else {
            applyValidation(res);
            setMode("yaml");
          }
        },
        (err) => {
          setBusy(false);
          if (err instanceof ApiError && err.refusal) {
            const src = typeof err.refusal.facts?.source_yaml === "string" ? err.refusal.facts.source_yaml : undefined;
            if (src) {
              lastPlannedYamlRef.current = src;
              setYamlText(src);
            }
            setValidation({ ok: false, errors: [err.message], warnings: [], refused: err.refusal });
          } else setError(errorText(err));
        },
      );
    },
    [client, applyValidation],
  );

  const hydrateStepsDoc = useCallback(
    (stepsDoc: PipelineDocument, title?: string | null) => {
      if (title) setChosenTitle(title);
      void client.planPipeline({ doc: stepsDoc }).then(
        (planned) => {
          applyValidation(planned.validation, planned.yaml);
          setDoc(planned.pipeline);
          setMode("visual");
        },
        (err) => setError(errorText(err)),
      );
    },
    [client, applyValidation],
  );

  // Initial hydration from props (`initialYaml`, `recipe`, `from`, or `shrinkStarter`).
  useEffect(() => {
    if (hydratedRef.current) return;
    if (initialYaml) {
      hydratedRef.current = true;
      setYamlText(initialYaml);
      return;
    }
    const againJob = from ? jobs.find((j) => j.id === from) ?? null : null;
    const catList = recipes?.catalog ?? [];
    const catMatch = recipe
      ? catList.find((c) => c.path === recipe) ?? null
      : from && !againJob
        ? catList.find((c) => c.id === from) ?? null
        : null;

    if (recipe && !catMatch) {
      hydratedRef.current = true;
      hydratePath(recipe);
      return;
    }
    if (catMatch?.path) {
      hydratedRef.current = true;
      hydratePath(catMatch.path, catMatch.title || catMatch.id);
      return;
    }
    if (catMatch?.steps) {
      hydratedRef.current = true;
      hydrateStepsDoc(catMatch.steps, catMatch.title || catMatch.id);
      return;
    }
    if (againJob?.kind === "eval") {
      hydratedRef.current = true;
      const req = (againJob.request || {}) as Record<string, unknown>;
      const copyPath = typeof req.artifact === "string" && req.artifact ? req.artifact : againJob.source || "";
      const against = typeof req.against === "string" && req.against ? req.against : defaultModel;
      const specs = (Array.isArray(req.eval) ? req.eval.map(String) : typeof req.eval === "string" ? req.eval.split(",") : []).map((s) => s.trim().toLowerCase());
      const cfg: Record<string, unknown> = {
        ...(copyPath ? { model: copyPath } : {}),
        against,
        ...(typeof req.adapter === "string" && req.adapter.trim() ? { adapter: req.adapter.trim() } : {}),
        ...(typeof req.runtime === "string" && req.runtime ? { runtime: req.runtime } : {}),
        ...(typeof req.data === "string" && req.data ? { data: req.data } : {}),
        ...(typeof req.context === "number" ? { context: req.context } : {}),
        ...(typeof req.kv_quant === "string" && req.kv_quant ? { kv_quant: req.kv_quant } : {}),
        ...(typeof req.cpu_moe === "number" ? { cpu_moe: req.cpu_moe } : {}),
        ...(req.strict_gate === true ? { strict_gate: true } : {}),
        ...(specs.includes("long-context") ? { long_context: true } : {}),
        ...(specs.includes("agent-env") ? { agent_eval: true } : {}),
      };
      const id = recipeName(copyPath || against).replace(/-smaller$/, "-check");
      setChosenTitle("Check Smaller Copy");
      setYamlText(dumpStepsYaml({ name: id, run: { id }, model: against, steps: [{ id: "eval_quantized", kind: "eval_quantized", config: cfg }] }));
      return;
    }
    if (againJob) {
      hydratedRef.current = true;
      client.jobDocuments(againJob.id).then(
        (docs) => {
          if (docs.recipe && /^steps\s*:/m.test(docs.recipe)) {
            setYamlText(docs.recipe);
            return;
          }
          if (shrinkStarter) {
            const reqModel = typeof againJob.request?.model === "string" ? againJob.request.model : docs.pipeline?.model || againJob.report || defaultModel;
            const prevSteps = docs.pipeline?.stages ? stepsOf(docs.pipeline.stages) : null;
            setYamlText(shrinkStepsYaml(recipeName(reqModel), reqModel, prevSteps ?? starterSteps(doctor, true, againJob.model_adapter === true)));
          } else if (docs.recipe) {
            setYamlText(docs.recipe);
            setMode("yaml");
          }
        },
        (err) => setError(errorText(err)),
      );
      return;
    }
    if (shrinkStarter) {
      hydratedRef.current = true;
      setYamlText(shrinkStepsYaml(recipeName(defaultModel), defaultModel, starterSteps(doctor, false)));
    }
  }, [initialYaml, recipe, from, shrinkStarter, jobs, recipes, doctor, defaultModel, client, hydratePath, hydrateStepsDoc]);

  // Debounced validation whenever raw YAML text changes directly.
  useEffect(() => {
    if (!yamlText.trim()) {
      setValidation(null);
      setDoc(null);
      setSelectedStepId(null);
      setError(null);
      setBusy(false);
      return;
    }
    if (lastPlannedYamlRef.current === yamlText && recheck === 0) return;
    const ctrl = new AbortController();
    setBusy(true);
    const t = window.setTimeout(() => {
      client.validateRecipe(yamlText, ctrl.signal).then(
        (res) => {
          if (ctrl.signal.aborted) return;
          setBusy(false);
          setValidation(res);
          setError(null);
          if (res.pipeline) {
            setDoc(res.pipeline);
            setSelectedStepId((cur) => (cur && res.pipeline!.steps.some((s) => s.id === cur) ? cur : res.pipeline!.steps[0]?.id ?? null));
          } else if (res.ok && !/^steps\s*:/m.test(yamlText)) {
            setDoc(null);
          }
        },
        (err) => {
          if (ctrl.signal.aborted || (err as Error)?.name === "AbortError") return;
          setBusy(false);
          if (err instanceof ApiError && err.refusal) {
            setValidation({ ok: false, errors: [err.message], warnings: [], refused: err.refusal });
            setError(null);
          } else setError(errorText(err));
        },
      );
    }, 300);
    return () => {
      window.clearTimeout(t);
      ctrl.abort();
    };
  }, [client, yamlText, usable, recheck]);

  const runPlan = useCallback(
    (operations: Record<string, unknown>[], selectId?: string | null) => {
      pendingPlansRef.current += 1;
      setBusy(true);
      setError(null);
      const task = planQueueRef.current.then(async () => {
        try {
          const base = yamlRef.current.trim() ? yamlRef.current : emptyStarterYaml(defaultModel);
          const res = await client.planPipeline({ source_text: base, operations });
          lastPlannedYamlRef.current = res.yaml;
          yamlRef.current = res.yaml;
          setYamlText(res.yaml);
          setDoc(res.pipeline);
          setValidation(res.validation);
          if (selectId !== undefined) setSelectedStepId(selectId);
          else {
            setSelectedStepId((cur) => {
              if (operations.length === 1 && operations[0].op === "add_step") return res.pipeline.steps[res.pipeline.steps.length - 1]?.id ?? cur;
              return cur && res.pipeline.steps.some((s) => s.id === cur) ? cur : res.pipeline.steps[0]?.id ?? null;
            });
          }
          return res;
        } catch (err) {
          setError(errorText(err));
          return null;
        } finally {
          pendingPlansRef.current = Math.max(0, pendingPlansRef.current - 1);
          if (pendingPlansRef.current === 0) setBusy(false);
        }
      });
      planQueueRef.current = task.then(() => undefined, () => undefined);
      return task;
    },
    [client, defaultModel],
  );

  const addBlock = useCallback(
    (block: PipelineBlockMeta) =>
      void runPlan([
        {
          op: "add_step",
          step: {
            id: block.kind,
            kind: block.kind,
            enabled: true,
            config: JSON.parse(JSON.stringify(block.default_config || {})) as Record<string, unknown>,
            ...(defaultRecipeFor(block) ? { recipe: defaultRecipeFor(block) } : {}),
          },
        },
      ]),
    [runPlan],
  );

  const updateStep = useCallback((id: string, step: PipelineStepDraft) => void runPlan([{ op: "update_step", id, step }], id), [runPlan]);
  const removeStep = useCallback((id: string) => void runPlan([{ op: "remove_step", id }]), [runPlan]);
  const toggleStep = useCallback((id: string, enabled: boolean) => void runPlan([{ op: "toggle_step", id, enabled }], id), [runPlan]);

  const moveStep = useCallback(
    (id: string, delta: -1 | 1) => {
      const steps = doc?.steps ?? [];
      const idx = steps.findIndex((s) => s.id === id);
      const nextIdx = idx + delta;
      if (idx < 0 || nextIdx < 0 || nextIdx >= steps.length) return;
      const order = steps.map((s) => s.id);
      const [moved] = order.splice(idx, 1);
      order.splice(nextIdx, 0, moved);
      void runPlan([{ op: "reorder", order }], id);
    },
    [doc, runPlan],
  );

  const renameStep = useCallback(
    async (oldId: string, newId: string) => {
      const clean = newId.trim();
      if (!clean || clean === oldId) return false;
      const res = await runPlan([{ op: "rename_step", old_id: oldId, new_id: clean }], clean);
      return Boolean(res);
    },
    [runPlan],
  );

  const fixOrder = useCallback(() => void runPlan([{ op: "fix_order" }]), [runPlan]);
  const updateTopLevel = useCallback((fields: Record<string, unknown>) => void runPlan([{ op: "set_top_level", fields }]), [runPlan]);

  const loadYaml = useCallback((text: string, title?: string | null) => {
    lastPlannedYamlRef.current = null;
    yamlRef.current = text;
    setYamlText(text);
    setChosenTitle(title ?? null);
    setError(null);
    setMode(/^steps\s*:/m.test(text) || !text.trim() ? "visual" : "yaml");
  }, []);

  const loadCatalogRecipe = useCallback(
    (entry: CatalogRecipe) => {
      if (entry.path) hydratePath(entry.path, entry.title || entry.id);
      else if (entry.steps) hydrateStepsDoc(entry.steps, entry.title || entry.id);
    },
    [hydratePath, hydrateStepsDoc],
  );

  return {
    blocks, stages, blockByKind, blocksError,
    yamlText, setYamlText: (t: string) => { lastPlannedYamlRef.current = null; yamlRef.current = t; setYamlText(t); },
    doc, validation, selectedStepId, setSelectedStepId,
    mode, setMode, busy, error, chosenTitle,
    recheck: () => { lastPlannedYamlRef.current = null; setRecheck((n) => n + 1); },
    addBlock, updateStep, removeStep, toggleStep, moveStep, renameStep, fixOrder, updateTopLevel,
    loadYaml, loadCatalogRecipe,
  };
}
