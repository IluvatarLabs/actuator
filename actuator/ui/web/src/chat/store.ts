// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

// One conversation per run, kept for as long as the app is open, and through a reload of the
// page (the browser's session storage, this server's page only). The store owns each reply's
// stream, so changing tab or run mid-reply does not stop it, and coming back finds the
// conversation as it stands; a reply a reload cut off is kept as stopped.

import { useSyncExternalStore } from "react";
import type { ActuatorClient } from "../api";
import {
  plainError,
  streamTurn,
  usageOf,
  type ChatInfo,
  type ErrorContext,
  type PlainError,
  type Side,
  type Target,
  type TurnRequest,
  type Usage,
  type WireMessage,
} from "./server";

export interface Reply {
  /** What the model sent, as sent (a thinking model's thought included). */
  text: string;
  status: "waiting" | "streaming" | "done" | "stopped" | "failed";
  error?: PlainError;
  usage?: Usage;
  /** When the first piece arrived, and when its thought ended (ms since epoch). */
  firstAt?: number;
  thoughtEndAt?: number;
}

export interface Turn {
  id: string;
  text: string;
  image?: string;
  /** Asked of both models. */
  compare: boolean;
  mine: Reply;
  original?: Reply;
  /** Why the original could not be asked this turn afterwards (Compare with Original). */
  originalError?: PlainError;
}

export interface ChatSettings {
  instructions: string;
  /** As typed; empty is the model's own. */
  temperature: string;
  maxTokens: string;
  /** undefined: not chosen here, so the run's own setting. */
  thinking: boolean | undefined;
  compareModel: string;
}

export interface Conversation {
  turns: Turn[];
  compare: boolean;
  settings: ChatSettings;
  draft: string;
  image: { url: string; name: string } | null;
  busy: boolean;
}

export interface ModelState {
  info: ChatInfo | null;
  error: PlainError | null;
  loading: boolean;
  /** The run's own held-back questions; null until read, [] when it has none. */
  heldBack: string[] | null;
}

export const DEFAULT_SETTINGS: ChatSettings = {
  instructions: "",
  temperature: "",
  maxTokens: "",
  thinking: undefined,
  compareModel: "",
};

const EMPTY: Conversation = {
  turns: [],
  compare: false,
  settings: DEFAULT_SETTINGS,
  draft: "",
  image: null,
  busy: false,
};

const NO_MODEL: ModelState = { info: null, error: null, loading: false, heldBack: null };

const SAVED = "actuator.chat.v1";

/** The conversations as the last page left them; a reply that was arriving is kept as stopped. */
function restored(): Map<string, Conversation> {
  const found = new Map<string, Conversation>();
  try {
    const saved = JSON.parse(sessionStorage.getItem(SAVED) || "{}") as Record<string, Conversation>;
    const cut = (r: Reply): Reply => (r.status === "waiting" || r.status === "streaming" ? { ...r, status: "stopped" } : r);
    for (const [key, c] of Object.entries(saved)) {
      if (!c || !Array.isArray(c.turns)) continue;
      const turns = c.turns.map((t) => ({ ...t, mine: cut(t.mine), ...(t.original ? { original: cut(t.original) } : {}) }));
      found.set(key, { ...EMPTY, ...c, turns, busy: false });
    }
  } catch {
    // Nothing kept, or storage closed to this page: start empty.
  }
  return found;
}

let saving: ReturnType<typeof setTimeout> | null = null;

/** Kept at most once a second while replies stream, and as the page goes. Pictures are left out
 * when the browser's room for this page cannot hold them; the text is always kept. */
function save() {
  saving = null;
  const all = Object.fromEntries(conversations);
  try {
    sessionStorage.setItem(SAVED, JSON.stringify(all));
  } catch {
    const text = Object.fromEntries(
      [...conversations].map(([key, c]) => [key, { ...c, image: null, turns: c.turns.map((t) => ({ ...t, image: undefined })) }]),
    );
    try {
      sessionStorage.setItem(SAVED, JSON.stringify(text));
    } catch {
      // No room even for the text: the conversations stay for as long as the page is open.
    }
  }
}

function saveSoon() {
  if (saving === null) saving = setTimeout(save, 1000);
}

if (typeof window !== "undefined") window.addEventListener("pagehide", () => saving !== null && (clearTimeout(saving), save()));

const conversations = restored();
const models = new Map<string, ModelState>();
const controllers = new Map<string, AbortController>();
const listeners = new Set<() => void>();

function emit() {
  saveSoon();
  for (const listener of listeners) listener();
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function getConversation(key: string): Conversation {
  return conversations.get(key) ?? EMPTY;
}

export function getModel(key: string): ModelState {
  return models.get(key) ?? NO_MODEL;
}

export function useConversation(key: string | null): Conversation {
  return useSyncExternalStore(subscribe, () => (key ? getConversation(key) : EMPTY));
}

export function useModel(key: string | null): ModelState {
  return useSyncExternalStore(subscribe, () => (key ? getModel(key) : NO_MODEL));
}

export function updateConversation(key: string, patch: (c: Conversation) => Partial<Conversation>) {
  const current = getConversation(key);
  conversations.set(key, { ...current, ...patch(current) });
  emit();
}

export function updateTurn(key: string, turnId: string, fn: (t: Turn) => Turn) {
  updateConversation(key, (c) => ({ turns: c.turns.map((t) => (t.id === turnId ? fn(t) : t)) }));
}

export function updateModel(key: string, patch: Partial<ModelState>) {
  models.set(key, { ...getModel(key), ...patch });
  emit();
}

/** The server keeps one model in memory: loading one unloads any other. */
export function markWarm(key: string | null) {
  for (const [k, m] of models) {
    if (m.info && m.info.warm !== (k === key)) models.set(k, { ...m, info: { ...m.info, warm: k === key } });
  }
  emit();
}

// A model folder or external backend chosen in the switcher, for the run that was open when it was chosen.
const folders = new Map<string, string>();
const externalBackends = new Map<string, string>();

export function folderFor(jobId: string | null): string | null {
  return folders.get(jobId ?? "") ?? null;
}

export function setFolderFor(jobId: string | null, path: string | null) {
  if (path) {
    folders.set(jobId ?? "", path);
    externalBackends.delete(jobId ?? "");
  } else {
    folders.delete(jobId ?? "");
  }
  emit();
}

export function useFolder(jobId: string | null): string | null {
  return useSyncExternalStore(subscribe, () => folderFor(jobId));
}

export function backendFor(jobId: string | null): string | null {
  return externalBackends.get(jobId ?? "") ?? null;
}

export function setBackendFor(jobId: string | null, spec: string | null) {
  if (spec && spec.trim()) {
    externalBackends.set(jobId ?? "", spec.trim());
    folders.delete(jobId ?? "");
  } else {
    externalBackends.delete(jobId ?? "");
  }
  emit();
}

export function useExternalBackend(jobId: string | null): string | null {
  return useSyncExternalStore(subscribe, () => backendFor(jobId));
}

export function replaceConversation(
  key: string,
  turns: Turn[],
  settings?: Partial<ChatSettings>,
) {
  stop(key);
  controllers.delete(key);
  const current = getConversation(key);
  conversations.set(key, {
    ...current,
    turns,
    settings: settings ? { ...DEFAULT_SETTINGS, ...settings } : current.settings,
    busy: false,
  });
  emit();
}

// ------------------------------------------------------------------ thinking

/** A reply split into its thought and its answer. `<think>…</think>` is how thinking models
 * (Qwen3, DeepSeek's reasoning models) mark it; a reply whose template opened the thought in the prompt
 * carries only the closing tag. `thinking`: the thought is still arriving. */
export function splitThinking(raw: string): { thought: string | null; answer: string; thinking: boolean } {
  const open = raw.indexOf("<think>");
  const close = raw.indexOf("</think>");
  if (close !== -1) {
    const start = open !== -1 && open < close ? open + 7 : 0;
    return { thought: raw.slice(start, close).trim() || null, answer: raw.slice(close + 8).trimStart(), thinking: false };
  }
  if (open !== -1 && raw.slice(0, open).trim() === "") {
    return { thought: raw.slice(open + 7).trimStart(), answer: "", thinking: true };
  }
  const head = raw.trimStart();
  if (head && "<think>".startsWith(head)) return { thought: null, answer: "", thinking: false };
  return { thought: null, answer: raw, thinking: false };
}

// ------------------------------------------------------------------ asking

export interface AskOptions {
  target: Target;
  /** Sent before the conversation when not empty. */
  instructions: string;
  temperature?: number;
  max_tokens?: number;
  thinking?: boolean;
  compare_model?: string;
  /** How a failure is put into words here. */
  words: ErrorContext;
}

function userMessage(text: string, image?: string): WireMessage {
  if (!image) return { role: "user", content: text };
  return {
    role: "user",
    content: [
      { type: "image_url", image_url: { url: image } },
      { type: "text", text },
    ],
  };
}

/** A side's own history: each earlier question with that side's answer. The original's is
 * its own answer where it gave one; where it has none (never asked, or nothing came back)
 * the trained model's answer stands in, as the server answers the original from the same
 * messages when it is given no history of its own. A question with no answer from either is
 * left out. */
function history(turns: Turn[], side: "mine" | "original", instructions: string): WireMessage[] {
  const out: WireMessage[] = instructions.trim() ? [{ role: "system", content: instructions.trim() }] : [];
  for (const turn of turns) {
    const own = side === "original" && turn.original ? splitThinking(turn.original.text).answer : "";
    const mine = splitThinking(turn.mine.text).answer;
    const answer = own.trim() ? own : mine;
    if (!answer.trim() && turn.mine.status !== "done") continue;
    out.push(userMessage(turn.text, turn.image), { role: "assistant", content: answer });
  }
  return out;
}

const waiting = (): Reply => ({ text: "", status: "waiting" });

interface Run {
  actuator: ActuatorClient;
  key: string;
  turnId: string;
  /** The sides this request answers. */
  sides: Side[];
  request: TurnRequest;
  words: ErrorContext;
  onLoaded: () => void;
  /** Called once the server has taken the request (its `meta` event). */
  onAccepted?: () => void;
  /** When given, a request refused or stopped before the server took it leaves the turn as
   * it was: this undoes what asking changed, with the refusal (none when stopped). */
  onUntaken?: (error: PlainError | null) => void;
}

/** Stream one request into its turn. The store owns the stream, so it runs on while the
 * conversation is off screen. */
function run({ actuator, key, turnId, sides, request, words: context, onLoaded, onAccepted, onUntaken }: Run) {
  const ctrl = new AbortController();
  controllers.set(key, ctrl);
  const words: ErrorContext = { ...context, compare: request.compare };

  // Pieces are gathered as they arrive and drawn once per frame, so a fast model does not
  // redraw the conversation for every token.
  const pending: Record<Side, string> = { trained: "", base: "" };
  const marks: Record<Side, { firstAt?: number; thoughtEndAt?: number; seen: string }> = {
    trained: { seen: "" },
    base: { seen: "" },
  };
  let frame = 0;

  const patchTurn = (fn: (t: Turn) => Turn) => {
    const c = getConversation(key);
    conversations.set(key, { ...c, turns: c.turns.map((t) => (t.id === turnId ? fn(t) : t)) });
  };
  const replyOf = (t: Turn, side: Side) => (side === "base" ? t.original : t.mine);
  const withReply = (t: Turn, side: Side, r: Reply): Turn =>
    side === "base" ? { ...t, original: r } : { ...t, mine: r };

  const flush = () => {
    frame = 0;
    let changed = false;
    patchTurn((t) => {
      let next = t;
      for (const side of sides) {
        const piece = pending[side];
        const reply = replyOf(next, side);
        if (!piece || !reply) continue;
        pending[side] = "";
        changed = true;
        next = withReply(next, side, {
          ...reply,
          text: reply.text + piece,
          status: "streaming",
          firstAt: marks[side].firstAt,
          thoughtEndAt: marks[side].thoughtEndAt,
        });
        // The two answers come one after the other: once this side speaks, the other's
        // answer is whole (its speed comes with the stream's end).
        const otherSide: Side = side === "base" ? "trained" : "base";
        const other = replyOf(next, otherSide);
        if (other?.status === "streaming") next = withReply(next, otherSide, { ...other, status: "done" });
      }
      return next;
    });
    if (changed) emit();
  };
  const schedule = () => {
    if (frame) return;
    frame =
      typeof document !== "undefined" && document.visibilityState === "visible"
        ? requestAnimationFrame(flush)
        : (setTimeout(flush, 50) as unknown as number);
  };
  const cancelFrame = () => {
    if (!frame) return;
    cancelAnimationFrame(frame);
    clearTimeout(frame);
    frame = 0;
  };

  // A conversation cleared by New Chat (and perhaps asked again since) is not this stream's
  // to mark idle.
  const idle = () => {
    if (controllers.get(key) !== ctrl) return;
    controllers.delete(key);
    const c = getConversation(key);
    conversations.set(key, { ...c, busy: false });
  };

  const finish = (fn: (r: Reply, side: Side) => Reply) => {
    cancelFrame();
    flush();
    patchTurn((t) => {
      let next = t;
      for (const side of sides) {
        const reply = replyOf(next, side);
        if (reply) next = withReply(next, side, fn(reply, side));
      }
      return next;
    });
    idle();
    emit();
  };

  let accepted = false;
  let ended = false;
  /** The end of a request the server never took: undone where the caller can undo it, else
   * a failed (or stopped) reply like any other. When `failedSide` names the side that errored
   * in compare mode, an already-finished or streaming other side is kept rather than marked failed. */
  const fail = (error: PlainError | null, failedSide: Side | null = null) => {
    if (!accepted && onUntaken) {
      cancelFrame();
      onUntaken(error);
      idle();
      emit();
    } else if (error) {
      finish((r, side) => {
        if (r.status === "done") return r;
        if (failedSide && side !== failedSide) {
          return r.status === "streaming" ? { ...r, status: "done" } : { ...r, status: "stopped" };
        }
        return { ...r, status: "failed", error };
      });
    } else {
      finish((r) => (r.status === "done" ? r : { ...r, status: "stopped" }));
    }
  };

  const onEvent = (ev: { event: string; data: unknown }) => {
    const data = (ev.data ?? {}) as Record<string, unknown>;
    if (ev.event === "meta") {
      accepted = true;
      onLoaded();
      onAccepted?.();
      emit();
    } else if (ev.event === "delta" && typeof data.delta === "string") {
      const side: Side = request.compare && data.side === "base" ? "base" : "trained";
      if (!sides.includes(side)) return;
      const now = Date.now();
      const mark = marks[side];
      mark.firstAt ??= now;
      mark.seen += data.delta;
      if (mark.thoughtEndAt === undefined && mark.seen.includes("</think>")) mark.thoughtEndAt = now;
      pending[side] += data.delta;
      schedule();
    } else if (ev.event === "side_done") {
      const side: Side = request.compare && data.side === "base" ? "base" : "trained";
      if (!sides.includes(side)) return;
      cancelFrame();
      flush();
      patchTurn((t) => {
        const reply = replyOf(t, side);
        if (!reply) return t;
        return withReply(t, side, {
          ...reply,
          text: typeof data.content === "string" ? data.content : reply.text,
          status: "done",
          usage: usageOf(data, side, false) ?? reply.usage,
        });
      });
      emit();
    } else if (ev.event === "error") {
      ended = true;
      const failedSide: Side | null =
        request.compare && (data.side === "base" || data.side === "trained") ? data.side : null;
      fail(plainError(data, words), failedSide);
    } else if (ev.event === "done") {
      ended = true;
      const message = data.message as { content?: unknown } | undefined;
      const finals: Record<Side, unknown> = { trained: message?.content, base: data.original_reply };
      finish((r, side) => ({
        ...r,
        text: typeof finals[side] === "string" ? (finals[side] as string) : r.text,
        status: "done",
        usage: usageOf(data, side, request.compare) ?? r.usage,
      }));
    }
  };

  streamTurn(actuator, request, onEvent, ctrl.signal)
    .then(() => {
      if (ended) return;
      if (ctrl.signal.aborted) fail(null);
      else fail({ text: "The reply was cut off before it finished.", remedy: "retry" });
    })
    .catch((err: unknown) => {
      if (ended) return;
      if (ctrl.signal.aborted || (err as Error)?.name === "AbortError") fail(null);
      else fail(plainError(err, words));
    });
}

/** Ask `text` (and the attached picture) of the conversation's model, or of both models
 * when `compare`. `replace`: the id of the last turn, to ask it again in its place. */
export function ask(
  actuator: ActuatorClient,
  key: string,
  text: string,
  image: string | undefined,
  compare: boolean,
  options: AskOptions,
  callbacks: { onLoaded: () => void },
  replace?: string,
) {
  const convo = getConversation(key);
  if (convo.busy) return;
  const earlier = replace ? convo.turns.filter((t) => t.id !== replace) : convo.turns;
  const turn: Turn = {
    id: replace ?? `t${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`,
    text,
    image,
    compare,
    mine: waiting(),
    original: compare ? waiting() : undefined,
  };
  conversations.set(key, { ...convo, turns: [...earlier, turn], busy: true });
  emit();
  run({
    actuator,
    key,
    turnId: turn.id,
    sides: compare ? ["trained", "base"] : ["trained"],
    request: {
      target: options.target,
      compare,
      messages: [...history(earlier, "mine", options.instructions), userMessage(text, image)],
      original_messages: compare
        ? [...history(earlier, "original", options.instructions), userMessage(text, image)]
        : undefined,
      compare_model: compare ? options.compare_model : undefined,
      temperature: options.temperature,
      max_tokens: options.max_tokens,
      thinking: options.thinking,
    },
    words: options.words,
    onLoaded: callbacks.onLoaded,
  });
}

/** Ask the original alone the last turn's question, which the trained model has answered
 * and the original has not (Compare with Original), or whose original answer failed: Compare
 * turns on once the server takes the request, and a request refused or stopped before then
 * leaves the turn and Compare as they were, with the refusal kept on the turn. */
export function askOriginal(
  actuator: ActuatorClient,
  key: string,
  turnId: string,
  options: AskOptions,
  callbacks: { onLoaded: () => void },
) {
  const convo = getConversation(key);
  const index = convo.turns.findIndex((t) => t.id === turnId);
  const turn = convo.turns[index];
  const before = turn?.original;
  if (convo.busy || !turn || index !== convo.turns.length - 1 || turn.mine.status !== "done") return;
  if (before && before.status !== "failed" && before.status !== "stopped") return;
  const earlier = convo.turns.slice(0, index);
  const patch = (fn: (t: Turn) => Turn) => {
    const c = getConversation(key);
    conversations.set(key, { ...c, turns: c.turns.map((t) => (t.id === turnId ? fn(t) : t)) });
  };
  conversations.set(key, { ...convo, busy: true });
  patch((t) => ({ ...t, original: waiting(), originalError: undefined }));
  emit();
  run({
    actuator,
    key,
    turnId,
    sides: ["base"],
    request: {
      target: options.target,
      compare: true,
      only: "base",
      messages: [...history(earlier, "mine", options.instructions), userMessage(turn.text, turn.image)],
      original_messages: [...history(earlier, "original", options.instructions), userMessage(turn.text, turn.image)],
      compare_model: options.compare_model,
      temperature: options.temperature,
      max_tokens: options.max_tokens,
      thinking: options.thinking,
    },
    words: options.words,
    onLoaded: callbacks.onLoaded,
    onAccepted: () => {
      patch((t) => ({ ...t, compare: true }));
      const c = getConversation(key);
      conversations.set(key, { ...c, compare: true });
    },
    // An earlier failed answer stays, with this refusal; a turn the original was never asked
    // keeps the refusal beside it.
    onUntaken: (error) =>
      patch((t) =>
        before
          ? { ...t, original: { ...before, error: error ?? before.error } }
          : { ...t, original: undefined, originalError: error ?? undefined },
      ),
  });
}

export function stop(key: string) {
  controllers.get(key)?.abort();
}

/** A fresh conversation; its settings and the Compare choice stay. */
export function newChat(key: string) {
  stop(key);
  controllers.delete(key);
  updateConversation(key, () => ({ turns: [], busy: false }));
}
