// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

// The chat's calls to the Job API and the plain words for what it can refuse.
//
// Routes: GET /v0/chat, POST /v0/chat/stream, POST /v0/chat/compare/stream,
// POST /v0/chat/unload (actuator/server/api.py). `context_length` and each `usage` figure
// may be null or absent: nothing is shown in their place.

import { ApiError, type ActuatorClient, type SseEvent } from "../api";

export type Target =
  | { job_id: string }
  | { artifact: string }
  | { backend: string; allow_unisolated_cli?: boolean };

export interface ChatInfo {
  artifact: string;
  backend?: string;
  external?: boolean;
  device?: string | null;
  dtype?: string | null;
  is_adapter: boolean;
  base_model: string | null;
  images: boolean;
  thinking: { offered: boolean; trained: boolean | null };
  warm: boolean;
  context_length?: number | null;
}

export interface Usage {
  prompt_tokens?: number | null;
  completion_tokens?: number | null;
  tokens_per_second?: number | null;
  first_token_seconds?: number | null;
}

/** The side names the streams use in their `delta` events. */
export type Side = "trained" | "base";

export type MessageContent =
  | string
  | ({ type: "text"; text: string } | { type: "image_url"; image_url: { url: string } })[];

export interface WireMessage {
  role: "system" | "user" | "assistant";
  content: MessageContent;
}

export interface TurnRequest {
  target: Target;
  compare: boolean;
  messages: WireMessage[];
  original_messages?: WireMessage[];
  compare_model?: string;
  /** Compare only: "base" asks the original alone. */
  only?: "base";
  temperature?: number;
  max_tokens?: number;
  thinking?: boolean;
}

export function chatInfo(client: ActuatorClient, target: Target): Promise<ChatInfo> {
  return client.chatInfo(target) as Promise<ChatInfo>;
}

export function unloadChat(client: ActuatorClient) {
  return client.unloadChat();
}

export function streamTurn(
  client: ActuatorClient,
  req: TurnRequest,
  onEvent: (ev: SseEvent) => void,
  signal: AbortSignal,
) {
  const { target, compare, ...rest } = req;
  const body: Record<string, unknown> = { ...target, ...rest };
  for (const key of Object.keys(body)) if (body[key] === undefined) delete body[key];
  return client.consumeSse(compare ? "/v0/chat/compare/stream" : "/v0/chat/stream", {
    method: "POST",
    body,
    onEvent,
    signal,
  });
}

/** A side's usage from a `done` event: on the compare stream keyed by side (`usage.trained`,
 * `usage.base`), on the single stream the flat object. Anything else reads as absent. */
export function usageOf(data: unknown, side: Side, compare: boolean): Usage | undefined {
  const usage = (data as { usage?: unknown } | null)?.usage;
  if (!usage || typeof usage !== "object") return undefined;
  const keyed = (usage as Record<string, unknown>)[side];
  if (keyed && typeof keyed === "object") return keyed as Usage;
  if (compare) return undefined;
  const flat = usage as Usage;
  const known = ["prompt_tokens", "completion_tokens", "tokens_per_second", "first_token_seconds"];
  return known.some((k) => typeof (flat as Record<string, unknown>)[k] === "number") ? flat : undefined;
}

// ------------------------------------------------------------------ plain words

/** What fixes a failure, as one button. */
export type Remedy =
  | "retry"
  | "switch"
  | "remove-image"
  | "compare-off"
  | "compare-with"
  | "new-chat"
  | "install-engine"
  | "thinking-default";

export interface PlainError {
  text: string;
  remedy?: Remedy;
  /** It failed for want of the training engine, so it is asked again once the engine is in. */
  engine?: boolean;
}

/** How a failure is put depends on where the chat is: a model folder rather than a run, whether
 * the app can install the training engine from here, and whether the request compared with an
 * original (a model that cannot be used is then the one compared with). */
export interface ErrorContext {
  folder: boolean;
  installEngine: boolean;
  compare?: boolean;
}

/** The words and the one action for each of the server's chat codes (the `code` of a
 * refusal's `error` and of a stream's `error` event). */
const WORDS: Record<string, PlainError> = {
  chat_busy: {
    text: "Chat is paused while a training or export job runs, or while Actuator shuts down. Try again when it's done.",
    remedy: "retry",
  },
  no_model: { text: "This run has no saved model to chat with.", remedy: "switch" },
  images_unsupported: { text: "This model reads text only, so it can't be shown a picture.", remedy: "remove-image" },
  images_in_compare: {
    text: "Compare can't show a picture to both models yet, and this chat has one. Ask with Compare off, or start a new chat to compare.",
    remedy: "compare-off",
  },
  image_unreadable: {
    text: "The picture couldn't be read. Remove it, or attach it again as a PNG or JPEG.",
    remedy: "remove-image",
  },
  no_original_model: {
    text: "This model doesn't record the model it started from, so name one to compare it with.",
    remedy: "compare-with",
  },
  thinking_unsupported: {
    text: "This model can't turn its thinking on or off.",
    remedy: "thinking-default",
  },
  conversation_full: {
    text: "This conversation is as long as this model can read. Start a new chat to keep going.",
    remedy: "new-chat",
  },
  out_of_memory: {
    text: "The model ran out of memory. Start a new chat, or lower the longest answer in Chat Settings, then try again.",
    remedy: "retry",
  },
  hub_unreachable: {
    text: "Actuator couldn't reach Hugging Face to download this model. Check the internet connection, then try again.",
    remedy: "retry",
  },
  gated_model: {
    text: "This model is gated on Hugging Face. Request access on its page there, sign in to Hugging Face in Settings, then try again.",
    remedy: "retry",
  },
  hub_denied: {
    text: "Hugging Face wouldn't give access to this model: it's private or gated, or the name is wrong. Check the name, or request access, sign in to Hugging Face in Settings, then try again.",
    remedy: "retry",
  },
  offline_missing: {
    text: "Offline mode is on, and a model this chat needs isn't downloaded on this computer. Connect to the internet and turn offline mode off, then try again.",
    remedy: "retry",
  },
  disk_full: { text: "The disk is full. Free some space, then try again.", remedy: "retry" },
  no_chat_template: {
    text: "This model has no chat template, so it can't hold a conversation. Choose a chat or instruct model.",
    remedy: "switch",
  },
  defect: { text: "Something went wrong inside Actuator while answering.", remedy: "retry" },
};

/** Any absolute path in `text`, shortened to its last part. */
function withoutPaths(text: string): string {
  return text.replace(/(^|[\s'"(=])(?:~|[A-Za-z]:)?[\\/][^\s'"(),;]*[\\/]([^\s'"(),;\\/]+)/g, "$1$2");
}

/** A failure's code and reason: a refused request (`ApiError`), a stream's `error` event's
 * data, or anything else thrown. `network`: the server could not be reached at all (the client's
 * `network` failure; a stream cut off while it is read, which the browser reports as a `TypeError`). */
function failureOf(err: unknown): { code: string | null; reason: string; network: boolean } {
  if (err instanceof ApiError) return { code: err.code, reason: err.message, network: err.code === "network" };
  if (err instanceof TypeError) return { code: null, reason: err.message, network: true };
  if (err && typeof err === "object") {
    const data = err as { code?: unknown; reason?: unknown; message?: unknown };
    const reason = typeof data.reason === "string" ? data.reason : typeof data.message === "string" ? data.message : "";
    return { code: typeof data.code === "string" ? data.code : null, reason, network: false };
  }
  return { code: null, reason: String(err ?? ""), network: false };
}

/** A failure as one line with the one action that fixes it, chosen by its code: the sentence is
 * the server's own `plain` where it sent one (a refusal record's, or a stream `error` event's),
 * else the chat's words for the code, else the server's reason, its paths cut to their last part. */
export function plainError(err: unknown, context: ErrorContext): PlainError {
  const said = byCode(err, context);
  const plain =
    err instanceof ApiError
      ? err.refusal?.plain
      : err && typeof err === "object" && !(err instanceof Error)
        ? (err as { plain?: unknown }).plain
        : undefined;
  return typeof plain === "string" && plain.trim() ? { ...said, text: plain.trim() } : said;
}

function byCode(err: unknown, context: ErrorContext): PlainError {
  const { code, reason, network } = failureOf(err);
  if (network) {
    return { text: "Actuator can't be reached. Check that it's running, then try again.", remedy: "retry" };
  }
  if (code === "engine_missing") {
    return context.installEngine
      ? { text: "Chatting needs the training engine, which isn't installed on this computer.", remedy: "install-engine", engine: true }
      : { text: said(reason, "Chatting needs the training engine, which isn't installed on this computer."), remedy: "retry", engine: true };
  }
  if (code === "no_model" && context.folder) return { text: "This folder holds no model to chat with.", remedy: "switch" };
  // Asking again cannot load it: the one action is choosing another model (to compare with).
  if (code === "model_unsupported") {
    return { text: "Actuator can't use this model here. Choose another model.", remedy: context.compare ? "compare-with" : "switch" };
  }
  const words = code ? WORDS[code] : undefined;
  if (words) return words;
  return { text: said(reason, "The model couldn't answer."), remedy: "retry" };
}

/** The server's own sentence, its paths cut, ending in a full stop; `fallback` when it gave none. */
function said(reason: string, fallback: string): string {
  const text = withoutPaths(reason.trim()).replace(/\s+/g, " ");
  return text ? text.replace(/([^.!?])$/, "$1.") : fallback;
}
