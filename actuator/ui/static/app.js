// Actuator's page: what `actuator serve` serves, in a browser or in the desktop app's window.
//
// It talks only to the Job API v0 (docs/api/job-api-v0.yaml) and shows what the API returns:
// each route runs one CLI command or calls one library function, and the page decides nothing
// the command line does not. Every sentence it shows about a model is a field a document carries
// or a word the core sent, put in plain words by the tables of strings.js; a word not in a table
// is shown as sent, and a document whose `schema` is not listed in RENDERERS is shown raw.
// Document text is only ever inserted as text (textContent), never as HTML. It holds under a
// Content-Security-Policy of default-src 'self': no inline script, style attribute or event
// handler, and no eval.
//
// Screens, by hash route: #/new (a new model: its examples, its starting model, training),
// #/runs (every run), #/runs/<id>/<tab> (one run: progress, better, try, use, details), #/chat,
// #/models, #/settings, #/computer (this computer), and the power commands #/open-recipe,
// #/search and #/workflow. In the desktop app, window.actuatorDesktop gives a chosen file's path
// on this computer, shows a file in the file manager, and starts the server again with other
// folders; in a browser the page does all the rest without it.
"use strict";

const API = "/v0";
const POLL_MS = 2000;
const IDLE_MS = 10000;
const UNSUPPORTED = "This report type is not supported by this version of the app";

// The desktop app's bridge (its preload script), when the page runs in its window.
const desktop = window.actuatorDesktop && typeof window.actuatorDesktop === "object" ? window.actuatorDesktop : null;
const canReveal = Boolean(desktop && typeof desktop.reveal === "function");
const canRelaunch = Boolean(desktop && typeof desktop.relaunch === "function");
const canPath = Boolean(desktop && typeof desktop.pathOf === "function");
// A chosen or dropped file's path on this computer (webUtils.getPathForFile), or "" without it.
function pathOf(chosen) {
  try {
    return canPath && chosen ? desktop.pathOf(chosen) || "" : "";
  } catch {
    return "";
  }
}

// The identifiers the producers write: actuator/audit/receipt.py (RECEIPT_SCHEMA),
// actuator/recipes/workflow.py (the qualification document), actuator/search/document.py (search).
const RENDERERS = {
  "actuator.receipt/v1": renderReceipt,
  "actuator.workflow-qualification.v1": renderQualification,
  "actuator.search/v1": renderSearch,
};

// The kinds whose one run trains into the report folder, so its progress writer appends
// <report>/metrics.jsonl and its flow <report>/phases.jsonl there (KEEPS in server/jobs.py). A
// `resume` job is `actuator resume` on an earlier run's folder, into a run folder of its own.
const TRAINS = new Set(["train", "recipe", "resume"]);
// The kinds that write a report document (receipt, qualification, search result).
const REPORTS = new Set(["train", "recipe", "resume", "workflow", "search"]);

// Exit contract, for the power view: the EXIT_* docstrings in actuator/cli/_main.py and each
// command's mapping. 0 is worded as what the process reported; only a report's verdict asserts a
// verdict word. 2 per command: flows.py run_recipe, cli/_main.py _cmd_run_workflow,
// search/cli.py exit_code. 4: a workflow admitted with its evaluation pending; a search that chose
// nothing. No exit code: the process could not be started, and its log's last line says why.
const EXIT_2 = {
  recipe: "refused or blocked",
  train: "refused or blocked",
  resume: "refused or blocked",
  workflow: "refused, not qualified, or failed",
  search: "refused, not qualified, failed, or the record does not verify",
  generate: "refused, or stopped before every example was written",
  export: "refused, or no model file was produced",
};
function exitMeaning(job) {
  if (job.cancelled) return "cancelled";
  if (job.exit_code === null || job.exit_code === undefined) return "no exit code was recorded";
  if (job.exit_code < 0) return `ended by signal ${-job.exit_code}`;
  return {
    0: "completed",
    2: EXIT_2[job.kind] || "refused, not qualified, or blocked",
    3: "Actuator itself failed; the run's verdict is unknown",
    4: job.kind === "search" ? "completed; the search chose nothing" : "completed; qualification pending",
  }[job.exit_code] || "not one of Actuator's exit codes";
}

// Colour is never the only signal: every toned element also carries its word. The words are the
// producers': the gate's, the workflow's, and the runtime checker's pass/fail.
const TONES = {
  certified: "good", qualified: "good", held: "good", pass: "good",
  blocked: "bad", not_qualified: "bad", failed: "bad", fail: "bad", regressed: "bad", missed: "bad",
};
const toneOf = (word) => TONES[word] || "open";
const doesNotVerify = (problems) => (problems || []).length > 0; // a missing list is empty
const recordedWord = (text, unverified) =>
  h("strong", { class: unverified ? null : `tone-${toneOf(text)}` }, text ?? "not recorded");

// ---------------------------------------------------------------- helpers

// Children as h() takes them: arrays flattened, and null, undefined and false (a part left out)
// dropped. The DOM's own replaceChildren and append print each of those as text.
function nodes(...children) {
  return children.flat(Infinity).filter((child) => child !== null && child !== undefined && child !== false);
}

function h(tag, attrs, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") el.className = value;
    else if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
    else el.setAttribute(key, value === true ? "" : value);
  }
  for (const child of nodes(children)) el.append(child instanceof Node ? child : String(child));
  return el;
}

function svg(tag, attrs, ...children) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
  el.append(...children.flat(Infinity));
  return el;
}

const enc = encodeURIComponent;
let stopped = false; // a 401: the server no longer takes this page's cookie

async function api(path, options) {
  const response = await fetch(API + path, options);
  if (response.status === 204) return null; // DELETE /v0/jobs/{id}: removed, no body
  const text = await response.text();
  let body;
  try {
    body = JSON.parse(text);
  } catch (error) {
    throw new Error(`the server's answer to ${path} is not valid JSON (HTTP ${response.status}: ${error.message})`);
  }
  if (!response.ok) {
    const failure = body && body.error;
    const error = new Error((failure && (failure.reason || failure.code)) || `HTTP ${response.status}`);
    error.status = response.status;
    // 401: this browser's cookie is not the running server's token (the server started again
    // since this page opened). Every request now fails alike, so the server's sentence, which
    // leads with the address the server printed, replaces the page once and polling stops.
    if (response.status === 401 && !stopped) {
      stopped = true;
      screen += 1;
      clearTimeout(timer);
      clearTimeout(activityTimer);
      document.getElementById("app").replaceChildren(h("h1", {}, "Actuator"), problem(error.message));
    }
    throw error;
  }
  return body;
}

const JSON_BODY = { "Content-Type": "application/json" };
const post = (path, body) => api(path, { method: "POST", headers: JSON_BODY, body: JSON.stringify(body ?? {}) });

// Answers that do not change once a job has finished, or for this page's life, read once.
const memo = new Map();
function once(key, load) {
  if (!memo.has(key)) memo.set(key, load().catch((error) => { memo.delete(key); throw error; }));
  return memo.get(key);
}
const recipesListing = () => once("recipes", () => api("/recipes"));
const modelsListing = () => once("models", () => api("/models"));
// GET /v0/doctor: `actuator doctor --json`, read again when asked fresh (This computer, Settings).
function machine(fresh = false) {
  if (fresh) memo.delete("doctor");
  return once("doctor", () => api("/doctor"));
}
const documentsOf = (job) => (job.status === "finished"
  ? once(`documents:${job.id}`, () => api(`/jobs/${enc(job.id)}/documents`))
  : api(`/jobs/${enc(job.id)}/documents`));
const explainOf = (job) => once(`explain:${job.id}`, () => api(`/jobs/${enc(job.id)}/explain`));

const isNumber = (x) => typeof x === "number" && Number.isFinite(x);
const percent = (x) => (isNumber(x) ? `${(x * 100).toFixed(1)}%` : "not recorded");
const when = (iso) => (iso ? new Date(iso).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) : "not yet");
const baseName = (path) => String(path || "").split("/").filter(Boolean).pop() || "";
// GiB, written "GB" (the unit Apple gives memory sizes in: a "48 GB" Mac has 48 GiB).
const gib = (n) => (isNumber(n) ? `${Number(n.toFixed(1))} GB` : "an unknown size");
const gb = (bytes) => (isNumber(bytes) ? gib(bytes / 1024 ** 3) : "an unknown size");
const titled = (text) => text.replace(/(^|\s)([a-z])/g, (_, space, letter) => space + letter.toUpperCase())
  .replace(/\b(And|Or|Of|To|The|A|An|With|On|In|For)\b/g, (word, _, at) => (at === 0 ? word : word.toLowerCase()));

function short(x) {
  if (x === null || x === undefined) return "none";
  if (!isNumber(x)) return String(x);
  return Number.isInteger(x) ? String(x) : String(Number(x.toPrecision(3)));
}

function counts(map) {
  const entries = Object.entries(map || {});
  return entries.length ? entries.map(([name, n]) => `${name}: ${n}`).join(", ") : "none";
}

// A model's size in parameters as a person says it: "about 7B", "about 1.5B".
function aboutSize(parameters) {
  if (!isNumber(parameters)) return null;
  const billions = parameters / 1e9;
  return `about ${billions >= 10 ? Math.round(billions) : Number(billions.toFixed(1))}B`;
}

// Seconds as a person says them: "less than a minute", "12 minutes", "2 hours 5 minutes".
function duration(seconds) {
  const plural = (n, unit) => `${n} ${unit}${n === 1 ? "" : "s"}`;
  const minutes = Math.round(seconds / 60);
  if (minutes < 1) return "less than a minute";
  if (minutes < 60) return plural(minutes, "minute");
  const rest = minutes % 60;
  return `${plural(Math.floor(minutes / 60), "hour")}${rest ? ` ${plural(rest, "minute")}` : ""}`;
}

// A value from rows or answers as short text: a string as it is, a conversation as its turns,
// anything else as JSON; cut at `limit` characters.
function cellText(value, limit = 200) {
  if (value === null || value === undefined) return "not recorded";
  const turns = Array.isArray(value) && value.every((t) => t && typeof t === "object" && "role" in t);
  const text = typeof value === "string" ? value
    : turns ? value.map((t) => `${t.role}: ${typeof t.content === "string" ? t.content : JSON.stringify(t.content)}`).join("\n")
      : JSON.stringify(value) ?? String(value);
  return text.length > limit ? `${text.slice(0, limit)}…` : text;
}

// A command as one line a shell reads back word for word.
const shellLine = (argv) => (argv || []).map((word) => (/^[\w@%+=:,./-]+$/.test(word) ? word : `'${String(word).replace(/'/g, "'\\''")}'`)).join(" ");

const fact = (term, value) => [h("dt", {}, term), h("dd", {}, value)];
const problem = (...text) => h("p", { class: "problem", role: "alert" }, ...text);
const quiet = (...text) => h("p", { class: "quiet" }, ...text);

function table(headers, rows, classes = []) {
  return h("div", { class: "scroll" }, h("table", {},
    h("thead", {}, h("tr", {}, headers.map((label, i) => h("th", { scope: "col", class: classes[i] || null }, label)))),
    h("tbody", {}, rows.map((row) => h("tr", {}, row.map((cell, i) => h("td", { class: classes[i] || null }, cell)))))));
}

function section(title, ...content) {
  return h("section", { class: "part" }, h("h2", {}, title), content);
}

function choice(name, value, title, hint, checked, disabled = false) {
  return h("label", { class: `choice${disabled ? " disabled" : ""}` },
    h("input", { type: "radio", name, value, checked, disabled }),
    h("span", { class: "choice-title" }, title),
    hint ? h("span", { class: "choice-hint" }, hint) : null);
}

// A labelled control, its hint described by it, and in the power view the recipe key and flag
// it sets, in monospace.
function field(id, label, control, hint, key = null) {
  if (hint) control.setAttribute("aria-describedby", `${id}-hint`);
  return h("div", { class: "field" },
    h("label", { for: id }, label, key ? h("code", { class: "key power-only" }, key) : null),
    control,
    hint ? h("p", { class: "quiet", id: `${id}-hint` }, hint) : null);
}

// Depth 1: one "Customize" per screen, holding every toggle that applies there; open in the power
// view, and opened by the power switch.
function customize(what, ...content) {
  return h("details", { class: "customize", open: power() }, h("summary", {}, "Customize", what ? h("span", { class: "quiet" }, ` (${what})`) : null), content);
}
// A fold of detail the power view opens too.
function detail(summary, ...content) {
  return h("details", { class: "more detail", open: power() }, h("summary", {}, summary), content);
}

function button(label, onclick, kind = "primary", attrs = {}) {
  return h("button", { type: "button", class: kind, onclick, ...attrs }, label);
}

// Copies `text` (or what a function returns); where the clipboard is refused, selects `target`
// so a keyboard's copy takes it.
function copyButton(text, target = null, label = "Copy") {
  const copy = button(label, async () => {
    try {
      await navigator.clipboard.writeText(typeof text === "function" ? text() : text);
      copy.textContent = "Copied";
    } catch {
      if (target) window.getSelection().selectAllChildren(target);
      copy.textContent = target ? "Selected: copy it with the keyboard" : "Not copied";
    }
    setTimeout(() => { copy.textContent = label; }, 2500);
  }, "back");
  return copy;
}

// A question that needs an answer before something is lost, in the HTML dialog element: the
// safe choice first and focused, Escape keeps.
function confirmDialog(text, keep, go) {
  return new Promise((resolve) => {
    const say = h("p", { id: "confirm-text" }, text);
    const dialog = h("dialog", { class: "confirm", "aria-labelledby": "confirm-text" },
      h("form", { method: "dialog" }, say, h("div", { class: "actions" },
        h("button", { value: "keep", class: "back", autofocus: true }, keep),
        h("button", { value: "go", class: "secondary" }, go))));
    dialog.addEventListener("close", () => {
      dialog.remove();
      resolve(dialog.returnValue === "go");
    });
    document.body.append(dialog);
    dialog.showModal();
  });
}

// A path on this computer: in the desktop app a button that shows it in the file manager, in a
// browser the path as text.
function revealButton(path, label = "Show the File") {
  if (!canReveal || !path) return null;
  const reveal = button(label, async () => {
    try {
      await desktop.reveal(path);
    } catch (error) {
      reveal.after(problem(plainBridge(error)));
    }
  }, "back");
  return reveal;
}
// An error from the desktop app's bridge, without the wrapper Electron puts round it.
const plainBridge = (error) => String(error && error.message || error).replace(/^Error invoking remote method '[^']+': (?:Error: )?/, "");

// ---------------------------------------------------------------- the power view

// Settings > General > Show every setting: the page's own display state. It only adds: every
// Customize and detail fold open, each field's recipe key and flag, the power columns.
const POWER_KEY = "actuator.show-every-setting";
function power() {
  try {
    return localStorage.getItem(POWER_KEY) === "on";
  } catch {
    return document.body.classList.contains("power");
  }
}
function setPower(on) {
  try {
    if (on) localStorage.setItem(POWER_KEY, "on");
    else localStorage.removeItem(POWER_KEY);
  } catch { /* kept for this page only */ }
  document.body.classList.toggle("power", on);
  if (on) document.querySelectorAll("details.customize, details.detail").forEach((fold) => { fold.open = true; });
  document.querySelectorAll("input.power-toggle").forEach((box) => { box.checked = on; });
}
function powerToggle(id) {
  const box = h("input", { type: "checkbox", id, class: "power-toggle", checked: power() });
  box.addEventListener("change", () => setPower(box.checked));
  return box;
}

// ---------------------------------------------------------------- a run's words

// A job's name: what it learned from (its examples' file or Hub dataset), else what it ran.
function jobName(job) {
  const source = String(job.source || "");
  const parts = source.split("/");
  if (job.kind === "generate") return "Examples written by a model";
  if (job.kind === "resume") return `Training resumed, ${when(job.created_at)}`;
  if (job.kind === "export") {
    const name = requested(job, "ollama", "--ollama");
    return name ? `Export as ${name}` : "Export for other apps";
  }
  // Pasted rows, a file chosen in a browser or a pasted recipe, saved as <root>/<id>/source.<suffix>.
  if (parts.at(-2) === job.id) return job.kind === "train" ? `Your examples, ${when(job.created_at)}` : `Pasted ${job.kind}, ${when(job.created_at)}`;
  if (job.kind === "train" && !source.startsWith("/")) return source; // a Hub dataset id
  if (job.kind === "train" && parts.at(-1) === "generated.jsonl") return "Examples written by a model";
  return baseName(source).replace(/\.[^.]+$/, "") || job.kind;
}

// The starting model a train job's command names, else Actuator's choice.
function modelOf(job) {
  if (job.kind !== "train") return "";
  const at = (job.command || []).indexOf("--model");
  if (at < 0) return "Chosen by Actuator";
  return baseName(job.command[at + 1].split("@")[0]);
}

const RUNNING = { train: "Training", recipe: "Training", resume: "Training", generate: "Writing examples", export: "Exporting", search: "Searching", workflow: "Running" };
const DONE = { generate: "Examples written", export: "Exported" };

// A run's status in words, from its state, its outcome word (the job's `outcome`, the held-out
// check's word the server reads as `explain --json` does), its documents and its refusal record:
// never from what it printed. `docs` is its documents when read (a finished job that did not
// exit 0).
function statusWord(job, docs = null) {
  if (job.status === "queued") return "Waiting to start";
  if (job.status === "running") return job.stop_requested ? "Stopping and keeping the model" : RUNNING[job.kind] || "Running";
  if (job.lost) return job.started_at ? "Stopped when Actuator closed" : "Never ran: Actuator closed while it waited";
  if (job.cancelled) return "Cancelled";
  const unexported = docs && docs.receipt && !(docs.receipt.export && docs.receipt.export.performed === true) ? ", not exported" : "";
  if (job.outcome) return `${(STRINGS.outcome[job.outcome] || [null, null, job.outcome])[2]}${unexported}`;
  if (job.exit_code === 0) return DONE[job.kind] || "Finished";
  if (docs && docs.refusal) return `Stopped: ${(STRINGS.refusal[docs.refusal.code] || STRINGS.refusalFallback)[1]}`;
  if (docs && docs.receipt) return `Finished${unexported}`;
  const verdictDoc = docs && (docs.qualification || docs.search);
  if (verdictDoc) return `Finished: ${String(verdictDoc.status ?? "not recorded").replace(/_/g, " ")}`;
  if (job.exit_code === 4) return "Finished, undecided";
  if (job.exit_code === null || job.exit_code === undefined) return "Never ran";
  return "Stopped";
}
function statusTone(job, docs = null) {
  if (job.lost) return "lost";
  if (job.status !== "finished") return "busy";
  if (job.cancelled) return "open";
  if (job.outcome) return (STRINGS.outcome[job.outcome] || [null, "open"])[1];
  if (job.exit_code === 0) return "done";
  if (docs && !docs.refusal && (docs.receipt || docs.qualification || docs.search)) return "open";
  return "bad";
}
const statusView = (job, docs = null, extra = "") => h("span", { class: `status tone-${statusTone(job, docs)}` }, statusWord(job, docs) + extra);
const failed = (job) => job.status === "finished" && !job.lost && !job.cancelled && job.exit_code !== 0;

// ---------------------------------------------------------------- refusals

// A refusal record (actuator.refusal/v1) in the page's words: the headline and the plain sentence
// strings.js keys by its code (what happened, why and what to do, naming what the person chose),
// and one verb button per remedy, at most three, the first primary. `act(remedy)` carries out a
// remedy of kind recipe, set or choose. A command remedy is the page's own action for the code
// where the page does what that command does (STRINGS.pageAction): signing in, in place, and
// having a model write the answers (`context.write`); any other command, the command line's own
// message, the code and the facts are under Details, which the power view opens. A code with no
// sentence (`refused`, or one newer than this page) shows the command line's message, the one
// reason known. `context`: {model, examples} as the person chose them; `write`, which opens the
// writing of examples; `signedIn`, called once a token is saved; `again`, the address that trains
// the run again. Nothing is read from the message's or a command's words.
function refusalView(record, context = {}, act = null, prefix = "") {
  const [headline, , sentence] = STRINGS.refusal[record.code] || STRINGS.refusalFallback;
  const facts = record.facts || {};
  const named = { model: facts.repo_id || facts.model || context.model, examples: context.examples };
  const remedies = (record.remedies || []).slice(0, 3);
  const commands = remedies.filter((remedy) => typeof remedy.command === "string");
  const slot = h("div");
  const pageAction = STRINGS.pageAction[record.code];
  const signIn = pageAction && record.code !== "reward_needed";
  const buttons = remedies.map((remedy) => {
    if (typeof remedy.command !== "string") return act ? [prefix + remedyLabel(remedy), () => act(remedy)] : null;
    if (signIn) return [pageAction, () => slot.replaceChildren(...nodes(hubToken(true, context.signedIn || null), context.again
      ? h("p", {}, h("a", { class: "button back", href: context.again }, "Train Again")) : null))];
    return pageAction && context.write ? [pageAction, context.write] : null;
  }).filter(Boolean);
  const page = signIn && typeof facts.repo_id === "string" ? `https://huggingface.co/${facts.repo_id}` : null;
  return h("div", { class: "refusal", role: "alert" },
    h("h2", {}, headline),
    h("p", {}, sentence ? worded(sentence, named) : record.message, factSentence(record.code, facts),
      page ? [" Its page: ", h("a", { href: page, target: "_blank", rel: "noreferrer" }, page.replace("https://", "")), "."] : null),
    buttons.length ? h("div", { class: "actions" }, buttons.map(([label, run], i) => button(label, run, i === 0 ? "primary" : "back"))) : null,
    slot,
    detail("Details",
      sentence ? [quiet("What the command line said:"), h("p", {}, record.message)] : null,
      commands.map((remedy) => {
        const line = h("pre", { class: "command" }, remedy.command);
        return [quiet("In a terminal:"), line, copyButton(remedy.command, line, "Copy the Command")];
      }),
      h("dl", { class: "facts" }, fact("Code", h("code", {}, record.code)),
        Object.entries(facts).map(([key, value]) => fact(key, typeof value === "string" ? value : JSON.stringify(value))))));
}

// A sentence of strings.js with the names the person chose in place of {model} and {examples};
// where the page knows none, the words STRINGS.unnamed gives, capitalised where the placeholder is.
function worded(sentence, named) {
  return sentence.replace(/\{(model|examples|Model|Examples)\}/g, (_, slot) => {
    const key = slot.toLowerCase();
    if (named[key]) return String(named[key]);
    const words = STRINGS.unnamed[key];
    return slot === key ? words : words[0].toUpperCase() + words.slice(1);
  });
}
// The code's sentence of numbers (STRINGS.refusalFacts), when the facts hold every one it names.
function factSentence(code, facts) {
  const sentence = STRINGS.refusalFacts[code];
  const needed = sentence ? [...sentence.matchAll(/\{(\w+)\}/g)].map((m) => m[1]) : [];
  if (!needed.length || !needed.every((key) => isNumber(facts[key]))) return null;
  return ` ${sentence.replace(/\{(\w+)\}/g, (_, key) => short(facts[key]))}`;
}
// A model as a sentence names it: the id without its revision.
const modelName = (spec) => (spec ? String(spec).split("@")[0] : null);

function remedyLabel(remedy) {
  if (typeof remedy.recipe === "string") {
    const title = (STRINGS.recipe[remedy.recipe] || [remedy.recipe])[0];
    return /^use /i.test(title) ? titled(title) : `Use ${titled(title)}`;
  }
  if (remedy.set && typeof remedy.set === "object") {
    return `Set ${Object.entries(remedy.set).map(([key, value]) =>
      `${(STRINGS.key[key] || [null, key])[1]} to ${typeof value === "string" ? value : JSON.stringify(value)}`).join(" and ")}`;
  }
  if (typeof remedy.choose === "string") return STRINGS.choose[remedy.choose] || `Choose ${remedy.choose}`;
  return "Try Again";
}

// A non-zero exit with no record: the reason is not known; the last line it printed, and where
// the rest is.
function unknownReason(job, lastLine) {
  return h("div", { class: "refusal", role: "alert" },
    h("h2", {}, STRINGS.unknownReason),
    lastLine ? h("p", {}, "The last thing it printed: ", h("code", {}, lastLine)) : null,
    h("p", {}, h("a", { href: `#/runs/${enc(job.id)}/details` }, "See everything it printed"), "."));
}

// ---------------------------------------------------------------- routing, polling, the sidebar

let timer = null;
let screen = 0; // increases on every route change; responses for an older screen are dropped
let activityTimer = null;

function poll(tick, id, ms = POLL_MS) {
  clearTimeout(timer);
  timer = setTimeout(() => {
    if (id === screen && !stopped) tick();
  }, ms);
}

function route() {
  if (stopped) return;
  clearTimeout(timer);
  activity.redraw = null;
  const id = ++screen;
  const main = document.getElementById("app");
  const [path, query] = (location.hash || "").split("?");
  const params = new URLSearchParams(query || "");
  const run = path.match(/^#\/runs\/([^/]+)(?:\/([a-z]+))?$/);
  markNav(path);
  document.querySelectorAll("details.overflow").forEach((menu) => { menu.open = false; });
  if (path === "#/new") newModelScreen(main, params, id);
  else if (path === "#/runs") runsScreen(main, id);
  else if (run) runScreen(main, decodeURIComponent(run[1]), run[2] || null, id);
  else if (path === "#/chat") chatScreen(main, params, id);
  else if (path === "#/models") modelsScreen(main, id);
  else if (path === "#/settings") settingsScreen(main, id);
  else if (path === "#/computer") computerScreen(main, id);
  else if (path === "#/open-recipe") sourceJobScreen(main, "recipe", params, id);
  else if (path === "#/search") sourceJobScreen(main, "search", params, id);
  else if (path === "#/workflow") sourceJobScreen(main, "workflow", params, id);
  else frontDoor(id);
  main.focus();
}

// No route: This computer while nothing has run here yet (it ends in Make Your First Model),
// else the runs; only while no other route has been asked for since. The address changes the
// moment a route is asked for (a link, an address typed, the desktop app's Go menu), and `screen`
// only once its hashchange event has run route(), a later task: a listing answered in between
// would otherwise send the page to Runs over the route asked for.
function frontDoor(id) {
  const asked = location.hash;
  const go = (to) => {
    if (id === screen && location.hash === asked) location.replace(to);
  };
  api("/jobs").then(({ jobs }) => go(jobs.length ? "#/runs" : "#/computer"), () => go("#/runs"));
}

function markNav(path) {
  const area = path.split("/")[1] || "";
  document.querySelectorAll("[data-nav]").forEach((link) => {
    if (link.dataset.nav === area) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
}

// The sidebar's running job: GET /v0/jobs, and the progress rows of a training one
// ("Training 42%, 18 minutes left"), every two seconds while a job is queued or running. `redraw`
// draws the screen shown, where it shows a run's progress.
const activity = { jobs: [], active: null, redraw: null };
// A run's progress rows (<run>/metrics.jsonl, GET .../metrics), one reader a run. The sidebar, the
// run's header, its Progress tab and the Runs list all draw these rows, and whoever reads more of
// them calls renderActivity(), which draws all of those at once: one run shows one progress.
const metricsReaders = new Map();
function metricsOf(jobId) {
  if (!metricsReaders.has(jobId)) metricsReaders.set(jobId, rowReader(`/jobs/${enc(jobId)}/metrics`));
  return metricsReaders.get(jobId);
}
const latestOf = (rows, key) => rows.findLast((row) => isNumber(row[key]))?.[key] ?? null;
async function watchActivity() {
  clearTimeout(activityTimer);
  if (stopped) return;
  try {
    const { jobs } = await api("/jobs");
    const active = jobs.find((job) => job.status === "running") || jobs.find((job) => job.status === "queued") || null;
    if (active && active.status === "running" && TRAINS.has(active.kind)) await metricsOf(active.id).read();
    Object.assign(activity, { jobs, active });
  } catch {
    if (stopped) return; // the screen says what failed
  }
  renderActivity();
  clearTimeout(activityTimer); // one loop, however many calls overlapped
  activityTimer = setTimeout(watchActivity, activity.active ? POLL_MS : IDLE_MS);
}
function trainingProgress(job) {
  const { rows } = metricsOf(job.id);
  const [step, max, eta] = ["step", "max_steps", "eta_s"].map((key) => latestOf(rows, key));
  const parts = [isNumber(step) && isNumber(max) && max > 0 ? `${Math.floor((100 * Math.min(step, max)) / max)}%` : null,
    isNumber(eta) && eta > 0 ? timeLeft(eta) : null].filter(Boolean);
  return parts.length ? ` ${parts.join(", ")}` : "";
}
// The time a run has left, worded one way wherever it shows (the sidebar, the run's header, its
// progress): an estimate, so "about", except under a minute, which `duration` already words.
const timeLeft = (seconds) => (Math.round(seconds / 60) < 1 ? `${duration(seconds)} left` : `about ${duration(seconds)} left`);
function renderActivity() {
  if (activity.redraw) activity.redraw();
  const slot = document.getElementById("activity");
  if (!slot) return;
  const job = activity.active;
  slot.hidden = !job;
  if (!job) return;
  slot.href = `#/runs/${enc(job.id)}/progress`;
  slot.textContent = statusWord(job) + (job.status === "running" ? trainingProgress(job) : "");
}

// ---------------------------------------------------------------- This computer

function computerScreen(main, id) {
  document.title = "This computer - Actuator";
  const body = h("div", { "aria-live": "polite" }, quiet("Checking this computer..."));
  main.replaceChildren(h("h1", {}, "This computer"), body);
  Promise.all([machine(true), modelsListing().catch(() => null), api("/jobs").then((answer) => answer.jobs, () => [])])
    .then(([report, listed, jobs]) => {
      if (id === screen) body.replaceChildren(...nodes(computerView(report, listed, jobs))); // a part left out prints nothing
    }, (error) => {
      if (id === screen) body.replaceChildren(problem(`This computer could not be checked: ${error.message}`));
    });
}

// `actuator doctor --json`, shown: each line is a field of its report or of the routes beside it,
// and "Can train" names the largest entry of the core's own list with each fit word, in the
// core's order; the page compares nothing. Memory is the report's `host_memory_gib` (this
// computer's memory; null where the system does not say), free space its `disk_free_gib`: `root`,
// the folder runs are kept in (`home`), and `hf_home`, where downloads land.
function computerView(report, listed, jobs) {
  const gpus = report.gpus || [];
  const rows = report.models || [];
  const sizes = new Map(((listed && listed.models) || []).map((entry) => [entry.id, entry.parameters]));
  const named = (row) => aboutSize(sizes.get(row.id)) || row.id;
  const low = rows.find((row) => row.fit === "fits_low_memory");
  const fits = rows.find((row) => row.fit === "fits");
  const canTrain = report.device === "cpu" ? null
    : low || fits ? [low ? `models up to ${named(low)} with "Use less memory"` : null,
      fits ? `${low ? "up to" : "models up to"} ${named(fits)} as they are` : null].filter(Boolean).join("; ")
      : rows.length ? "none of the models Actuator lists is known to fit" : "Actuator lists no model for this computer";
  const hub = report.hub || {};
  const tools = report.tools || {};
  const free = report.disk_free_gib || {};
  const engines = Object.entries(report.engines || {});
  return [
    report.device === "cpu" ? h("p", { class: "callout tone-open" }, "This computer has no graphics chip Actuator can use. " +
      "It can train the smallest model on its processor; that takes much longer.") : null,
    h("dl", { class: "facts" },
      gpus.length ? fact("Graphics", gpus.map((card) => `${card.name || card.id}, ${gib(card.memory_gib)}`).join("; ")) : null,
      isNumber(report.host_memory_gib) ? fact("Memory", gib(report.host_memory_gib)) : null,
      isNumber(free.root) ? fact("Disk", `${gib(free.root)} free${report.home ? ` in ${report.home}` : ""}`) : null,
      canTrain ? fact("Can train", canTrain) : null,
      fact("Use it in", tools.ollama ? "Ollama (found)" : "Ollama is not installed: ollama.com/download")),
    h("p", {}, h("a", { class: "button", href: "#/new" }, jobs.length ? "New Model" : "Make Your First Model")),
    detail("Details",
      h("dl", { class: "facts" },
        engines.map(([name, why]) => fact(ENGINES[name] || name, why ?? "ready")),
        "gguf" in tools ? fact("Export tools", tools.gguf ?? "ready") : null,
        isNumber(free.hf_home) ? fact("Room for downloads", `${gib(free.hf_home)} free`) : null,
        // Null where huggingface_hub is not installed to ask: not known, neither signed in nor out.
        "signed_in" in hub ? fact("Hugging Face", hub.signed_in === null ? "not known: huggingface_hub is not installed"
          : hub.signed_in ? "signed in" : "not signed in (some models need it)") : null,
        hub.offline ? fact("Offline", "only what is downloaded is used") : null),
      rows.length ? h("div", { class: "power-only" }, h("h3", {}, "Each listed model"),
        table(["Model", "Fit", "Why"], rows.map((row) => [row.id, STRINGS.fit[row.fit] || row.fit, row.reason]))) : null,
      h("div", { class: "power-only" }, h("h3", {}, "The whole report"), h("pre", { class: "raw" }, JSON.stringify(report, null, 2)),
        quiet("The same report in a terminal: ", h("code", {}, "actuator doctor --json")))),
  ];
}
const ENGINES = { actuator: "Actuator's engine", trl: "TRL", unsloth: "Unsloth", mlx: "MLX", vllm: "vLLM" };

// ---------------------------------------------------------------- New Model

// A paste is plain lines, one text example each: its `source_name` is a .txt, which the data
// step reads line by line.
const PASTE_NAME = "paste.txt";
const NOT_UTF8 = "This file is not UTF-8 text, which is what Actuator reads. Save it as UTF-8 and choose it again.";
const PARQUET = "A Parquet file cannot be sent from a browser, which sends a file as text. Save it as .jsonl or .csv, or open it in the desktop app.";

// The writers `actuator data generate` drives (actuator/recipes/data.py GenerateSpec).
const WRITERS = [
  ["ollama", "Ollama", "A model you run in Ollama on this computer, by the name Ollama shows for it, for example llama3.2."],
  ["transformers", "A model downloaded to this computer", "A Hugging Face model id (owner/name, pinned as owner/name@revision) or a model folder."],
];

// One control per recipe key, drawn from its schema's type; left empty, the named recipe's value
// or train's own stands, which `standing` says once the run is checked ("Default: value (why)").
// A select's values are JSON, so a choice reads back as its own type. Allowed values come as
// pydantic writes a Literal: one as `const`, several as `enum`. A key the schema types as an
// array is a list box; as an object, a JSON box.
function keyField({ key, schema, flag }) {
  const branches = schema.anyOf || [schema];
  const types = branches.map((b) => b.type);
  const values = branches.flatMap((b) => ("const" in b ? [b.const] : b.enum || []));
  const id = `key-${key.replace(/[^\w-]/g, "-")}`;
  const unset = option("", "As train sets it");
  const control = types.includes("object") ? mappingBox(id)
    : types.includes("array") ? listBox(id, values)
      : types.includes("boolean") ? h("select", { id }, unset, option("true", "On"), option("false", "Off"))
        : values.length ? h("select", { id }, unset, values.map((c) => option(JSON.stringify(c), c)),
          types.includes("null") ? option("null", "Off") : null)
          : h("input", { id, type: types.includes("string") ? "text" : "number", step: "any", autocomplete: "off", spellcheck: "false" });
  control.dataset.key = key;
  const label = (STRINGS.key[key] || [null, key])[1];
  const standing = h("span", { class: "toggle-note quiet" });
  const toggle = h("span", { class: "toggle-note quiet" });
  const element = field(id, label, control, schema.description, flag ? `${key}  ${flag}` : key);
  element.append(standing, toggle);
  return { key, element, control, toggle, standing };
}
// A value as a key's field words it: on and off as its select says them, a list by commas.
function valueWords(value) {
  if (value === true) return "On";
  if (value === false || value === null) return "Off";
  if (Array.isArray(value)) return value.join(", ");
  return typeof value === "object" ? JSON.stringify(value) : String(value);
}
const option = (value, label) => h("option", { value }, label);

// A list-valued key (training.report_to, lora.targets) as one line of names separated by commas,
// sent as a JSON list; a lone name the key also takes as a value of its own (lora.targets'
// all-linear) is sent as itself.
function listBox(id, values) {
  const box = h("input", { id, type: "text", autocomplete: "off", spellcheck: "false",
    placeholder: values.length ? `${values.join(" or ")}, or names separated by commas` : "Names separated by commas" });
  box.dataset.list = JSON.stringify(values);
  return box;
}
const listOf = (box) => {
  const names = box.value.split(",").map((name) => name.trim()).filter((name) => name);
  return names.length === 1 && JSON.parse(box.dataset.list).includes(names[0]) ? names[0] : names;
};

// A mapping-valued key (trainer_args, lora_args, model_args, engine_args: settings passed
// straight to TRL, PEFT, transformers and the engine) as a JSON box. The box checks only that it
// holds a JSON object; `actuator train` checks the keys inside and names the closest on a typo.
function mappingBox(id) {
  const box = h("textarea", { id, rows: "3", spellcheck: "false", placeholder: '{"name": value}' });
  box.addEventListener("input", () => {
    let parsed = null;
    try {
      parsed = box.value.trim() ? JSON.parse(box.value) : {};
    } catch {
      parsed = null;
    }
    const mapping = parsed !== null && typeof parsed === "object" && !Array.isArray(parsed);
    box.setCustomValidity(mapping ? "" : 'Write a JSON object, for example {"use_dora": true}.');
  });
  return box;
}

// The keys the user set, as a train job's `overrides`.
function overridesOf(controls) {
  const set = controls.filter((c) => c.value.trim() !== "" && c.checkValidity());
  return Object.fromEntries(set.map((c) => [c.dataset.key,
    "list" in c.dataset ? listOf(c)
      : c.tagName === "SELECT" || c.tagName === "TEXTAREA" ? JSON.parse(c.value)
        : c.type === "number" ? Number(c.value) : c.value]));
}
// A key's control set to a value a remedy or an earlier run gives.
function setKey(control, value) {
  if ("list" in control.dataset) control.value = Array.isArray(value) ? value.join(", ") : String(value);
  else if (control.tagName === "SELECT") {
    const wanted = JSON.stringify(value);
    if (![...control.options].some((o) => o.value === wanted)) control.append(option(wanted, String(value)));
    control.value = wanted;
  } else if (control.tagName === "TEXTAREA") control.value = JSON.stringify(value);
  else control.value = String(value);
}

// `actuator train`'s own options that are not recipe keys, as a train job's keys (POST
// /v0/jobs; server/jobs.py OPTIONS). Each left empty is train's own default.
const TRAIN_OPTIONS = {
  method: [
    ["reward", "--reward", "How answers are scored", "text", "For questions without answers: trl:accuracy_reward, a probe pack's name, " +
      "or FILE.py:FUNCTION; several, comma-separated. Empty: Actuator picks one from your columns when it can, and says which."],
    ["teacher", "--teacher", "Teacher model", "text", "For learning from a teacher: a Hugging Face model id (owner/name@revision) or a model folder."],
  ],
  check: [
    ["eval", "--eval", "Judge it on", "text", "heldout, the default: the examples set aside. Or a probe pack's name, or lm-eval:TASK."],
  ],
  gpus: [
    ["gpus", "--gpus", "Graphics cards", "number", "How many of this computer's NVIDIA graphics cards to train on (default 1)."],
  ],
  aside: [
    ["unseen", "--unseen", "Share set aside to check the result", "number", "Between 0 and 1 (default 0.1): examples it never trains on, on which it is compared with the original."],
    ["dev", "--dev", "Share set aside to pick the best checkpoint", "number", "Between 0 and 1; read only when it keeps the best checkpoint."],
  ],
};
function optionFields(group) {
  return TRAIN_OPTIONS[group].map(([name, flag, label, type, hint]) => {
    const control = h("input", { id: `opt-${name}`, type, ...(type === "number" && { step: "any", min: "0" }), autocomplete: "off", spellcheck: "false" });
    control.dataset.option = name;
    control.dataset.number = type === "number" ? "yes" : "";
    return field(`opt-${name}`, label, control, hint, flag);
  });
}
const optionValues = (root) => Object.fromEntries([...root.querySelectorAll("[data-option]")]
  .filter((c) => c.value.trim() !== "")
  .map((c) => [c.dataset.option, c.dataset.number ? Number(c.value) : c.value.trim()]));

// A train job's goal (train --goal), as `actuator train --help` lists them.
function goalSelect() {
  return h("select", { id: "opt-goal" }, Object.entries(STRINGS.goal).map(([value, label]) =>
    option(value, value === "auto" ? label : `${label} (${value})`)));
}

// What a named recipe is for: its plain word, then the length and best-checkpoint keys it sets
// (GET /v0/recipes `sets`), so no number here is the page's own. The passes of the listing's
// `default` are left out: train gives some methods their own passes in their place
// (recipes/train.py), so the summary gives the steps train wrote, from the train preview.
function recipeHint(recipe, defaultName) {
  const [, lead] = STRINGS.recipe[recipe.name] || [null, recipe.about];
  const sets = recipe.sets || {};
  const steps = sets["budget.steps"];
  const epochs = recipe.name === defaultName ? null : sets["budget.epochs"];
  const length = isNumber(steps) ? `${steps} steps`
    : isNumber(epochs) ? `${epochs} ${epochs === 1 ? "pass" : "passes"} over the examples` : null;
  const derived = [length, sets["training.select_best"] === true ? "keeps the best checkpoint" : null].filter(Boolean).join(", ");
  return lead && derived ? `${lead} (${derived})` : lead || derived;
}
const recipeTitle = (name) => (STRINGS.recipe[name] || [name[0].toUpperCase() + name.slice(1).replace(/-/g, " ")])[0];

// The new model, in three steps: its examples (the data preview, POST /v0/data/preview, reads
// them as train will, with a column mapping when it cannot tell which column holds what), its
// starting model (Actuator's choice unless one is named), and training (the train preview, POST
// /v0/train/preview, runs `actuator train ... --dry-run --json` on exactly what Start Training
// sends). One form, its steps shown one at a time, so every input stays through Back and through
// a refusal. `?from=<report>` starts from a generation's examples; `?run=<job id>&remedy=<json>`
// from a failed train run's examples, with its refusal's remedy applied; `?run=<job id>&write=1`
// from its model and settings, with a model writing the examples (a refusal for want of answers).
function newModelScreen(main, params, id) {
  document.title = "New Model - Actuator";
  const listed = recipesListing();
  const runId = params.get("run");
  const fromReport = params.get("from");
  const writeAsked = params.get("write") === "1";
  let remedyAsked = null;
  try {
    remedyAsked = params.get("remedy") ? JSON.parse(params.get("remedy")) : null;
  } catch {
    remedyAsked = null;
  }

  // ------------------------------------------------ step 1: examples
  const card = (value, title, hint) => {
    const label = choice("from", value, title, hint, false);
    label.classList.add("card");
    return label;
  };
  const cards = h("div", { class: "cards" },
    card("file", "A file", desktop ? "CSV, JSONL, JSON, Parquet or text" : "CSV, JSONL, JSON or text"),
    card("documents", "Documents", "PDF, Word, Markdown or text"),
    card("hub", "Hugging Face", "a public dataset"),
    card("write", "Have a model write them", "a model on this computer writes the answers"),
    card("paste", "Paste them", "plain text, one example per line"));
  const used = h("div", { class: "used" });
  const sources = h("fieldset", {}, h("legend", {}, "What should your model learn from?"), cards,
    quiet("...or drop a file here."), used);
  const from = () => sources.querySelector("input[name=from]:checked")?.value || "";

  const file = h("input", { type: "file", id: "rows-file", accept: desktop ? ".jsonl,.json,.csv,.txt,.parquet" : ".jsonl,.json,.csv,.txt" });
  const paste = h("textarea", { id: "rows", rows: "10", spellcheck: "false" });
  const filePanel = field("rows-file", "A file of examples", file, desktop
    ? "A .jsonl, .json, .csv, .parquet or .txt file."
    : "A .jsonl, .json, .csv or .txt file saved as UTF-8 text.");
  const pastePanel = field("rows", "Your examples", paste, "One example per line, as plain text. " +
    "Examples with a question and its answer, or with two answers to choose between, go in a file.");
  const hubPanel = hubDatasets();
  const writePanel = writeExamples();
  const documentsPanel = writeExamples(true);

  // The file's exact bytes or nothing: a byte that is not UTF-8 stops here (File.text() would
  // replace it and strip a byte-order mark, training on text the file does not hold).
  const texts = new WeakMap();
  const decoded = async (chosen) => {
    if (!texts.has(chosen)) texts.set(chosen, new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(await chosen.arrayBuffer()));
    return texts.get(chosen);
  };
  // In the desktop app a chosen or dropped file is sent by its path (pathOf).
  class Unreadable extends Error {}
  async function data() {
    const kind = from();
    if (kind === "file") {
      const chosen = file.files[0];
      const path = pathOf(chosen);
      if (path) return { source_path: path };
      if (/\.parquet$/i.test(chosen.name)) throw new Unreadable(PARQUET);
      try {
        return { source_text: await decoded(chosen), source_name: chosen.name };
      } catch {
        throw new Unreadable(NOT_UTF8);
      }
    }
    if (kind === "paste") return { source_text: paste.value, source_name: PASTE_NAME };
    if (kind === "hub") return { source_hub: hubPanel.spec() };
    if (kind.startsWith("path:")) return { source_path: kind.slice(5) };
    if (kind.startsWith("hubid:")) return { source_hub: kind.slice(6) };
    return null;
  }
  const hasData = () => {
    const kind = from();
    return kind === "file" ? file.files.length > 0 : kind === "paste" ? paste.value.trim() !== ""
      : kind === "hub" ? hubPanel.spec() !== "" : kind.startsWith("path:") || kind.startsWith("hubid:");
  };
  const examplesName = () => {
    const kind = from();
    return kind === "file" ? file.files[0]?.name : kind === "paste" ? "The examples you pasted"
      : kind === "hub" ? hubPanel.spec() : usedNames.get(kind) || kind.replace(/^\w+:/, "");
  };

  // Used before: the examples earlier train runs read (a file on this computer, a Hub dataset, a
  // saved paste), and every complete generation (GET /v0/jobs). Each is read again as it is.
  const usedNames = new Map();
  function usedChoice(value, label, checked) {
    usedNames.set(value, label);
    return choice("from", value, label, null, checked);
  }
  const generated = (job) => job.kind === "generate" && job.exit_code === 0;
  const jobsRead = api("/jobs").then(({ jobs }) => {
    const seen = new Set();
    const items = [];
    for (const job of jobs) {
      const made = generated(job);
      if (!made && !(job.kind === "train" && job.source)) continue;
      const value = made ? `path:${job.report}/generated.jsonl` : job.source.startsWith("/") ? `path:${job.source}` : `hubid:${job.source}`;
      if (seen.has(value)) continue;
      seen.add(value);
      items.push([value, made ? `Written ${when(job.finished_at)} by a model on this computer` : jobName(job)]);
    }
    const preselect = fromReport ? `path:${fromReport}/generated.jsonl` : null;
    const shown = items.slice(0, 6);
    if (preselect && !shown.some(([value]) => value === preselect) && items.some(([value]) => value === preselect)) {
      shown.push(items.find(([value]) => value === preselect));
    }
    used.replaceChildren(...nodes(shown.length ? h("p", { class: "legend" }, "Used before") : null,
      shown.map(([value, label]) => usedChoice(value, label, value === preselect))));
    return jobs;
  }, (error) => {
    used.replaceChildren(problem(`Examples used before cannot be listed: ${error.message}.`));
    return [];
  });

  // What the data step reads in the examples, before anything trains. When it cannot tell which
  // column holds what, "Which column is which?" asks it in place; the train job carries the
  // answer as `columns`. Its fields are the preview's `targets` (rows.TARGETS), in the data
  // step's order, the first three shown and the rest under "More fields". A mapping reads exactly
  // the columns it names, so each field starts at the column the data step read as that field
  // (the preview's `read`) and at nothing else. It is sent only once the user maps, since a file
  // read whole without one keeps the columns a reward reads; and every send checks one column
  // per field, since the mapping is {column: field} and a column chosen twice keeps only one.
  const shown = h("div", { "aria-live": "polite", tabindex: "-1" });
  const mapFields = h("div");
  const selects = new Map(); // a field (a target) -> the select naming the column read as it
  const keeps = new Map(); // a column -> its "keep as it is" box (the column named as itself)
  let mapped = false;
  let carried = null; // a failed run's request's `columns`, applied to the first read's columns
  const recheck = button("Check These Columns", () => {
    mapped = true;
    check();
  }, "back");
  const mapping = h("div", { class: "mapping", hidden: true }, h("h3", {}, "Which column is which?"), mapFields, recheck);
  const keptColumns = () => [...keeps].filter(([, box]) => box.checked).map(([column]) => column);
  const chosenColumns = () => Object.fromEntries([
    ...[...selects].filter(([, s]) => s.value).map(([name, s]) => [s.value, name]),
    ...keptColumns().map((column) => [column, column])]);
  const columnsOf = () => (mapped ? chosenColumns() : {});
  const clashes = () => {
    const chosen = [...[...selects.values()].map((s) => s.value).filter(Boolean), ...keptColumns()];
    return [...new Set(chosen.filter((column, i) => chosen.indexOf(column) !== i))];
  };

  function mappingControls(columns, targets, read) {
    const before = new Map([...selects].map(([name, s]) => [name, s.value])); // a choice survives a re-read
    if (carried) { // the request's {column: field}, as its fields' columns
      for (const [column, target] of Object.entries(carried)) if (column !== target) before.set(target, column);
    }
    selects.clear();
    const control = (name) => {
      const select = h("select", { id: `map-${name}` }, option("", "Not in my file"), columns.map((c) => option(c, c)));
      const kept = before.has(name) ? before.get(name) : read[name];
      select.value = kept && columns.includes(kept) ? kept : "";
      select.addEventListener("change", () => { mapped = true; });
      selects.set(name, select);
      return field(`map-${name}`, (STRINGS.target[name] || name), select, null, name);
    };
    const first = targets.slice(0, 3).map(control);
    const folded = targets.slice(3).map(control);
    const filled = targets.slice(3).some((name) => selects.get(name).value);
    // A box ticked survives a re-read; the request's columns named as themselves are kept.
    const keptBefore = new Set([...keptColumns(), ...Object.entries(carried || {}).filter(([c, t]) => c === t).map(([c]) => c)]);
    carried = null;
    keeps.clear();
    const keep = columns.map((column) => {
      const box = h("input", { type: "checkbox", checked: keptBefore.has(column) });
      box.addEventListener("change", () => { mapped = true; });
      keeps.set(column, box);
      return h("label", { class: "choice" }, box, h("span", { class: "choice-title" }, column));
    });
    mapFields.replaceChildren(...first,
      h("details", { class: "more", open: filled }, h("summary", {}, "More fields (a whole conversation, a better and a worse answer, good or bad, plain text, images)"), folded),
      h("details", { class: "more", open: keptBefore.size > 0 }, h("summary", {}, "Columns kept as they are"),
        quiet("A column ticked here keeps its own name and goes with each example, for a way of scoring answers " +
          "that reads it (an answer column the training checks its answers against, say). It is not trained on."), keep));
  }

  let lastRead = null; // the data preview's answer, for the summary on the last step
  function showRead(answer) {
    const sample = answer.sample || [];
    const keys = [...new Set(sample.flatMap((row) => Object.keys(row)))];
    const columns = answer.columns || [];
    const unused = answer.unused_columns || [];
    const count = isNumber(answer.rows) ? `${answer.rows.toLocaleString()} examples` : "Examples";
    // How many rows carry images (the preview's `images`; 0 for text). The sample carries none
    // of their bytes, so the table shows their words only.
    const pictured = isNumber(answer.images) && answer.images > 0 ? answer.images : 0;
    // A run with a way to score answers (the data step's own methods for these rows: GRPO, for
    // questions without answers and for tasks) may read a column it does not train on.
    const scored = (answer.methods || []).includes("grpo");
    shown.replaceChildren(...nodes(
      answer.shape
        ? h("p", {}, h("strong", {}, `${examplesName()}: ${count}`), ` of ${STRINGS.shape[answer.shape] || answer.shape}.`,
          !pictured ? null : pictured === answer.rows ? " Every one of them carries images."
            : ` ${pictured.toLocaleString()} of them ${pictured === 1 ? "carries" : "carry"} images.`)
        : h("p", { class: "callout tone-open" }, "Actuator cannot tell which column of your file holds what: " +
          "choose them below, then press Check These Columns."),
      answer.shape ? h("p", { class: "power-only quiet" }, `Shape ${answer.shape}; ways to train on it: ${(answer.methods || []).join(", ")}.`) : null,
      keys.length ? table(keys.map((key) => [STRINGS.target[key] || key, h("code", { class: "key power-only" }, key)]),
        sample.slice(0, 5).map((row) => keys.map((key) => (key in row ? cellText(row[key]) : "")))) : null,
      answer.shape ? quiet("Some examples are set aside to check the result; it never trains on them.") : null,
      // Only once the columns are read: before a mapping, every column is "unused".
      answer.shape && unused.length ? quiet(`${unused.length === 1 ? "This column is" : "These columns are"} not trained on: `,
        unused.join(", "), ".", scored ? [" The way answers are scored may still read ", unused.length === 1 ? "it" : "them", "."] : null) : null));
    mappingControls(columns, answer.targets || [], answer.read || {});
    mapping.hidden = !columns.length;
    if (!answer.shape) {
      examplesCustomize.open = true;
      mapping.scrollIntoView({ block: "nearest" });
    }
  }

  let lastData = null; // the examples the columns below were chosen for
  let reading = null; // {key, ok}: the read of the examples and columns as last checked
  let readOk = false;
  const examplesKey = () => JSON.stringify([from(), from() === "paste" ? paste.value
    : from() === "hub" ? hubPanel.spec()
      : from() === "file" ? [...file.files].map((f) => [f.name, f.size, f.lastModified]) : null]);

  // The read of the current examples with the current columns, started once per change:
  // resolves true when train can read them.
  function check() {
    if (!hasData()) {
      reading = null;
      setRead(false);
      shown.replaceChildren(problem("Choose your examples first."));
      return Promise.resolve(false);
    }
    const examples = examplesKey();
    if (examples !== lastData) {
      lastData = examples;
      selects.clear();
      keeps.clear();
      mapped = Boolean(carried);
      mapFields.replaceChildren();
      mapping.hidden = true;
    }
    const twice = mapped ? clashes() : [];
    if (twice.length) {
      reading = null;
      setRead(false);
      shown.replaceChildren(problem(`One column can fill only one field, and ${twice.join(", ")} fills more than one. ` +
        "Choose \"Not in my file\" for all but one of them."));
      return Promise.resolve(false);
    }
    const key = JSON.stringify([examples, columnsOf()]);
    if (!reading || reading.key !== key) {
      reading = { key, ok: readExamples(key) };
      reading.ok.then((ok) => { if (reading && reading.key === key) setRead(ok); });
    }
    return reading.ok;
  }
  function setRead(ok) {
    readOk = ok;
    if (current === 0) next.disabled = !ok;
  }

  async function readExamples(key) {
    lastRead = null;
    setRead(false);
    shown.replaceChildren(quiet("Reading your examples..."));
    const latest = () => reading && reading.key === key;
    let body;
    try {
      body = await data();
    } catch (error) {
      if (latest()) shown.replaceChildren(problem(error instanceof Unreadable ? error.message : String(error)));
      return false;
    }
    const columns = columnsOf();
    const goal = goalBox.value;
    const request = body.source_hub ? { source: body.source_hub } : body.source_path ? { source: body.source_path } : body;
    try {
      const answer = await post("/data/preview", { ...request, ...(Object.keys(columns).length && { columns }),
        ...(goal && goal !== "auto" && { goal }) });
      if (!latest()) return false;
      lastRead = answer;
      const applying = Boolean(carried);
      showRead(answer);
      // The request's mapping, now on these columns: read again with it, as train will.
      if (applying) setTimeout(() => { if (id === screen) check(); });
      return Boolean(answer.shape);
    } catch (error) {
      if (!latest()) return false;
      if (error.status !== 400) reading = null; // not a refusal of these examples: Next reads again
      shown.replaceChildren(problem(error.status === 400 ? "These examples cannot be used as they are:" : "Your examples could not be read:"),
        h("p", { class: "reason" }, error.message));
      return false;
    }
  }

  const examplesCustomize = customize("which column is which, how many to set aside", mapping, optionFields("aside"));
  const step1 = h("div", {}, sources, filePanel, documentsPanel, hubPanel.element, writePanel, pastePanel, shown, examplesCustomize);
  const sync = () => {
    const kind = from();
    filePanel.hidden = kind !== "file";
    pastePanel.hidden = kind !== "paste";
    hubPanel.element.hidden = kind !== "hub";
    writePanel.hidden = writePanel.disabled = kind !== "write";
    documentsPanel.hidden = documentsPanel.disabled = kind !== "documents";
  };
  const changed = () => {
    sync();
    if (hasData()) check();
    else {
      reading = null;
      shown.replaceChildren();
      mapping.hidden = true;
      setRead(false);
    }
  };
  sources.addEventListener("change", changed);
  file.addEventListener("change", changed);
  // Pasted text is read once typing stops (a local read): Next waits on that read and takes no
  // focus while disabled, so a change event alone could leave it waiting.
  let pasteTimer = null;
  paste.addEventListener("input", () => {
    clearTimeout(pasteTimer);
    pasteTimer = setTimeout(changed, 600);
  });
  hubPanel.onChange(changed);
  // A file dropped anywhere on the examples step is the file chosen.
  step1.addEventListener("dragover", (event) => {
    if (event.dataTransfer && [...event.dataTransfer.types].includes("Files")) event.preventDefault();
  });
  step1.addEventListener("drop", (event) => {
    if (!event.dataTransfer || !event.dataTransfer.files.length) return;
    event.preventDefault();
    file.files = event.dataTransfer.files;
    cards.querySelector("input[value=file]").checked = true;
    changed();
  });

  // ------------------------------------------------ step 2: the starting model
  // GET /v0/models: the committed list (actuator/ui/models.json), this computer and the model
  // `actuator train` picks for it, decided by actuator/recipes/hardware.py and only shown here;
  // each model's fit word is the machine report's (`actuator doctor --json`'s `models`, the same
  // hardware.fits). "Let Actuator choose" sends no model, so train applies that same rule to the
  // recipe it writes (its method, length and settings can change the pick).
  const list = h("div", { "aria-live": "polite" }, quiet("Loading the starting models..."));
  const picked = h("span", {}, "Actuator picks one that suits this computer when training starts.");
  const auto = choice("model", "", "Let Actuator choose (recommended)", picked, true);
  const otherRadio = h("input", { type: "radio", name: "model", value: "other" });
  const other = h("input", { type: "text", id: "other-model", autocomplete: "off", spellcheck: "false" });
  other.addEventListener("input", () => { otherRadio.checked = other.value.trim() !== ""; });
  const otherChoice = h("label", { class: "choice" }, otherRadio, h("span", { class: "choice-title" }, "Another model"),
    h("span", { class: "choice-hint" }, "A Hugging Face model id (owner/name, pinned as owner/name@revision) or a model folder on this computer."));
  const gate = h("div", { "aria-live": "polite" });
  let gateAsked = ""; // the model whose gated state was last asked for
  const chooseAnother = () => {
    gateAsked = "";
    other.value = "";
    auto.querySelector("input").checked = true;
    gate.replaceChildren();
  };
  // The sign-in banner for a gated model however it was named: from the search, which says
  // whether each is gated, or by id (typed, chosen among the downloaded ones, or a run's), asked
  // of the same search, unfiltered (GET /v0/hub/models: list_models, which reports `gated`) for that exact
  // id once the name is whole. The latest name's answer is the one shown. Where it cannot be
  // read nothing is said here: the train preview and the run refuse a gated model themselves.
  async function gateOf(spec) {
    const repo = modelName(spec.trim()) || "";
    gateAsked = repo;
    gate.replaceChildren();
    if (!/^[\w.-]+\/[\w.-]+$/.test(repo)) return; // a folder on this computer, or no Hub id
    let models;
    try {
      ({ models } = await api(`/hub/models?search=${enc(repo)}`));
    } catch {
      return;
    }
    if (gateAsked !== repo || id !== screen) return;
    const found = models.find((entry) => entry.id.toLowerCase() === repo.toLowerCase());
    if (found && found.gated) gate.replaceChildren(...gatedBanner(found.id, chooseAnother));
  }
  other.addEventListener("change", () => gateOf(other.value));
  // `gated`: the search's own word for the model; not given, it is asked for.
  const pick = (spec, gated = null) => {
    other.value = spec;
    otherRadio.checked = true;
    modelCustomize.open = true;
    if (gated === null) gateOf(spec);
    else {
      gateAsked = "";
      gate.replaceChildren(...(gated ? gatedBanner(modelName(spec), chooseAnother) : []));
    }
    modelChanged();
  };
  const modelCustomize = customize("a model folder, an exact version, models already downloaded",
    otherChoice, field("other-model", "Model", other, null, "--model"), cachedModels(pick));
  const step2 = h("fieldset", {}, h("legend", {}, "Which model should it start from?"), auto, list,
    hubSearch(pick), gate, modelCustomize);
  const model = () => (otherRadio.checked ? other.value.trim() : step2.querySelector("input[name=model]:checked")?.value || "");
  const fitOf = new Map(); // id -> the machine report's fit row
  let suggested = null;
  // The machine report is asked for at once, beside the list, not after it: the server runs
  // `actuator doctor --json` for it, which takes seconds on a page that has not read it yet, and
  // each listed model's fit word and Downloaded tag are its fields, so until it answers the list
  // says it is checking.
  const report = machine();
  modelsListing().then(({ models, device, gpu_memory_gib: cards, default: chosen }) => {
    suggested = chosen;
    // The core's reason is written for the terminal (it names flags): the power view's.
    const reason = h("span", { class: "power-only" }, ` ${chosen.reason}.`);
    if (chosen.id) picked.replaceChildren(`For this computer: ${chosen.id}.`, reason);
    else {
      const radio = auto.querySelector("input");
      radio.checked = false;
      radio.disabled = true;
      picked.replaceChildren("Actuator lists no model for this computer: choose one below, or name one under Customize.", reason);
    }
    const marks = new Map(models.map((entry) => [entry.id, h("span", { class: "fit" })]));
    const memory = (cards || []).length ? ` Its graphics memory: ${cards.map((n) => gib(n)).join(", ")}.` : "";
    const checking = quiet("Checking whether each one fits this computer...");
    list.replaceChildren(quiet(`This is ${STRINGS.device[device] || device}.${memory} Or choose one of these:`),
      ...models.map((entry) => {
        // At depth 0 a model says whether it fits this computer and whether it is downloaded (its
        // tags, from the machine report); what the list records of it (the computer and the
        // settings it was measured with, its size and revision) is the power view's.
        const label = choice("model", `${entry.id}@${entry.revision}`, [entry.id, " ", marks.get(entry.id)], h("span", { class: "power-only" },
          entry.measured_on ? `Measured on ${entry.measured_on}: ${entry.steps} steps took ${entry.wall_s} s and used up to ${gib(entry.peak_memory_gib)}. `
            : `${entry.note || "Not measured yet."} `,
          `${short(entry.parameters)} parameters, revision `, h("code", {}, entry.revision), ". "), false);
        label.dataset.model = entry.id;
        return label;
      }), checking);
    report.then((machineReport) => {
      checking.remove();
      for (const row of machineReport.models || []) {
        fitOf.set(row.id, row);
        const mark = marks.get(row.id);
        if (!mark) continue;
        mark.prepend(h("span", { class: `tag tone-${row.fit === "too_big" ? "bad" : row.fit === "not_checked" ? "open" : "good"}` }, STRINGS.fit[row.fit] || row.fit));
        // Downloaded: the row's own `downloaded`, its pinned revision's weight files in the
        // Hugging Face cache (read through huggingface_hub's cache API by `actuator doctor`).
        if (row.downloaded === true) mark.append(h("span", { class: "tag" }, "Downloaded"));
        const label = list.querySelector(`[data-model="${CSS.escape(row.id)}"]`);
        const hint = label && label.querySelector(".choice-hint");
        if (hint) hint.append(h("span", { class: "power-only" }, row.reason, ".")); // the terminal's words: the power view's
        if (row.fit === "too_big" && label) { // the core's word, shown: chosen only under Customize
          const radio = label.querySelector("input");
          radio.disabled = true;
          radio.checked = false;
          label.classList.add("disabled");
        }
      }
      modelChanged();
    }, (error) => {
      checking.replaceWith(quiet(`Whether each model fits is not known: ${error.message}.`));
    });
  }, (error) => {
    list.replaceChildren(problem(`The list of starting models could not be loaded: ${error.message}. ` +
      "Actuator still chooses one when training starts, or under Customize you can name a model yourself."));
  });
  // The fit word of what is chosen: the listed model's, or for Actuator's choice its pick's.
  const chosenFit = () => {
    const spec = model();
    const id = spec ? spec.split("@")[0] : suggested && suggested.id;
    return (id && fitOf.get(id) || {}).fit || null;
  };

  // ------------------------------------------------ step 3: train
  const summary = h("dl", { class: "facts" });
  const lengths = h("div", {}, quiet("Loading..."));
  const lowBox = h("input", { type: "checkbox", id: "low-memory" });
  const lowField = h("label", { class: "choice", hidden: true }, lowBox, h("span", { class: "choice-title" }, "Use less memory"),
    h("span", { class: "choice-hint" }, (STRINGS.recipe["low-memory"] || [])[1] || ""));
  const also = h("div", {}, choice("recipe", "", "Nothing else", null, true));
  const keyGroups = new Map(STRINGS.keyGroups.map(([group, title]) => [group, h("fieldset", { class: "group" }, h("legend", {}, title))]));
  const keyControls = [];
  const toggles = new Map(); // key -> its peak-memory note
  const standings = new Map(); // key -> its control and its "Default: value (why)" note
  const goalBox = goalSelect();
  const fsdp = h("input", { type: "checkbox", id: "opt-fsdp_offload" });
  // `actuator train --full-finetuning` (the job's `full_finetuning`), Unsloth Studio's "Full
  // Fine-tuning": every weight trains, where by default a small adapter beside the model does.
  // What it cannot go with (holding the model in 4 bits, Use less memory) train refuses, and the
  // run check shows that refusal.
  const full = h("input", { type: "checkbox", id: "opt-full_finetuning" });
  const methodGroup = h("fieldset", { class: "group" }, h("legend", {}, "How it learns"),
    field("opt-goal", "How it learns", goalBox, "Read from the examples: questions with answers learn the answers, " +
      "a better and a worse answer learn which is better, questions alone learn with a way to score answers.", "--goal"),
    h("label", { class: "choice" }, full, h("span", { class: "choice-title" }, "Full fine-tuning"),
      h("span", { class: "choice-hint" }, "Train every weight of the model, not a small adapter beside it. It needs much " +
        "more memory, and the model it saves is a whole copy."), h("code", { class: "key power-only" }, "--full-finetuning")),
    optionFields("method"));
  const checkGroup = h("fieldset", { class: "group" }, h("legend", {}, "Check"), optionFields("check"));
  const gpuGroup = h("fieldset", { class: "group" }, h("legend", {}, "Graphics cards"), optionFields("gpus"),
    h("label", { class: "choice" }, fsdp, h("span", { class: "choice-title" }, "Keep the model in the computer's memory"),
      h("span", { class: "choice-hint" }, "With several graphics cards: they share the model and keep it in the computer's memory " +
        "while it trains, so it fits where it would not on the cards alone, more slowly."), h("code", { class: "key power-only" }, "--fsdp-offload")));
  const settingsView = h("div", { class: "view" }, methodGroup, checkGroup, gpuGroup,
    h("fieldset", { class: "group" }, h("legend", {}, "Also"), also), [...keyGroups.values()]);
  const recipeText = h("pre", { class: "raw recipe-text", tabindex: "0" }, "The recipe appears once the run is checked.");
  const commandText = h("pre", { class: "command", tabindex: "0" }, "The command appears once the run is checked.");
  const recipeView = h("div", { class: "view", hidden: true },
    // Read-only: it names the examples' split in the preview's own folder, which the preview
    // removes, so the same inputs run it through Start Training, which writes this same recipe.
    // A recipe file to change is Open Recipe File's (#/open-recipe).
    quiet("Every value train chose or you set, with the reason for each, as actuator train writes it. Start Training runs it."), recipeText,
    copyButton(() => recipeText.textContent, recipeText, "Copy the Recipe"));
  const commandView = h("div", { class: "view", hidden: true },
    quiet("The command that runs this, in a terminal."), commandText, copyButton(() => commandText.textContent, commandText, "Copy the Command"));
  const views = h("div", { class: "segmented", role: "radiogroup", "aria-label": "Show" },
    ["Settings", "Recipe file", "Command"].map((label, i) => h("label", {},
      h("input", { type: "radio", name: "view", value: String(i), checked: i === 0 }), h("span", {}, label))));
  views.addEventListener("change", () => {
    const at = Number(views.querySelector("input:checked").value);
    [settingsView, recipeView, commandView].forEach((view, i) => { view.hidden = i !== at; });
  });
  const trainCustomize = customize(null, views, settingsView, recipeView, commandView);
  const checkState = h("div", { "aria-live": "polite" });
  const step3 = h("div", {}, h("h2", { class: "step-title" }, "Ready to train"), summary,
    h("fieldset", {}, h("legend", {}, "How long?"), lengths), lowField, checkState, trainCustomize);

  const checkedValue = (name) => form.querySelector(`input[name=${name}]:checked`)?.value || null;
  const recipes = listed.then((listing) => {
    lengths.replaceChildren(h("div", { class: "lengths" }, ...listing.recipes.filter((r) => r.length).map((r) =>
      choice("mode", r.name, recipeTitle(r.name), [recipeHint(r, listing.default), h("code", { class: "key power-only" }, ` --${r.name}`)], r.name === listing.default))));
    also.append(...listing.recipes.filter((r) => !r.length).map((r) =>
      choice("recipe", r.name, recipeTitle(r.name), [recipeHint(r, listing.default), h("code", { class: "key power-only" }, ` --recipe=${r.name}`)], false)));
    for (const entry of listing.keys) {
      const made = keyField(entry);
      keyControls.push(made.control);
      toggles.set(entry.key, made.toggle);
      standings.set(entry.key, made);
      const group = (STRINGS.key[entry.key] || ["other"])[0];
      (keyGroups.get(group) || keyGroups.get("other")).append(made.element);
    }
    for (const [, group] of keyGroups) group.hidden = group.children.length < 2; // a legend alone
    return listing;
  }, (error) => {
    lengths.replaceChildren(problem(`The named recipes could not be loaded: ${error.message}. Training still runs, at its default length.`));
    return null;
  });
  // The depth-0 "Use less memory" is the named recipe low-memory, the same choice as under Also.
  lowBox.addEventListener("change", () => {
    const radio = also.querySelector(`input[value="${lowBox.checked ? "low-memory" : ""}"]`);
    if (radio) radio.checked = true;
  });
  also.addEventListener("change", () => { lowBox.checked = checkedValue("recipe") === "low-memory"; });

  // The train job, as Start Training sends it and the train preview checks it.
  async function trainBody() {
    const [mode, recipe, columns] = [checkedValue("mode"), checkedValue("recipe"), columnsOf()];
    const overrides = overridesOf(keyControls);
    return { kind: "train", ...(await data()), ...(model() && { model: model() }), goal: goalBox.value || "auto",
      ...(mode && { mode }), ...(recipe && { recipe }), ...(Object.keys(overrides).length && { overrides }),
      ...(Object.keys(columns).length && { columns }), ...optionValues(form), ...(fsdp.checked && { fsdp_offload: true }),
      ...(full.checked && { full_finetuning: true }), out: null };
  }

  // POST /v0/train/preview: `actuator train ... --dry-run --json` on the train job's own body,
  // once per change, the latest answer shown. Start Training is held back only by its refusal.
  let previewed = null; // the body last sent
  let previewTimer = null;
  let refusedBy = null;
  let estimate = null;
  let split = null; // the preview's {train, dev, unseen} counts, or null
  let stepsRow = null; // the preview's budget.steps row ({key, value, why}), or null
  const schedulePreview = () => {
    clearTimeout(previewTimer);
    previewTimer = setTimeout(previewRun, 500);
  };
  async function previewRun() {
    if (current !== 2 || id !== screen) return;
    let body;
    try {
      body = await trainBody();
    } catch (error) {
      checkState.replaceChildren(problem(error instanceof Unreadable ? error.message : String(error)));
      return;
    }
    const key = JSON.stringify(body);
    if (key === previewed) return;
    previewed = key;
    checkState.replaceChildren(quiet("Checking the run..."));
    let answer;
    try {
      answer = await post("/train/preview", body);
    } catch (error) {
      if (previewed !== key || id !== screen) return;
      refusedBy = null;
      showRefusal(null);
      checkState.replaceChildren(problem(`The run could not be checked: ${error.message}`));
      return;
    }
    if (previewed !== key || id !== screen) return;
    estimate = answer.estimate || null;
    split = answer.split || null;
    // Each key train set, with the reason it wrote beside it (the preview's `settings`), on the
    // key's field while the field is left to train.
    const defaults = new Map((answer.settings || []).map((row) => [row.key, row]));
    stepsRow = defaults.get("budget.steps") || null;
    for (const [key, { control, standing }] of standings) {
      const row = defaults.get(key);
      standing.replaceChildren(row && control.value.trim() === "" ? `Default: ${valueWords(row.value)}${row.why ? ` (${row.why})` : ""}.` : "");
    }
    recipeText.textContent = answer.recipe || "";
    commandText.textContent = answer.command || "";
    refusedBy = answer.refused || null;
    showRefusal(refusedBy);
    showSummary();
    for (const [, note] of toggles) note.replaceChildren();
    for (const toggle of (estimate && estimate.toggles) || []) {
      toggles.get(toggle.key)?.replaceChildren(`Peak memory ${gib(estimate.peak_gib)} now; ${gib(toggle.peak_gib)} with ${
        typeof toggle.value === "string" ? toggle.value : JSON.stringify(toggle.value)}.`);
    }
  }
  function showRefusal(record) {
    next.disabled = current === 2 && Boolean(record);
    // Named as the person chose them: the examples, and the model (Actuator's pick when none was).
    const context = { examples: examplesName() || null, model: modelName(model() || (suggested && suggested.id)),
      write: writeThem, signedIn: checkAgain };
    checkState.replaceChildren(...(record ? [refusalView(record, context, applyRemedy)] : []));
  }
  // The page's own action for a refusal for want of answers: a model on this computer writes
  // them (the "Have a model write them" panel of the first step).
  function writeThem() {
    cards.querySelector("input[value=write]").checked = true;
    changed();
    show(0);
    writePanel.querySelector("input[type=text]")?.focus();
  }
  // Once a token is saved, the run is checked again: the same body would not be sent twice.
  function checkAgain() {
    previewed = null;
    schedulePreview();
  }

  // A remedy of a refusal record, carried out on this form; the run is checked again.
  async function applyRemedy(remedy) {
    const listing = await recipes;
    if (typeof remedy.recipe === "string") {
      const isLength = listing && listing.recipes.some((r) => r.name === remedy.recipe && r.length);
      const radio = form.querySelector(`input[name=${isLength ? "mode" : "recipe"}][value="${CSS.escape(remedy.recipe)}"]`);
      if (radio) radio.checked = true;
      lowBox.checked = checkedValue("recipe") === "low-memory";
      show(2);
    } else if (remedy.set && typeof remedy.set === "object") {
      for (const [key, value] of Object.entries(remedy.set)) {
        const control = keyControls.find((c) => c.dataset.key === key);
        if (control) setKey(control, value);
      }
      trainCustomize.open = true;
      show(2);
    } else if (remedy.choose === "model") show(1);
    else if (remedy.choose === "data") show(0);
    else if (remedy.choose === "reward") {
      show(2);
      trainCustomize.open = true;
      document.getElementById("opt-reward")?.focus();
    }
    schedulePreview();
  }

  function showSummary() {
    const name = examplesName() || "Your examples";
    const columns = Object.entries(columnsOf());
    const peak = estimate && isNumber(estimate.peak_gib) ? estimate.peak_gib : null;
    const memoryFact = h("span", {}, peak === null ? "" : `about ${gib(peak)}`);
    // The estimate beside the memory of the card it is compared with (the machine report's
    // first), both as the core gives them; the page compares nothing.
    if (peak !== null) {
      machine().then((report) => {
        const card = (report.gpus || [])[0];
        if (card && isNumber(card.memory_gib)) {
          memoryFact.textContent = `about ${gib(peak)} of ${report.device === "mps" ? "this Mac's" : "the"} ${gib(card.memory_gib)}${
            report.device === "mps" ? "" : " on its graphics card"}`;
        }
      }, () => {});
    }
    // The split train wrote (the preview's `split`): learned from, and set aside to check the
    // result and, when it keeps the best checkpoint, to pick it.
    const counted = split && isNumber(split.train) ? [`${split.train.toLocaleString()} to learn from`,
      isNumber(split.unseen) ? `${split.unseen.toLocaleString()} set aside to check the result` : null,
      isNumber(split.dev) && split.dev > 0 ? `${split.dev.toLocaleString()} to pick the best checkpoint` : null].filter(Boolean).join(", ") : null;
    summary.replaceChildren(...[
      fact("Examples", counted ? `${name}: ${counted}` : lastRead && isNumber(lastRead.rows) && lastRead.shape
        ? `${name}: ${lastRead.rows.toLocaleString()} examples of ${STRINGS.shape[lastRead.shape] || lastRead.shape}` : name),
      columns.length ? fact("Columns", columns.map(([column, target]) => `${column} as ${STRINGS.target[target] || target}`).join(", ")) : [],
      fact("Model", model() ? h("code", {}, model()) : "Actuator's choice for this computer, made when training starts"),
      // The steps train wrote and its reason (the preview's budget.steps row), which for a length
      // in passes depends on the method as well as the examples.
      ...(stepsRow && isNumber(stepsRow.value) ? [fact("Length", `${stepsRow.value.toLocaleString()} ${stepsRow.value === 1 ? "step" : "steps"}`),
        stepsRow.why ? h("dd", { class: "power-only quiet" }, stepsRow.why) : []] : []),
      peak !== null ? fact("Memory", memoryFact) : [],
      estimate && estimate.basis ? h("dd", { class: "power-only quiet" }, estimate.basis) : [],
    ].flat());
  }

  // ------------------------------------------------ the form and its steps
  const steps = [["Examples", step1], ["Starting model", step2], ["Train", step3]];
  const stepper = h("ol", { class: "steps" }, steps.map(([label], i) => h("li", { "data-step": String(i) }, label)));
  const back = button("Back", () => show(current - 1), "back");
  const next = h("button", { type: "submit", class: "primary" });
  const failure = h("div", { "aria-live": "assertive" });
  const note = h("div");
  const form = h("form", { class: "job-form", novalidate: true }, note, steps.map(([, step]) => step),
    h("div", { class: "actions" }, back, " ", next), failure);
  let current = 0;

  function show(index) {
    current = index;
    steps.forEach(([, step], k) => { step.hidden = k !== index; });
    stepper.querySelectorAll("li").forEach((item, k) => {
      if (k === index) item.setAttribute("aria-current", "step");
      else item.removeAttribute("aria-current");
    });
    back.hidden = index === 0;
    next.textContent = index === steps.length - 1 ? "Start Training" : "Next";
    next.disabled = index === 0 ? !readOk : index === 2 ? Boolean(refusedBy) : false;
    if (index === 2) {
      // Use less memory at depth 0 where the chosen model fits only with it (its fit word).
      lowField.hidden = chosenFit() !== "fits_low_memory" && !lowBox.checked;
      showSummary();
      schedulePreview();
    }
  }
  function modelChanged() {
    if (current === 2) show(2);
  }

  async function valid(index) {
    other.required = otherRadio.checked; // "Another model" chosen needs its name
    const invalid = [...steps[index][1].querySelectorAll("input, textarea, select")].find((control) => !control.checkValidity());
    // A message on a control inside a closed fold would not be seen.
    for (let fold = invalid && invalid.closest("details"); fold; fold = fold.parentElement && fold.parentElement.closest("details")) fold.open = true;
    if (invalid) return invalid.reportValidity();
    if (index === 0 && !(await check())) {
      shown.focus();
      return false;
    }
    return true;
  }

  form.addEventListener("change", (event) => {
    if (step2.contains(event.target)) modelChanged();
    if (current === 2 && step3.contains(event.target)) schedulePreview();
  });
  form.addEventListener("input", (event) => {
    if (current === 2 && step3.contains(event.target) && event.target.matches("input[type=text], input[type=number], textarea")) schedulePreview();
  });
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    failure.replaceChildren();
    if (!(await valid(current))) return;
    if (current < steps.length - 1) {
      show(current + 1);
      return;
    }
    await recipes;
    let body;
    try {
      body = await trainBody();
    } catch (error) {
      failure.replaceChildren(problem(error instanceof Unreadable ? error.message : String(error)));
      return;
    }
    startJob(body, next, failure);
  });

  // A failed train run's remedy: New Model on that run's inputs, with the remedy applied. The
  // inputs are the job's `request` (the body POST /v0/jobs accepted, its pasted text left out), so
  // a model or setting picked by hand is kept; the examples are the job's `source` (the file a
  // paste was saved as, the file, or the Hub dataset). A record whose `request` is null gives only
  // its examples. The page reads nothing back from a job's command line.
  if (runId) {
    form.inert = true; // its fields are about to be filled: nothing typed is replaced
    Promise.all([api(`/jobs/${enc(runId)}`), jobsRead, recipes]).finally(() => { form.inert = false; }).then(([job, , listing]) => {
      if (id !== screen) return;
      const asked = job.request && typeof job.request === "object" ? job.request : null;
      const sameExamples = Boolean(job.source) && !writeAsked && !(remedyAsked && remedyAsked.choose === "data");
      if (sameExamples) {
        const value = job.source.startsWith("/") ? `path:${job.source}` : `hubid:${job.source}`;
        if (!sources.querySelector(`input[name=from][value="${CSS.escape(value)}"]`)) used.append(usedChoice(value, jobName(job), false));
        sources.querySelector(`input[name=from][value="${CSS.escape(value)}"]`).checked = true;
      }
      if (writeAsked) cards.querySelector("input[value=write]").checked = true;
      const left = asked && listing ? carryOver(asked, sameExamples) : [];
      note.replaceChildren(h("p", { class: "callout tone-busy" }, `Starting again from ${jobName(job)}`,
        asked && listing ? (sameExamples ? ": its examples, model and settings" : ": its model and settings") : sameExamples ? ", on the same examples" : "",
        remedyAsked ? `, with this change: ${remedyLabel(remedyAsked)}` : "", ".",
        asked && listing ? "" : " The model and the other settings start as Actuator sets them.",
        left.length ? [" Some of its settings have no field here and are not carried over",
          h("span", { class: "power-only" }, ": ", h("code", {}, left.join(", "))), "."] : null));
      changed();
      if (!remedyAsked || remedyAsked.choose === "data") return;
      // The second check is the read with the carried column mapping, once the first read has
      // put it on the columns (the same read again when nothing was carried).
      check().then(() => check()).then((ok) => {
        if (!ok || id !== screen) return;
        show(remedyAsked.choose === "model" ? 1 : 2);
        applyRemedy(remedyAsked);
      });
    }, (error) => note.replaceChildren(problem(`That run could not be read: ${error.message}.`)));
  }
  // A request's keys, back on the form's fields; the keys it has no field for are returned. The
  // model goes to Another model exactly as requested (its revision kept). Its column mapping is
  // carried only onto the same examples.
  function carryOver(asked, sameExamples) {
    const handled = new Set(["kind", "source_path", "source_text", "source_hub", "source_name", "out"]);
    const left = [];
    const take = (key, apply) => {
      handled.add(key);
      if (asked[key] !== undefined && asked[key] !== null) apply(asked[key]);
    };
    take("model", (spec) => pick(String(spec)));
    take("goal", (goal) => { goalBox.value = goal; });
    for (const name of ["mode", "recipe"]) {
      take(name, (value) => {
        const radio = form.querySelector(`input[name=${name}][value="${CSS.escape(value)}"]`);
        if (radio) radio.checked = true;
        else left.push(`${name}=${value}`);
      });
    }
    lowBox.checked = checkedValue("recipe") === "low-memory";
    take("overrides", (overrides) => {
      for (const [key, value] of Object.entries(overrides)) {
        const control = keyControls.find((c) => c.dataset.key === key);
        if (control) setKey(control, value);
        else left.push(key);
      }
    });
    take("columns", (columns) => { if (sameExamples) carried = columns; });
    for (const control of form.querySelectorAll("[data-option]")) take(control.dataset.option, (value) => { control.value = String(value); });
    take("fsdp_offload", (on) => { fsdp.checked = on === true; });
    take("full_finetuning", (on) => { full.checked = on === true; });
    return [...left, ...Object.keys(asked).filter((key) => !handled.has(key) && asked[key] !== null && asked[key] !== false)];
  }
  if (!runId && fromReport) jobsRead.then(() => changed());

  sync();
  show(0);
  main.replaceChildren(h("h1", {}, "New Model"), stepper, form);
}

// A Hugging Face dataset (GET /v0/hub/datasets: list_datasets, most downloaded first; GET
// /v0/hub/datasets/parts: its configurations and their splits), pinned to its current revision
// and passed to train as one string, owner/name/config/split@revision. The part and split start
// at the first the Hub lists, as the Hub's own viewer does. A dataset id typed instead is sent as
// typed.
function hubDatasets() {
  const words = h("input", { type: "search", id: "dataset-search", autocomplete: "off", spellcheck: "false" });
  const go = button("Search", () => search(), "back");
  const found = h("div", { "aria-live": "polite" });
  const parts = h("div");
  const gate = h("div");
  const typed = h("input", { type: "text", id: "rows-hub", autocomplete: "off", spellcheck: "false" });
  let chosen = null; // {id, revision, config, split}
  const listeners = [];
  const changed = () => listeners.forEach((listener) => listener());
  async function search() {
    const text = words.value.trim();
    if (!text) return;
    found.replaceChildren(quiet("Searching Hugging Face..."));
    try {
      const { datasets } = await api(`/hub/datasets?search=${enc(text)}`);
      found.replaceChildren(datasets.length ? h("div", { class: "picks" }, datasets.map((dataset) => {
        const facts = [isNumber(dataset.downloads) ? `${dataset.downloads.toLocaleString()} downloads` : null,
          dataset.gated ? "its owner must give you access" : null].filter(Boolean).join(", ");
        const label = choice("dataset", dataset.id, dataset.id, facts, false, !dataset.revision);
        label.querySelector("input").addEventListener("change", () => use(dataset));
        return label;
      })) : quiet(`No dataset on Hugging Face has "${text}" in its name.`));
    } catch (error) {
      found.replaceChildren(problem(`Hugging Face could not be searched: ${error.message}`));
    }
  }
  // A dataset chosen is read once its parts are known (or known not to be readable), so it is
  // downloaded once, by the part and split it trains on.
  async function use(dataset) {
    typed.value = "";
    chosen = { id: dataset.id, revision: dataset.revision, config: null, split: null, ready: false };
    gate.replaceChildren(...(dataset.gated ? gatedBanner(dataset.id, () => {
      chosen = null;
      found.querySelectorAll("input").forEach((radio) => { radio.checked = false; });
      gate.replaceChildren();
      parts.replaceChildren();
      changed();
    }, "datasets/") : []));
    parts.replaceChildren(quiet("Reading its parts..."));
    changed();
    try {
      const { configs } = await api(`/hub/datasets/parts?id=${enc(dataset.id)}&revision=${enc(dataset.revision)}`);
      if (!chosen || chosen.id !== dataset.id) return;
      const part = h("select", { id: "dataset-part" }, configs.map((c) => option(c.name, c.name)));
      const split = h("select", { id: "dataset-split" });
      const splits = () => {
        const config = configs.find((c) => c.name === part.value);
        split.replaceChildren(...((config && config.splits) || []).map((s) => option(s, s)));
        chosen.config = part.value || null;
        chosen.split = split.value || null;
      };
      part.addEventListener("change", () => { splits(); changed(); });
      split.addEventListener("change", () => { chosen.split = split.value || null; changed(); });
      splits();
      chosen.ready = true;
      parts.replaceChildren(h("div", { class: "inline-fields" }, field("dataset-part", "Part", part), field("dataset-split", "Split", split)),
        quiet("Version: pinned to ", h("code", {}, dataset.revision.slice(0, 7)), " (the dataset as it is today)."));
      changed();
    } catch (error) {
      if (chosen && chosen.id === dataset.id) {
        chosen.ready = true;
        parts.replaceChildren(quiet(`Its parts could not be read (${error.message}); its default part and the train split are used.`));
        changed();
      }
    }
  }
  words.addEventListener("keydown", (event) => {
    if (event.key === "Enter") { // search, rather than submit the form around it
      event.preventDefault();
      search();
    }
  });
  // A typed id is read on Enter, Read It or leaving the field: never while it is half typed, since
  // reading a Hub dataset downloads it.
  typed.addEventListener("change", changed);
  typed.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      changed();
    }
  });
  const readTyped = button("Read It", changed, "back");
  const spec = () => {
    if (typed.value.trim()) return typed.value.trim();
    if (!chosen || !chosen.ready) return "";
    const path = [chosen.id, chosen.config, chosen.config && chosen.split].filter(Boolean).join("/");
    return chosen.revision ? `${path}@${chosen.revision}` : path;
  };
  const element = h("div", {}, field("dataset-search", "Search Hugging Face datasets", words,
    "Words in the dataset's name. The most downloaded come first."), go, found, parts, gate,
    field("rows-hub", "Or type a dataset id", typed, "owner/name, with /config/split and @revision if you want them, " +
      "for example openai/gsm8k/main/train.", "--data"), readTyped);
  return { element, spec, onChange: (listener) => listeners.push(listener) };
}

// Have a model write them, from requests or from documents: a `generate` job (`actuator data
// generate SPEC`; from documents, with `--documents PATH`, the job's `documents`: one path, a
// document or a folder of them, typed, or in the desktop app chosen). The spec is sent as JSON,
// which YAML reads as it is; every check of it and of the documents is the CLI's. Its fields are
// required, and the panel is a fieldset its screen disables while it is hidden, so they never stop
// the screen's other steps.
const DOCUMENT_FILES = ".pdf,.docx,.md,.markdown,.txt"; // data/documents.py SUFFIXES
function writeExamples(fromDocuments = false) {
  const at = fromDocuments ? "documents-" : ""; // the two panels' own ids and radio group
  const writer = h("input", { type: "text", id: `${at}writer`, autocomplete: "off", spellcheck: "false", required: true });
  // 512: TRL 1.14.2's own default length of a generated completion (GRPOConfig.max_completion_length).
  const length = h("input", { type: "number", id: `${at}length`, min: "1", step: "1", value: "512", required: true });
  const asked = fromDocuments
    ? h("input", { type: "text", id: "documents-path", autocomplete: "off", spellcheck: "false", required: true })
    : h("textarea", { id: "requests", rows: "8", required: true });
  const start = button("Write the Examples", () => {
    for (const control of [asked, writer, length]) {
      if (!control.checkValidity()) {
        control.closest("details")?.setAttribute("open", "");
        control.reportValidity();
        return;
      }
    }
    const spec = { backend: element.querySelector(`input[name=${at}writer-kind]:checked`).value, model: writer.value.trim(),
      ...(!fromDocuments && { prompts: asked.value.split("\n").filter((line) => line.trim()) }), max_new_tokens: Number(length.value) };
    startJob({ kind: "generate", source_text: JSON.stringify(spec), ...(fromDocuments && { documents: asked.value.trim() }), out: null }, start, failure);
  });
  const failure = h("div", { "aria-live": "assertive" });
  const element = h("fieldset", { class: "panel" },
    fromDocuments ? documentsFields(asked) : null,
    h("fieldset", {}, h("legend", {}, "Which model on this computer should write them?"),
      WRITERS.map(([value, title, hint], i) => choice(`${at}writer-kind`, value, title, hint, i === 0))),
    field(`${at}writer`, "Model", writer),
    fromDocuments ? null : field("requests", "What should your model learn to answer?", asked,
      "One request per line. The model above writes an answer to each; a request and its answer make one example."),
    customize("the longest answer", field(`${at}length`, "Longest answer, in tokens", length, "A token is a word or a piece of one.")),
    h("div", { class: "actions" }, start), failure);
  return element;
}

// Where the documents are: one path, typed; in the desktop app, a document or a folder chosen
// fills it (a folder's path is its first file's path up to the folder's own name, which the file's
// webkitRelativePath begins with).
function documentsFields(path) {
  const one = h("input", { type: "file", id: "documents-file", accept: DOCUMENT_FILES });
  const folder = h("input", { type: "file", id: "documents-folder", webkitdirectory: true });
  const unread = h("div", { "aria-live": "polite" });
  const fill = (found) => {
    unread.replaceChildren(...nodes(found ? null : quiet("Its path could not be read here; type it above.")));
    if (found) path.value = found;
  };
  one.addEventListener("change", () => fill(pathOf(one.files[0])));
  folder.addEventListener("change", () => {
    const first = folder.files[0];
    const full = pathOf(first);
    const relative = first ? first.webkitRelativePath : "";
    fill(full && relative ? full.slice(0, full.length - relative.length + relative.split("/")[0].length) : "");
  });
  return [
    field("documents-path", "Where they are", path,
      "The full path of a document, or of a folder of them, on this computer: PDF, Word, Markdown or text files."),
    canPath ? h("div", { class: "inline-fields" }, field("documents-file", "Or choose a document", one),
      field("documents-folder", "Or choose a folder of them", folder)) : null,
    unread,
    quiet("A model on this computer reads them and writes questions with answers to learn from. " +
      "Training teaches the way of answering and what the documents say."),
  ];
}

// A gated model or dataset: an inline banner, not an alert. Sign In opens the token field in
// place (GET and POST /v0/hub/token); Open Its Page names its page on the Hub.
function gatedBanner(repo, chooseAnother, kind = "") {
  const where = h("div");
  const page = `https://huggingface.co/${kind}${repo}`;
  return [h("div", { class: "callout tone-open banner" },
    h("p", {}, `${repo} needs a Hugging Face account with access to it. Ask for access on its page, `,
      h("a", { href: page, target: "_blank", rel: "noreferrer" }, page.replace("https://", "")), ", then sign in here."),
    h("div", { class: "actions" },
      button("Sign In to Hugging Face", () => { where.replaceChildren(hubToken(true)); where.querySelector("input")?.focus(); }),
      button("Choose Another", chooseAnother, "back")),
    where)];
}

// POST /v0/jobs, then the new job's page. A refusal is shown with the server's own reason.
async function startJob(body, control, failure) {
  failure.replaceChildren();
  control.disabled = true;
  try {
    const job = await post("/jobs", body);
    watchActivity();
    location.hash = `#/runs/${enc(job.id)}/progress`;
  } catch (error) {
    failure.replaceChildren(problem(error.status === 400 ? "It could not start:" : "It could not be started:"),
      h("p", { class: "reason" }, error.message));
  } finally {
    control.disabled = false;
  }
}

// Hub model search (GET /v0/hub/models: huggingface_hub's list_models, `hf models ls --search`),
// for a model to train, so of the models the Hub tags safetensors (`filter`): a GGUF-only model,
// say, cannot be trained, and any other model's id can be typed.
// "Use This Model" hands `onPick` the model pinned to its current commit (id@revision), and then,
// before anything downloads, says what training it is estimated to take (GET
// /v0/models/memory?id=&revision=, recipes/memory.py) and whether it fits the disk downloads go
// to (GET /v0/cache, shutil.disk_usage), or that it is downloaded already: that revision among
// the model's `downloaded`, the cached revisions that hold all its weight files.
function hubSearch(onPick) {
  const words = h("input", { type: "search", id: "hub-search", autocomplete: "off", spellcheck: "false" });
  const go = button("Search", () => search(), "back");
  const found = h("div", { "aria-live": "polite" });
  async function search() {
    const text = words.value.trim();
    if (!text) return;
    found.replaceChildren(quiet("Searching Hugging Face..."));
    try {
      const { models } = await api(`/hub/models?search=${enc(text)}&filter=safetensors`);
      found.replaceChildren(models.length ? h("ul", { class: "picks" }, models.map(result))
        : quiet(`This search found no model to train with "${text}" in its name. If you know the one you want, type its full name under Customize.`));
    } catch (error) {
      found.replaceChildren(problem(`Hugging Face could not be searched: ${error.message}`));
    }
  }
  function result(model) {
    const note = h("p", { class: "quiet", "aria-live": "polite" });
    const use = button("Use This Model", () => {
      onPick(`${model.id}@${model.revision}`, model.gated);
      fits(model, note);
    }, "back", { disabled: !model.revision });
    const facts = [aboutSize(model.parameters), isNumber(model.downloads) ? `${model.downloads.toLocaleString()} downloads` : null,
      model.gated ? "its owner must give you access" : null].filter(Boolean).join(", ");
    return h("li", {}, h("strong", {}, model.id), facts ? ` (${facts}) ` : " ", use, note);
  }
  async function fits(model, note) {
    note.textContent = "Checking it against this computer...";
    const [memory, cache] = await Promise.allSettled([
      api(`/models/memory?id=${enc(model.id)}&revision=${enc(model.revision)}`), api("/cache")]);
    const said = [`Chosen: ${model.id}, pinned to its current version.`];
    if (memory.status === "fulfilled") {
      const entry = memory.value.models[0] || {};
      said.push(entry.absent || `Estimated peak memory to train it: ${gib(entry.gib)}.`);
    }
    if (cache.status === "fulfilled") {
      const disk = cache.value.disks.downloads;
      const here = cache.value.models.find((m) => m.id === model.id && m.downloaded.includes(model.revision));
      if (here) said.push(`It is already on this computer (${gb(here.size_bytes)}).`);
      else if (isNumber(model.size_bytes)) {
        said.push(`Downloading it takes about ${gb(model.size_bytes)}; ${gb(disk.free_bytes)} is free where downloads go.`);
        if (model.size_bytes > disk.free_bytes) said.push("That is not enough: remove a downloaded model under Models, or free space, first.");
      } else said.push(`${gb(disk.free_bytes)} is free where downloads go.`);
    }
    note.textContent = said.join(" ");
  }
  words.addEventListener("keydown", (event) => {
    if (event.key === "Enter") { // search, rather than submit the form around it
      event.preventDefault();
      search();
    }
  });
  return h("div", { class: "search-field" }, field("hub-search", "Search Hugging Face models", words,
    "Words in the model's name, for example qwen 1.5b instruct. The most downloaded come first."), go, found);
}

// The models already downloaded (GET /v0/cache: scan_cache_dir, `hf cache ls`; those with a
// `downloaded` revision, one that holds all their weight files), largest first,
// with the free space where downloads and runs go. Each can be the starting model, pinned to its
// newest downloaded version (`onPick`), or removed to free its space (POST /v0/cache/delete:
// delete_revisions, `hf cache rm`). Read when the fold is opened.
function cachedModels(onPick) {
  const shown = h("div", { "aria-live": "polite" }, quiet("Reading what is downloaded..."));
  const failure = h("div", { "aria-live": "assertive" });
  function render(cache) {
    const { downloads, jobs } = cache.disks;
    const ready = cache.models.filter((entry) => entry.downloaded.length);
    shown.replaceChildren(
      quiet(`Downloaded models take ${gb(cache.size_bytes)} in `, h("code", {}, cache.cache),
        `. Free: ${gb(downloads.free_bytes)} where downloads go, ${gb(jobs.free_bytes)} where runs are kept.`),
      ready.length ? table(["Model", "Size", ""], ready.map((entry) => [entry.id, gb(entry.size_bytes), actions(entry)]))
        : quiet("No model is downloaded yet."));
  }
  function actions(entry) {
    const use = button("Use", () => onPick(`${entry.id}@${entry.downloaded[0]}`), "back");
    const remove = removeCached(entry, render, failure);
    return [use, " ", remove];
  }
  const fold = h("details", { class: "more" }, h("summary", {}, "Models already on this computer"), shown, failure);
  fold.addEventListener("toggle", () => {
    if (fold.open) api("/cache").then(render, (error) => shown.replaceChildren(problem(`Cannot read the downloaded models: ${error.message}`)));
  });
  return fold;
}
function removeCached(entry, render, failure) {
  const remove = button("Remove", async () => {
    if (!(await confirmDialog(`Remove ${entry.id} (${gb(entry.size_bytes)}) from this computer? It is downloaded again when a run needs it.`,
      "Keep It", "Remove"))) return;
    failure.replaceChildren();
    remove.disabled = true;
    try {
      render(await post("/cache/delete", { id: entry.id }));
    } catch (error) {
      failure.replaceChildren(problem(`${entry.id} was not removed: ${error.message}`));
      remove.disabled = false;
    }
  }, "secondary");
  return remove;
}

// The Hugging Face token, for gated models (GET, POST and DELETE /v0/hub/token: get_token, whoami,
// login and logout, `hf auth login` and `hf auth logout`). Sent once, saved where every run on
// this computer reads it, never shown again; Sign Out removes it. `open`: shown at once, not folded;
// `onSaved`: called once a token is saved (a refused run check is made again).
let tokenFields = 0; // each token field's own id, for its label
function hubToken(open = false, onSaved = null) {
  const state = h("p", { "aria-live": "polite" }, "Checking for a saved token...");
  const token = h("input", { type: "password", id: `hf-token-${++tokenFields}`, autocomplete: "off", spellcheck: "false" });
  const failure = h("div", { "aria-live": "assertive" });
  const show = (answer) => {
    state.textContent = !answer.saved ? "Not signed in: no Hugging Face token is saved on this computer."
      : answer.name ? `Signed in as ${answer.name}.` : "A token is saved; Hugging Face could not confirm whose it is.";
    signOut.hidden = !answer.saved;
  };
  const signOut = button("Sign Out", async () => {
    if (!(await confirmDialog("Sign out of Hugging Face? The saved token is removed from this computer, and gated models " +
      "and datasets need a token saved again.", "Stay Signed In", "Sign Out"))) return;
    failure.replaceChildren();
    signOut.disabled = true;
    try {
      await api("/hub/token", { method: "DELETE" });
      await read();
    } catch (error) {
      failure.replaceChildren(problem(`It did not sign out: ${error.message}`));
    } finally {
      signOut.disabled = false;
    }
  }, "secondary small", { hidden: true });
  const save = button("Save Token", async () => {
    const sent = token.value.trim();
    if (!sent) return;
    failure.replaceChildren();
    save.disabled = true;
    try {
      show(await post("/hub/token", { token: sent }));
      if (token.value.trim() === sent) token.value = ""; // not one typed since
      if (onSaved) onSaved();
    } catch (error) {
      failure.replaceChildren(problem(`The token was not saved: ${error.message}`));
    } finally {
      save.disabled = false;
    }
  }, "back");
  token.addEventListener("keydown", (event) => {
    if (event.key === "Enter") { // save, rather than submit the form around it
      event.preventDefault();
      save.click();
    }
  });
  const content = [state, signOut, field(token.id, "Access token", token,
    "Make one at huggingface.co/settings/tokens (read access is enough), after asking for access on the model's page."),
  save, failure];
  const read = () => api("/hub/token").then(show, (error) => { state.textContent = `Cannot check for a token: ${error.message}`; });
  if (open) {
    read();
    return h("div", { class: "token" }, content);
  }
  const fold = h("details", { class: "more" }, h("summary", {}, "Hugging Face token"), content);
  fold.addEventListener("toggle", () => { if (fold.open) read(); });
  return fold;
}

// ---------------------------------------------------------------- Runs

function runsScreen(main, id) {
  document.title = "Runs - Actuator";
  const list = h("div", { "aria-live": "polite" }, quiet("Loading the runs..."));
  const failure = h("div", { "aria-live": "assertive" });
  main.replaceChildren(h("div", { class: "heading-row" }, h("h1", {}, "Runs"), h("a", { class: "button", href: "#/new" }, "New Model")),
    failure, list);
  let shownKey = null;
  let shown = null; // the jobs listed, while they are
  const docs = new Map(); // a finished, failed job -> its documents (its refusal record)
  async function tick() {
    let jobs;
    try {
      jobs = (await api("/jobs")).jobs;
    } catch (error) {
      if (id !== screen) return;
      shownKey = shown = null;
      list.replaceChildren(problem(`The runs could not be loaded: ${error.message}.`));
      poll(tick, id);
      return;
    }
    if (id !== screen) return;
    await Promise.all(jobs.filter((job) => failed(job) && !docs.has(job.id)).map((job) =>
      documentsOf(job).then((answer) => docs.set(job.id, answer), () => docs.set(job.id, null))));
    if (id !== screen) return;
    shown = jobs;
    draw();
    // Slower while nothing runs, so a run started elsewhere (a terminal's `actuator ui` on the
    // same folder) still appears.
    poll(tick, id, jobs.some((job) => job.status !== "finished") ? POLL_MS : IDLE_MS);
  }
  function draw() {
    const progress = shown.map((job) => (job.status === "running" ? trainingProgress(job) : ""));
    const key = JSON.stringify([shown, progress]);
    if (key === shownKey) return;
    shownKey = key; // re-render only on change, so keyboard focus survives the refresh
    list.replaceChildren(runsTable(shown, docs, progress));
  }
  activity.redraw = () => { if (shown) draw(); };
  function runsTable(jobs, documents, progress) {
    if (!jobs.length) return h("div", { class: "empty" }, h("p", {}, "No runs yet."), h("a", { class: "button", href: "#/new" }, "Make Your First Model"));
    return table(["Run", "Model", "Status", "When", "Kind", "Exit", ""], jobs.map((job, i) => [
      h("a", { href: `#/runs/${enc(job.id)}` }, jobName(job)),
      modelOf(job),
      statusView(job, documents.get(job.id) || null, progress[i]),
      when(job.created_at),
      job.kind,
      job.exit_code === null || job.exit_code === undefined ? "" : String(job.exit_code),
      job.status === "finished" ? removeRun(job, failure, tick) : "",
    ]), [null, null, null, null, "power-only", "power-only", null]);
  }
  tick();
}

// Remove a finished run (DELETE /v0/jobs/{id}: its folder, and its report folder when the report
// is the server's own), after saying what is deleted.
function removeRun(job, failure, after) {
  const own = String(job.report || "").endsWith(`/${job.id}/report`);
  const remove = button("Remove", async () => {
    // Words only: the server deletes the job's own folder, <root>/<id>, which holds its report
    // only when it was given no other report folder (<root>/<id>/report); the page names which.
    const said = `Remove ${jobName(job)}? Its folder on this computer is deleted with everything in it: ` +
      (own ? `${TRAINS.has(job.kind) ? "the model it trained, " : ""}its report and what it printed.`
        : `what it printed. Its report folder, ${job.report}, is not inside it and is kept.`) + " This cannot be undone.";
    if (!(await confirmDialog(said, "Keep It", "Remove"))) return;
    failure.replaceChildren();
    remove.disabled = true;
    try {
      await api(`/jobs/${enc(job.id)}`, { method: "DELETE" });
    } catch (error) {
      // The server's sentence as given, after the run's name, in view: it says whether the run was
      // removed (a refusal leaves it; a folder not wholly deleted after the run was unlisted is
      // said so), so the page adds no word of its own about that.
      failure.replaceChildren(problem(`${jobName(job)}: ${error.message}`));
      failure.scrollIntoView({ block: "nearest" });
      remove.disabled = false;
    }
    memo.delete(`documents:${job.id}`);
    memo.delete(`explain:${job.id}`);
    after(); // the runs as the server now lists them, either way
  }, "secondary small");
  return remove;
}

// ---------------------------------------------------------------- One run

const TABS = [["progress", "Progress"], ["better", "Is it better?"], ["try", "Try it"], ["use", "Use it"], ["details", "Details"]];
function tabsOf(kind) {
  if (TRAINS.has(kind)) return TABS;
  if (REPORTS.has(kind)) return [TABS[0], ["better", "Result"], TABS[4]];
  return [TABS[0], TABS[4]];
}
// A run's first tab: its result once it has one (it finished, or its outcome word says its report
// was judged), else its progress, which says how it ended.
function firstTab(job) {
  if (job.status !== "finished" || !REPORTS.has(job.kind)) return "progress";
  return job.exit_code === 0 || job.outcome ? "better" : "progress";
}

function runScreen(main, jobId, tab, id) {
  const path = `/jobs/${enc(jobId)}`;
  document.title = "Run - Actuator";
  main.replaceChildren(quiet("Loading the run..."));
  api(path).then((job) => {
    if (id !== screen) return;
    const tabs = tabsOf(job.kind);
    if (!tab || !tabs.some(([name]) => name === tab)) {
      location.replace(`#/runs/${enc(jobId)}/${firstTab(job)}`);
      return;
    }
    const title = h("h1", {}, jobName(job));
    const status = h("p", { class: "run-status" });
    const actions = h("div", { class: "actions" });
    const notice = h("div", { "aria-live": "polite" });
    const nav = h("nav", { class: "tabs", "aria-label": "Run" }, tabs.map(([name, label]) =>
      h("a", { href: `#/runs/${enc(jobId)}/${name}`, "aria-current": name === tab ? "page" : null }, label)));
    const body = { progress: progressTab, better: betterTab, try: tryTab, use: useTab, details: detailsTab }[tab](path, job, id);
    main.replaceChildren(h("header", { class: "run-head" }, title, status, actions), notice, nav, body.element);
    const keep = stopAndKeep(path, (answer) => header(answer), notice);
    const cancel = button("Cancel", async () => {
      const current = await api(path).catch(() => job);
      const minutes = current.started_at ? Math.round((Date.now() - new Date(current.started_at)) / 60000) : 0;
      const lost = TRAINS.has(current.kind) ? (minutes >= 1 ? `The ${minutes} minute${minutes === 1 ? "" : "s"} of training so far will be lost.` : "The training so far will be lost.")
        : current.status === "queued" ? "It has not started yet." : "What it has done so far is lost.";
      const what = TRAINS.has(current.kind) ? "training" : "this run";
      if (!(await confirmDialog(`Cancel ${what}? ${lost}`, TRAINS.has(current.kind) ? "Keep Training" : "Keep It",
        TRAINS.has(current.kind) ? "Cancel Training" : "Cancel It"))) return;
      cancel.disabled = true;
      try {
        header(await post(`${path}/cancel`));
        watchActivity();
      } catch (error) {
        notice.replaceChildren(problem(`It was not cancelled: ${error.message}.`));
      } finally {
        cancel.disabled = false;
      }
    }, "secondary");
    // Train Again with Changes: the recipe the run ran (its documents' `recipe`, the text of its
    // recipe.yaml) in the recipe editor, which runs it as a `recipe` job. Not on a resumed run,
    // whose recipe resumes from the earlier run's checkpoint.
    const again = h("a", { class: "button back", href: `#/open-recipe?run=${enc(jobId)}`, hidden: true }, "Train Again with Changes");
    // Resume: a stopped (cancelled) or lost run trains on as a new `resume` job (`actuator resume
    // RUN`), which opens; whether the run can resume is that command's to say, and its refusal ends
    // the new job as any refusal does. A run stopped and kept is not offered it: it ended with its
    // receipt, which `actuator resume` refuses (cli/_main.py, _cmd_resume).
    const resume = button("Resume", () => startJob({ kind: "resume", job: jobId, out: null }, resume, notice), "back", { hidden: true });
    actions.append(keep.button, cancel, resume, again);
    let shown = job;
    function header(current) {
      shown = current;
      document.title = `${jobName(current)} - Actuator`;
      const model = modelOf(current);
      status.replaceChildren(...nodes(model ? `${model} · ` : null, statusView(current, null,
        current.status === "running" ? trainingProgress(current) : ""),
      h("span", { class: "power-only quiet" }, ` · ${current.kind}, ${exitMeaning(current)}${
        current.exit_code === null || current.exit_code === undefined ? "" : ` (exit ${current.exit_code})`}`)));
      keep.show(current);
      cancel.hidden = current.status === "finished";
      cancel.textContent = TRAINS.has(current.kind) && current.status === "running" ? "Cancel Training" : "Cancel";
      resume.hidden = !(TRAINS.has(current.kind) && current.status === "finished" && (current.cancelled || current.lost) && current.started_at);
      if (current.status === "finished" && (current.kind === "train" || current.kind === "recipe")) {
        documentsOf(current).then((docs) => { again.hidden = typeof docs.recipe !== "string"; }, () => {}); // the tabs say why it was not read
      }
    }
    async function tick() {
      let current;
      try {
        current = await api(path);
      } catch (error) {
        if (id !== screen) return;
        notice.replaceChildren(problem(`This run could not be read: ${error.message}.`));
        poll(tick, id);
        return;
      }
      if (id !== screen) return;
      notice.replaceChildren();
      header(current);
      await body.update(current);
      if (id === screen && current.status !== "finished") poll(tick, id);
    }
    activity.redraw = () => {
      if (shown.status !== "running") return;
      header(shown);
      if (body.redraw) body.redraw();
    };
    header(job);
    tick();
  }, (error) => {
    if (id !== screen) return;
    main.replaceChildren(h("h1", {}, error.status === 404 ? "No such run" : "Run"),
      problem(error.status === 404 ? `There is no run ${jobId} here.` : `This run could not be read: ${error.message}.`),
      h("p", {}, h("a", { href: "#/runs" }, "All runs")));
  });
}

// Stop and keep (POST /v0/jobs/{id}/stop: `actuator stop <report>`): the run looks for the request
// every second and ends training when the step under way then ends, saves its model and is judged
// as a finished run is. Shown while a train or recipe job runs
// and has not been asked yet, unless its run trains on the mlx engine (`trains_to_end`), which
// cannot stop early; Cancel, beside it, keeps nothing.
function stopAndKeep(path, onJob, notice) {
  const control = button("Stop and Keep", async () => {
    control.disabled = true;
    try {
      onJob(await post(`${path}/stop`));
    } catch (error) {
      notice.replaceChildren(problem(`It was not asked to stop: ${error.message}.`));
    } finally {
      control.disabled = false;
    }
  }, "back", { hidden: true });
  const show = (job) => {
    control.hidden = !(TRAINS.has(job.kind) && job.status === "running" && !job.stop_requested && !job.trains_to_end);
  };
  return { button: control, show };
}

// The run's log (GET /v0/jobs/{id}/log), read on from where it was.
function logReader(path) {
  const lines = [];
  let next = 0;
  return {
    lines,
    async read() {
      const out = await api(`${path}/log?after=${next}`);
      lines.push(...out.lines);
      next = out.next;
      return out.lines;
    },
  };
}
// Rows of a paged route, read on from where it was: the JSON-lines ones (metrics, phases,
// completions) answer them as `rows`, the audit log's (events) as `events` (`key`).
function rowReader(url, key = "rows") {
  const rows = [];
  let next = 0;
  return {
    rows,
    async read() {
      const from = next;
      const out = await api(`${url}?after=${from}`);
      const more = out[key].slice(next - from); // less the rows a read beside this one took meanwhile
      rows.push(...more);
      next = Math.max(next, out.next);
      return more;
    },
  };
}

// Progress: the run's phases in plain words (<run>/phases.jsonl, GET .../phases), the bar, time
// left, loss, speed and memory (<run>/metrics.jsonl, GET .../metrics), and once it ends, how:
// finished, or its refusal record with a button per remedy, or that the reason is not known.
function progressTab(path, job0, id) {
  const log = logReader(path);
  const metrics = metricsOf(job0.id);
  const phases = rowReader(`${path}/phases`);
  const completions = rowReader(`${path}/completions`);
  const phaseList = h("ol", { class: "phases" });
  const figures = h("div");
  const answers = completionsView();
  const more = measurementsView();
  const outcome = h("div", { "aria-live": "polite" });
  // The desktop app keeps the computer awake while a run runs (its power-save blocker).
  const awake = desktop ? quiet("This computer stays awake until it ends; closing a laptop's lid still puts it to sleep.") : null;
  if (awake) awake.hidden = true;
  const element = h("div", { class: "tab" }, phaseList, figures, awake, outcome, more.element, answers.element);
  let card = null;
  machine().then((report) => { card = (report.gpus || [])[0] || null; }, () => {});
  let ended = false;
  let drawn = false;
  function showTraining(running) {
    // The phase it is in: the last phase started that is not done.
    const begun = phases.rows.filter((row) => row.state === "started").map((row) => row.phase);
    const finished = new Set(phases.rows.filter((row) => row.state === "done").map((row) => row.phase));
    const phase = begun.findLast((name) => !finished.has(name)) || null;
    const last = log.lines[log.lines.length - 1];
    figures.replaceChildren(...nodes(progressView(metrics.rows, running, card, phase),
      !metrics.rows.length && !phases.rows.length && running && last ? quiet("The last thing it printed: ", h("code", {}, last)) : null));
    more.update(metrics.rows);
    drawn = true;
  }
  async function update(job) {
    if (ended) return;
    try {
      await log.read();
      if (TRAINS.has(job.kind)) {
        await phases.read();
        answers.add(await completions.read());
        await metrics.read(); // last: what it read is drawn everywhere below, with nothing awaited between
      }
    } catch (error) {
      if (id === screen) outcome.replaceChildren(problem(`Its progress could not be read: ${error.message}.`));
      return;
    }
    renderActivity(); // whichever screen shows now: the rows read are held for all of them
    if (id !== screen) return;
    const running = job.status !== "finished";
    const last = log.lines[log.lines.length - 1];
    if (running) outcome.replaceChildren();
    phaseList.replaceChildren(...phaseItems(phases.rows, running));
    if (awake) awake.hidden = !running;
    if (job.status === "queued") {
      figures.replaceChildren(h("p", {}, "Waiting to start."));
    } else if (TRAINS.has(job.kind)) {
      showTraining(running);
    } else if (running) {
      figures.replaceChildren(h("p", {}, `${RUNNING[job.kind] || "Running"}. `, last ? ["The last thing it printed: ", h("code", {}, last)] : null));
    }
    if (!running) {
      ended = true;
      figures.hidden = !TRAINS.has(job.kind) || !metrics.rows.length;
      outcome.replaceChildren(...nodes(await endOf(job, last, log.lines)));
      if (phases.rows.some((row) => row.phase === "export" && row.state === "done")) {
        const receipt = (await documentsOf(job).catch(() => ({}))).receipt;
        const known = receipt && !doesNotVerify(receipt.integrity_problems);
        if (id === screen && known) phaseList.replaceChildren(...phaseItems(phases.rows, false, (receipt.export || {}).performed === true));
      }
    }
  }
  return { element, update, redraw: () => { if (drawn) showTraining(true); } };
}

// How a finished run ended.
async function endOf(job, last, lines) {
  if (job.cancelled) {
    return h("p", {}, TRAINS.has(job.kind) && job.started_at
      ? "Cancelled, so its model was not saved. Resume trains on from the last checkpoint it saved, if it saved one."
      : "Cancelled. Nothing was kept.");
  }
  if (job.lost) {
    return h("p", { class: "callout tone-open" }, job.started_at
      ? ["It stopped when Actuator closed, before Actuator saw it end.",
        TRAINS.has(job.kind) ? " Resume trains on from the last checkpoint it saved, if it saved one." : null,
        REPORTS.has(job.kind) ? [" ", h("a", { href: `#/runs/${enc(job.id)}/better` }, "See any report it wrote"), "."] : null]
      : "It was still waiting when Actuator closed, so it never ran.");
  }
  if (job.exit_code === 0) {
    if (job.kind === "generate") {
      return [h("p", {}, "Every example was written."),
        h("a", { class: "button", href: `#/new?from=${enc(job.report)}` }, "Train a Model on These Examples")];
    }
    if (job.kind === "export") return exportDone(job, lines);
    if (REPORTS.has(job.kind)) {
      return h("p", {}, "Finished. ", h("a", { href: `#/runs/${enc(job.id)}/better` },
        TRAINS.has(job.kind) ? "See whether it got better" : "See the result"), ".");
    }
    return h("p", {}, "Finished.");
  }
  let docs = null;
  try {
    docs = await documentsOf(job);
  } catch (error) {
    return problem(`How it ended could not be read: ${error.message}.`);
  }
  if (docs.refusal) {
    // A train run's remedies start New Model on its examples with the remedy applied; its
    // examples written by a model, New Model on its model and settings with that panel open.
    const train = job.kind === "train";
    const again = `#/new?run=${enc(job.id)}`;
    const act = train ? (remedy) => { location.hash = `${again}&remedy=${enc(JSON.stringify(remedy))}`; } : null;
    const context = { examples: examplesOf(job), model: modelName(requested(job, "model", "--model")),
      again: train ? again : null, write: train ? () => { location.hash = `${again}&write=1`; } : null };
    return refusalView(docs.refusal, context, act, act ? "Train Again: " : "");
  }
  if (docs.receipt || docs.qualification || docs.search) {
    return h("p", {}, "Finished. ", h("a", { href: `#/runs/${enc(job.id)}/better` },
      TRAINS.has(job.kind) ? "See whether it got better" : "See the result"), ".");
  }
  if (job.kind === "generate") {
    return [unknownReason(job, last), quiet("Its examples are not complete, so they cannot be used to train a model.")];
  }
  return unknownReason(job, last);
}

// A finished export in the page's words: where its files are, and, when it was asked to add the
// model to Ollama, the name to run it by, or that Ollama is not installed so it was not added.
// Whether Ollama is installed is the machine report's `tools.ollama`, the same lookup of the
// `ollama` command export makes before `ollama create` (whose failure fails the export), shown
// once that report answers (it takes seconds); not known, its output, under Details, says which.
// What the export printed is under Details.
function exportDone(job, lines) {
  const name = requested(job, "ollama", "--ollama");
  const ollama = h("div");
  const run = `ollama run ${name}`;
  if (name) {
    machine().then((report) => ollama.replaceChildren(...((report.tools || {}).ollama
      ? [h("p", {}, `Added to Ollama as ${name}.`), h("div", { class: "actions" }, copyButton(run, null, `Copy: ${run}`))]
      : [h("p", {}, `Ollama is not installed on this computer, so it was not added to Ollama. Get it at ` +
        "ollama.com/download, then add your model again.")])), () => {});
  }
  return [h("p", {}, "Saved in ", h("code", {}, job.report), "."), name ? ollama : quiet("LM Studio opens the file it made."),
    h("div", { class: "actions" }, revealButton(job.report, "Show the File")),
    detail("Details", h("pre", { class: "log" }, lines.slice(-12).join("\n") || "(nothing)"))];
}

// A job's request (`request`, the body POST /v0/jobs accepted) for one of its keys; where the
// record's `request` is null or does not hold the key, the value after the job's own `flag` in
// its command.
function requested(job, key, flag) {
  const asked = job.request && typeof job.request === "object" ? job.request[key] : undefined;
  if (asked !== undefined && asked !== null) return String(asked);
  const at = (job.command || []).indexOf(flag);
  return at >= 0 && at + 1 < job.command.length ? String(job.command[at + 1]) : null;
}
// A train job's examples as the person chose them: the file's name, the Hub dataset, or the run's
// own name for them (a paste).
function examplesOf(job) {
  const asked = job.request && typeof job.request === "object" ? job.request : {};
  const file = asked.source_name !== PASTE_NAME && asked.source_name; // a paste's name is the page's own
  return file || (asked.source_path && baseName(asked.source_path)) || asked.source_hub || jobName(job);
}

// <run>/phases.jsonl's rows as the phases a run has passed, in plain words: each done, or the
// one it is in; a download with its bytes. Only the phases it wrote: the page never guesses what
// comes next. `exported`: what the run's receipt says of the export phase, whose rows say only that
// it was done; null where that is not known.
function phaseItems(rows, running, exported = null) {
  const order = [];
  const seen = new Map();
  for (const row of rows) {
    if (!seen.has(row.phase)) {
      order.push(row.phase);
      seen.set(row.phase, { done: false, bytes: null, total: null });
    }
    const state = seen.get(row.phase);
    if (row.state === "done") state.done = true;
    if (isNumber(row.bytes_done)) state.bytes = row.bytes_done;
    if (isNumber(row.bytes_total)) state.total = row.bytes_total;
  }
  return order.map((phase) => {
    const { done, bytes, total } = seen.get(phase);
    let [now, past, none] = STRINGS.phase[phase] || [phase, phase];
    if (phase === "export" && exported !== null) past = exported ? STRINGS.exported : STRINGS.notExported;
    if (done) {
      // A download done with nothing to fetch (`bytes_total` 0: everything was in the cache) says
      // so, not "(0 GB)"; one that fetched says how much.
      if (total === 0 && none) return h("li", { class: "done" }, h("span", { class: "mark" }, "Done"), none);
      return h("li", { class: "done" }, h("span", { class: "mark" }, "Done"), past, isNumber(total) && total > 0 ? ` (${gb(total)})` : null);
    }
    return h("li", { class: running ? "now" : "stopped" }, h("span", { class: "mark" }, running ? "Now" : "Stopped"), now,
      isNumber(bytes) ? [`: ${gb(bytes)}${isNumber(total) ? ` of ${gb(total)}` : ""}`,
        isNumber(total) && total > 0 ? h("progress", { max: String(total), value: String(Math.min(bytes, total)), "aria-label": "Downloaded so far" }) : null] : null);
  });
}

// The answers an RL run wrote while it trained, with their rewards (GET .../completions: the
// run's completions.jsonl, TRL's logged completions): the latest twenty, newest first.
function completionsView() {
  const rows = [];
  const body = h("div");
  const element = h("details", { class: "more detail", open: power(), hidden: true }, h("summary", {}, "Answers it wrote while training"), body);
  const add = (more) => {
    if (!more.length) return;
    rows.push(...more);
    const latest = rows.slice(-20).reverse();
    const keys = [...new Set(latest.flatMap((row) => Object.keys(row)))];
    body.replaceChildren(quiet(`The latest ${latest.length} of ${rows.length}, newest first.`),
      table(keys, latest.map((row) => keys.map((key) => (key in row ? cellText(row[key]) : "")))));
    element.hidden = false;
  };
  return { element, add };
}

// Every other number the trainer logged (each progress row's `extra`, by TRL's own names), each
// at its latest value.
function measurementsView() {
  const body = h("div");
  const element = h("details", { class: "more detail", open: power(), hidden: true }, h("summary", {}, "Every measurement it logged"), body);
  const update = (rows) => {
    const latest = {};
    for (const row of rows) {
      for (const [key, value] of Object.entries(row.extra || {})) if (isNumber(value)) latest[key] = value;
    }
    const keys = Object.keys(latest).sort();
    element.hidden = !keys.length;
    body.replaceChildren(table(["Measurement", "Latest value"], keys.map((key) => [key, short(latest[key])])));
  };
  return { element, update };
}

// The progress rows' keys: `step`, `max_steps`, `loss`, `eta_s`, `tokens_per_second`,
// `memory_gib`, `eval_loss` and more, each null when the event lacks it, so each figure is the
// latest row that has it. `card` is the machine report's first graphics card, whose memory the
// run's peak is shown against. Before the first row, while the training phase has begun
// (`phase`, the one the phase list shows as now), what the command line prints then; in an
// earlier phase the phase list alone says where the run is.
function progressView(rows, running, card, phase = null) {
  if (!rows.length) return running && phase === "train" ? [h("p", {}, "Loading the model and taking the first steps.")] : [];
  const latest = (key) => latestOf(rows, key);
  const [step, max, eta] = [latest("step"), latest("max_steps"), latest("eta_s")];
  const [loss, speed, memory] = [latest("loss"), latest("tokens_per_second"), latest("memory_gib")];
  const counted = isNumber(step) && isNumber(max) && max > 0;
  const left = running && isNumber(eta) && eta > 0 && !(counted && step >= max) ? `, ${timeLeft(eta)}` : "";
  return [
    h("p", { class: "lead" }, counted ? `Training: step ${step.toLocaleString()} of ${max.toLocaleString()}${left}`
      : isNumber(step) ? `Training: step ${step.toLocaleString()}${left}` : "Training"),
    counted ? h("progress", { max: String(max), value: String(Math.min(step, max)), "aria-label": "Training progress" }) : null,
    h("dl", { class: "facts" },
      isNumber(loss) ? fact("Loss, lower is better", short(loss)) : null,
      isNumber(speed) ? fact("Speed", `${Math.round(speed).toLocaleString()} tokens a second`) : null,
      isNumber(memory) ? fact("Memory", `${gib(memory)}${card && isNumber(card.memory_gib) ? ` of ${gib(card.memory_gib)}` : ""}`) : null),
    lossChart(rows, max),
  ];
}

// The loss by step as inline SVG (no chart library): the training loss, and the loss on the
// development examples where the run evaluates them.
const SERIES = [["loss", "Training loss", "series-1"], ["eval_loss", "Loss on your development examples", "series-2"]];
function lossChart(rows, maxSteps) {
  const series = SERIES.map(([key, label, tone]) => ({ label, tone,
    points: rows.filter((row) => isNumber(row.step) && isNumber(row[key])).map((row) => [row.step, row[key]]) }))
    .filter((s) => s.points.length);
  if (!series.length) return null;
  const [width, height, left, right, top, bottom] = [480, 180, 48, 12, 10, 26];
  const values = series.flatMap((s) => s.points.map(([, value]) => value));
  let [low, high] = [Math.min(...values), Math.max(...values)];
  if (high === low) [low, high] = [low - 0.5, high + 0.5];
  const last = Math.max(isNumber(maxSteps) ? maxSteps : 0, ...series.flatMap((s) => s.points.map(([step]) => step)), 1);
  const x = (step) => left + (step / last) * (width - left - right);
  const y = (value) => top + ((high - value) / (high - low)) * (height - top - bottom);
  const first = series[0].points[0];
  const end = series[0].points.at(-1);
  const chart = svg("svg", { viewBox: `0 0 ${width} ${height}`, class: "chart", role: "img",
    "aria-label": `${series[0].label} by step: ${short(first[1])} at step ${first[0]}, ${short(end[1])} at step ${end[0]}.` },
  [high, low].map((value) => [
    svg("line", { x1: left, x2: width - right, y1: y(value), y2: y(value), class: "grid" }),
    svg("text", { x: left - 6, y: y(value), class: "tick", "text-anchor": "end", "dominant-baseline": "middle" }, short(value)),
  ]),
  svg("text", { x: left, y: height - 6, class: "tick" }, "step 0"),
  svg("text", { x: width - right, y: height - 6, class: "tick", "text-anchor": "end" }, `step ${last}`),
  series.map((s) => {
    const [endStep, endValue] = s.points.at(-1);
    return [
      svg("polyline", { points: s.points.map(([step, value]) => `${x(step)},${y(value)}`).join(" "), class: `line ${s.tone}` }),
      svg("circle", { cx: x(endStep), cy: y(endValue), r: 4, class: `dot ${s.tone}` }),
    ];
  }));
  return h("figure", { class: "chart-figure" }, chart, series.length > 1
    ? h("ul", { class: "legend" }, series.map((s) => h("li", {}, h("span", { class: `key ${s.tone}`, "aria-hidden": "true" }), s.label)))
    : h("figcaption", { class: "quiet" }, series[0].label));
}

// Is it better?: the held-out check's outcome word (the brief's heldout.outcome, `actuator
// explain --json`), explain's plain sentences, the receipt's counts and a few examples answered
// by both models side by side, the numbers behind it, and the whole report. For a workflow or a
// search, its result document.
function betterTab(path, job0, id) {
  const element = h("div", { class: "tab" }, quiet("The result appears when the run ends."));
  let shown = false;
  async function update(job) {
    if (job.status !== "finished" || shown) return;
    shown = true;
    element.replaceChildren(quiet("Reading the report..."));
    let docs;
    let explained = null;
    try {
      docs = await documentsOf(job);
    } catch (error) {
      if (id === screen) element.replaceChildren(problem(`The report could not be read: ${error.message}.`));
      return;
    }
    try {
      if (reportsIn(docs).length) explained = await explainOf(job);
    } catch (error) {
      explained = { document: null, lines: [], error: error.message };
    }
    if (id !== screen) return;
    element.replaceChildren(...nodes(betterView(job, docs, explained)));
  }
  return { element, update };
}

// The report documents a run wrote: what `actuator explain` accounts for (it reads the same three
// files), so a run with none is not asked for an account, and says why in one sentence.
const reportsIn = (docs) => [docs.receipt, docs.qualification, docs.search].filter(Boolean);
const noReport = (job) => (!job.started_at ? "It never ran, so it wrote no report."
  : job.lost ? "No report was found; Actuator did not see it finish."
  : job.exit_code === 0 ? "No report was found in its folder."
  : "It ended before it wrote its report.");
function betterView(job, docs, explained) {
  const present = reportsIn(docs);
  if (!present.length) {
    return [h("p", {}, noReport(job)),
    docs.refusal ? h("p", {}, h("a", { href: `#/runs/${enc(job.id)}/progress` }, "See why it stopped"), ".") : null];
  }
  const receipt = docs.receipt;
  const held = receipt && receipt.heldout;
  const brief = explained && explained.document;
  const outcome = job.outcome || (brief && brief.heldout && brief.heldout.outcome) || null;
  const unverified = receipt && doesNotVerify(receipt.integrity_problems);
  const exported = receipt && receipt.export && receipt.export.performed === true;
  // What the check held back, in the core's word (audit/narrate.py _unit: its measure
  // `task_reward` is a container task set's).
  const block = held || (brief && brief.heldout) || null;
  const unit = block && block.metric === "task_reward" ? "tasks" : "examples";
  const [worded, tone] = outcome ? STRINGS.outcome[outcome] || [outcome, "open"] : [null, null];
  const headline = worded && worded.replace("{unit}", unit);
  const sentences = (brief && brief.plain) || [];
  const usable = receipt && exported && receipt.export.path && !unverified;
  // A model the check held back and the run kept: exported only on the person's word, under Use it.
  const kept = heldBack(receipt);
  return [
    unverified ? h("div", { class: "refusal", role: "alert" }, h("h2", {}, "This report's files changed after it was written"),
      h("p", {}, "So what it says cannot be trusted."), h("ul", { class: "power-only" }, receipt.integrity_problems.map((item) => h("li", {}, item)))) : null,
    headline && !unverified ? h("div", { class: `verdict tone-${tone}` }, h("p", { class: "verdict-word" }, headline),
      (outcome === "worse" || kept) && !exported ? h("p", {}, "It was not exported.",
        kept ? [" Its model is kept: you can still export it under ", h("a", { href: `#/runs/${enc(job.id)}/use` }, "Use it"), "."] : null) : null) : null,
    h("div", { class: "plain" }, sentences.map((sentence) => h("p", {}, sentence))),
    held ? countsBar(held) : null,
    held ? heldoutDetail(held, unverified, unit) : null,
    usable && job.kind !== "workflow" && job.kind !== "search"
      ? h("p", {}, h("a", { class: "button back", href: `#/chat?artifact=${enc(receipt.export.path)}&compare=1` }, "Ask Both Models Your Own Question")) : null,
    // The receipt's own words (its gate, what it measured, what intervened) are the power view's:
    // at depth 0 the plain sentences say it, and the fold opens by itself only when there are none.
    receipt ? h("details", { class: "more detail", open: power() || !sentences.length }, h("summary", {}, "The whole report"),
      h("div", { id: "report" }, renderDocument(receipt)))
      : h("div", { id: "report" }, present.map(renderDocument)),
    explained && explained.error ? quiet(`The plain account could not be read: ${explained.error}.`) : null,
  ];
}

// The receipt's heldout counts as one bar: better, the same, worse, each with its word and number.
function countsBar(held) {
  const parts = [["better", held.better, "good"], ["same", held.ties, "open"], ["worse", held.worse, "bad"]]
    .filter(([, n]) => isNumber(n));
  const total = parts.reduce((sum, [, n]) => sum + n, 0);
  if (!total) return null;
  let at = 0;
  const bar = svg("svg", { viewBox: `0 0 ${total} 1`, preserveAspectRatio: "none", class: "counts-bar", "aria-hidden": "true" },
    parts.map(([, n, tone]) => {
      const rect = svg("rect", { x: at, y: 0, width: n, height: 1, class: `fill-${tone}` });
      at += n;
      return rect;
    }));
  return h("figure", { class: "counts" }, bar,
    h("figcaption", {}, parts.map(([word, n, tone]) => h("span", { class: `count tone-${tone}` }, h("strong", {}, short(n)), ` ${word}`))));
}

// The receipt's `heldout` block (audit/receipt.py): a few of the held-back examples answered by
// both models side by side, and the numbers behind it under a fold. `delta` is the receipt's "net
// share better" (better minus worse over the examples compared); `interval` is that share's range
// at the block's own `confidence`; `unscored` counts the examples that could not be scored, left
// out of `n` and of every count. The sentence that says what it means is explain's, above.
function heldoutDetail(held, unverified, unit) {
  const examples = held.examples || [];
  const interval = Array.isArray(held.interval) ? held.interval.map(short).join(" to ") : short(held.interval);
  const level = isNumber(held.confidence) ? `${short(100 * held.confidence)}% interval` : "Interval";
  const unscored = isNumber(held.unscored) && held.unscored > 0 ? held.unscored : 0;
  return [
    unscored ? quiet(unscored === 1 ? "1 example could not be scored and was left out." : `${unscored} examples could not be scored and were left out.`) : null,
    examples.length ? [h("h3", {}, "Side by side"), sideBySide(examples[0]),
      examples.length > 1 ? h("details", { class: "more" }, h("summary", {}, `${examples.length - 1} more`), examples.slice(1).map(sideBySide)) : null] : null,
    h("details", { class: "more detail", open: power() }, h("summary", {}, "The numbers behind it"),
      h("dl", { class: "facts" },
        fact(`${unit[0].toUpperCase()}${unit.slice(1)} you held back`, short(held.n)),
        fact("Your model did better on", short(held.better)),
        fact("It did worse on", short(held.worse)),
        fact("No difference on", short(held.ties)),
        fact("Verdict", recordedWord(held.verdict, unverified)),
        fact("Measured by", short(held.metric)),
        fact(`Net share of ${unit} better`, short(held.delta)),
        fact(`${level} of that share`, interval),
        fact("p-value", short(held.p_value)))),
  ];
}

function sideBySide(example) {
  return h("div", { class: "side-by-side" },
    h("p", {}, h("strong", {}, "Asked: "), cellText(example.prompt, 800)),
    h("div", { class: "sides" }, [
      ["In your examples", example.reference],
      ["The original model", example.original],
      ["Your model", example.trained],
    ].map(([label, answer]) => h("div", { class: "side" }, h("h4", {}, label), h("p", {}, cellText(answer, 1500))))));
}

// The receipt's `export` (audit/receipt.py) says whether model files were written and where;
// chat and export run on exactly that path. A record that does not verify offers neither.
function usableModel(receipt) {
  if (!receipt) return { why: "This run wrote no report, so there is no model to use." };
  const exported = receipt.export || {};
  if (doesNotVerify(receipt.integrity_problems)) return { why: "This report's files changed after it was written, so its model is not offered." };
  if (exported.performed !== true || !exported.path) return { why: "This run kept no model files, so there is nothing to use." };
  return { path: exported.path };
}

// The model a blocked run kept: its receipt says the export was blocked (`export.blocked`) and
// none was made, and `export.kept` is the identity of the weights the final measurement scored,
// which the run keeps; its `path` is the folder `actuator export --export-anyway` exports from.
// Never `export.path`, which every reader takes to mean exported. Null for any other run, for a
// blocked run that kept nothing, and for a record that does not verify.
function heldBack(receipt) {
  if (!receipt || doesNotVerify(receipt.integrity_problems)) return null;
  const exported = receipt.export || {};
  const kept = exported.kept && typeof exported.kept === "object" ? exported.kept : {};
  return exported.blocked === true && exported.performed !== true && typeof kept.path === "string" && kept.path ? kept.path : null;
}

// Try it: chat with this run's model (POST /v0/chat).
function tryTab(path, job0, id) {
  const element = h("div", { class: "tab" }, quiet("Your model can be tried when the run ends."));
  let shown = false;
  async function update(job) {
    if (job.status !== "finished" || shown) return;
    shown = true;
    try {
      const { path: artifact, why } = usableModel((await documentsOf(job)).receipt);
      if (id === screen) element.replaceChildren(artifact ? chatSection(artifact).element : h("p", {}, why));
    } catch (error) {
      if (id === screen) element.replaceChildren(problem(`The report could not be read: ${error.message}.`));
    }
  }
  return { element, update };
}

// Use it: the run's model as a file for Ollama and LM Studio (an `export` job). A model the check
// held back is not exported unless the person says so: Export It Anyway opens the same export,
// sent with `export_anyway` (`actuator export --export-anyway`): the automatic switch, held back
// by default and the person's to turn on once they know why.
function useTab(path, job0, id) {
  const element = h("div", { class: "tab" }, quiet("Your model can be saved for other apps when the run ends."));
  let shown = false;
  async function update(job) {
    if (job.status !== "finished" || shown) return;
    shown = true;
    try {
      const { receipt } = await documentsOf(job);
      const { path: artifact, why } = usableModel(receipt);
      const kept = artifact ? null : heldBack(receipt);
      if (id !== screen) return;
      if (artifact) element.replaceChildren(exportPanel(artifact, job, id));
      else if (kept) {
        const anyway = button("Export It Anyway", () => panel.replaceChildren(exportPanel(kept, job, id, true)));
        const panel = h("div", {}, h("div", { class: "actions" }, anyway));
        element.replaceChildren(h("p", { class: "callout tone-open" }, "It did not pass the check, so Actuator held it back and did not " +
          "export it. Its model is kept, so you can still export it."), panel);
      } else element.replaceChildren(h("p", {}, why));
    } catch (error) {
      if (id === screen) element.replaceChildren(problem(`The report could not be read: ${error.message}.`));
    }
  }
  return { element, update };
}

// Details: the command, what it printed, the decision records, the full account, the raw
// documents, and where everything is. Only a run that trains into its own folder records its
// decisions there, and only a kind that writes a report has an account.
function detailsTab(path, job0, id) {
  const [trains, reports] = [TRAINS.has(job0.kind), REPORTS.has(job0.kind)];
  const log = logReader(path);
  const events = rowReader(`${path}/events`, "events");
  const facts = h("dl", { class: "facts" });
  const command = h("pre", { class: "command", tabindex: "0" });
  const printed = h("pre", { class: "log", tabindex: "0", "aria-label": "Everything it printed" });
  const records = h("ol", { class: "events", tabindex: "0", "aria-label": "Decision records", hidden: true });
  const recordsNote = quiet("No decision records yet.");
  const explainBox = h("div", {}, quiet("Available when the run ends."));
  const raw = h("div");
  const trouble = h("div", { "aria-live": "polite" });
  const element = h("div", { class: "tab" }, trouble, facts,
    h("h2", {}, "Command"), command, copyButton(() => command.textContent, command, "Copy the Command"),
    h("h2", {}, "What it printed"), printed,
    trains ? [h("h2", {}, "Decision records"), recordsNote, records] : null,
    reports ? [h("h2", {}, "The full account"), explainBox] : null, raw);
  let finishedRead = false;
  async function update(job) {
    if (finishedRead) return;
    facts.replaceChildren(...[
      fact("Status", statusView(job)),
      fact("Created", when(job.created_at)),
      fact("Started", job.status === "finished" && !job.started_at ? "never" : when(job.started_at)),
      fact("Finished", job.status === "finished" && !job.finished_at ? "unknown; Actuator did not see it end" : when(job.finished_at)),
      fact("Its folder", [h("code", {}, job.report), " ", revealButton(job.report, "Show the Folder")]),
      fact("What it ran on", h("code", {}, job.source)),
      fact("Kind", job.kind),
      fact("Exit", `${exitMeaning(job)}${job.exit_code === null || job.exit_code === undefined ? "" : ` (exit ${job.exit_code})`}`),
      fact("Id", h("code", {}, job.id)),
    ].flat());
    command.textContent = shellLine(job.command);
    try {
      const lines = await log.read();
      if (lines.length) {
        printed.append(`${lines.join("\n")}\n`);
        printed.scrollTop = printed.scrollHeight;
      }
      if (trains) records.append(...(await events.read()).map((record) => h("li", {}, eventLine(record))));
      trouble.replaceChildren(); // an earlier read's failure, now read
    } catch (error) {
      if (id === screen) trouble.replaceChildren(problem(`Its output could not be read: ${error.message}.`));
      return;
    }
    if (id !== screen) return;
    records.hidden = !events.rows.length;
    recordsNote.hidden = Boolean(events.rows.length);
    if (job.status !== "finished") return;
    finishedRead = true;
    if (!log.lines.length) printed.textContent = "It printed nothing.";
    if (!events.rows.length) recordsNote.textContent = "This run recorded no decisions.";
    recordsNote.append(" In a terminal: ", h("code", {}, `actuator watch ${job.report}`));
    let docs = null;
    try {
      docs = await documentsOf(job);
      if (id !== screen) return;
      raw.replaceChildren(...Object.entries(docs).filter(([, doc]) => doc).map(([key, doc]) =>
        // The recipe is text (its recipe.yaml as written); the others are JSON.
        [h("h3", {}, `The ${key} document`), h("pre", { class: "raw" }, typeof doc === "string" ? doc : JSON.stringify(doc, null, 2))]).flat());
    } catch (error) {
      if (id === screen) raw.replaceChildren(problem(`Its documents could not be read: ${error.message}.`));
    }
    if (!reports || id !== screen) return;
    if (docs && !reportsIn(docs).length) {
      explainBox.replaceChildren(h("p", {}, noReport(job)));
      return;
    }
    try { // its documents unread, the account is still asked for: it says what is wrong with them
      const out = await explainOf(job);
      if (id !== screen) return;
      explainBox.replaceChildren(out.lines.length ? h("pre", { class: "explain", tabindex: "0" }, out.lines.join("\n")) : quiet("It printed no account."),
        quiet(`actuator explain exited with code ${out.exit_code}.`));
    } catch (error) {
      if (id === screen) explainBox.replaceChildren(problem(`The account could not be read: ${error.message}.`));
    }
  }
  return { element, update };
}

// One line per audit record, from the record's own fields; nothing is interpreted.
function eventLine(record) {
  const step = record.step ?? record.step_decided;
  return [step === undefined || step === null ? null : `step ${step}`, record.type, record.kind,
    record.controller && record.controller.id, record.mode, record.cause]
    .filter((part) => part !== undefined && part !== null && part !== "").join("  ");
}

// ---------------------------------------------------------------- Chat

// The image types a chat turn offers: the ones the OpenAI chat format, whose image part the turn
// sends, takes (PNG, JPEG, WEBP and GIF).
const CHAT_IMAGES = "image/png,image/jpeg,image/webp,image/gif";

// A file's bytes as a data: URL (FileReader's readAsDataURL), the form an image part carries.
function dataUrl(chosen) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(chosen);
  });
}

// POST /v0/chat: one turn per request; the conversation lives in the page and is sent whole each
// time, after the instructions, when given, as a system turn the chat template applies. Creativity
// and the longest answer are the turn's `temperature` and `max_tokens` (`actuator chat
// --temperature T --max-tokens N`), sent only when set, so an empty box keeps the model's own
// (its generation settings; compared with the original, the most likely answer). Thinking is the
// turn's `thinking` (`--thinking`, `--no-thinking`), offered where GET /v0/chat says the model's
// chat format reads it (`thinking.offered`), starting from the run's own setting
// (`thinking.trained`; null: the chat format's own, shown as neither on nor off) and sent only
// once switched. The server keeps the model loaded between turns and refuses a turn while a run is
// queued or running (its refusal is shown as given). GET /v0/chat says whether the model reads
// images; only then is an image offered, sent with a turn as an image part before the words.
// Compare with the original sends the turn with `compare: true` (`actuator chat ARTIFACT
// --compare`): the answer also carries `original_reply`, the starting model's answer, shown beside
// your model's. Each model keeps its own side of the conversation, as that command does: yours is
// `messages`, the original's `original_messages`. A turn sent without compare joins both sides
// with your model's answer, so the original's side, once compared, starts from that conversation.
// A turn with an image is not compared (the server refuses it: that command shows a model a
// picture only from a file), so while the conversation holds an image, or the turn being written
// carries one, the switch is off and says why; a new conversation (the control beside Send, or
// another model) starts with it.
// `extra`: what the screen around it adds to its one Customize ({what, element}, `what` named in
// its summary); `compare`: the switch starts on. Built with no model, it shows only that Customize.
// Returns {element, talkTo}: `talkTo` gives it a model, or another.
function chatSection(artifact, extra = null, compare = false) {
  const turns = []; // your model's side
  const theirs = []; // the original's side
  const both = h("input", { type: "checkbox", id: "chat-compare", checked: compare });
  const noCompare = quiet("Comparing with the original works only in a conversation without images.");
  noCompare.hidden = true;
  let wanted = compare; // the switch as the person set it
  let holdsImage = false; // a turn of this conversation carried an image
  const syncCompare = () => {
    const off = holdsImage || Boolean(image.files[0]);
    both.disabled = off;
    both.checked = !off && wanted;
    noCompare.hidden = !off;
  };
  both.addEventListener("change", () => { wanted = both.checked; });
  const conversation = h("ol", { class: "chat", "aria-live": "polite" });
  const text = h("textarea", { id: "chat-text", rows: "3", required: true });
  const image = h("input", { type: "file", id: "chat-image", accept: CHAT_IMAGES });
  image.addEventListener("change", () => syncCompare());
  const imageField = field("chat-image", "An image (optional)", image, "Your model reads images. The image goes with this message.");
  imageField.hidden = true;
  const instructions = h("textarea", { id: "chat-system", rows: "2" });
  const creativity = h("input", { type: "number", id: "chat-temperature", min: "0", step: "any", autocomplete: "off", placeholder: "The model's own" });
  const longest = h("input", { type: "number", id: "chat-max-tokens", min: "1", step: "1", autocomplete: "off", placeholder: "The model's own" });
  const thinking = h("input", { type: "checkbox", id: "chat-thinking" });
  let thinkingSet = null; // the switch as the person set it; null: never switched
  thinking.addEventListener("change", () => { thinkingSet = thinking.checked; });
  const thinkingHint = h("span", { class: "choice-hint" });
  const thinkingField = h("label", { class: "choice", hidden: true }, thinking, h("span", { class: "choice-title" }, "Thinking"),
    thinkingHint, h("code", { class: "key power-only" }, "--thinking"));
  const settings = () => ({
    ...(creativity.value.trim() !== "" && { temperature: Number(creativity.value) }),
    ...(longest.value.trim() !== "" && { max_tokens: Number(longest.value) }),
    ...(thinkingSet !== null && { thinking: thinkingSet }),
  });
  const send = h("button", { type: "submit", class: "primary" }, "Send");
  const failure = h("div", { "aria-live": "assertive" });
  // A new conversation with the same model and settings: the turns, what is shown and the picture
  // go, the message being written and everything chosen stay. Not while an answer is awaited (the
  // server answers one turn at a time, so the new conversation would wait for it anyway).
  const clear = () => {
    turns.length = theirs.length = 0;
    holdsImage = false;
    image.value = "";
    conversation.replaceChildren();
    failure.replaceChildren();
    syncCompare();
  };
  const fresh = button(STRINGS.newConversation, () => {
    clear();
    text.focus(); // the emptied list is not announced; the message's field is
  }, "back");
  const turn = (who, words, picture) => h("li", { class: who === "You" ? "mine" : "theirs" }, h("strong", {}, who), " ", words,
    picture ? h("img", { class: "chat-image", src: picture.url, alt: picture.name }) : null);
  const pair = (original, yours) => h("li", { class: "pair" }, h("div", { class: "sides two" },
    [["The original model", original], ["Your model", yours]].map(([label, words]) =>
      h("div", { class: "side" }, h("h4", {}, label), h("p", {}, words)))));
  const switchLabel = h("label", { class: "check" }, both, " Compare with the original");
  const messageField = field("chat-text", "Your message", text, "The first answer takes longer while your model loads.");
  const actions = h("div", { class: "actions" }, send, fresh);
  const needsModel = [switchLabel, conversation, messageField, actions];
  for (const part of needsModel) part.hidden = !artifact;
  const form = h("form", { class: "job-form chat-form", novalidate: true }, messageField, imageField, actions, failure,
    customize([extra && extra.what, "instructions for the model, thinking, creativity, longest answer"].filter(Boolean).join(", "),
      field("chat-system", "Instructions for the model", instructions,
        "Sent before the conversation as its system turn, which the model's chat format applies."),
      thinkingField,
      h("div", { class: "inline-fields" },
        field("chat-temperature", "Creativity", creativity,
          "0 gives the most likely answer every time; above 0 the answers vary, more as it rises. Empty: the model's own, " +
          "or the most likely answer when compared with the original, so the two differ only by the model.", "--temperature"),
        field("chat-max-tokens", "Longest answer, in tokens", longest,
          "A token is a word or a piece of one. Empty: the model's own.", "--max-tokens")),
      extra && extra.element));
  // A model, or another: its conversation starts again as a new one does, and what is its own is
  // read again (GET /v0/chat): whether it reads images, and Thinking as it was trained. Only the
  // answer to the latest choice is applied (one number per choice), as with the same model twice.
  let choices = 0;
  function talkTo(next) {
    artifact = next;
    const choice = ++choices;
    clear();
    for (const part of needsModel) part.hidden = false;
    imageField.hidden = thinkingField.hidden = true;
    thinkingSet = null;
    thinking.checked = thinking.indeterminate = false;
    api(`/chat?artifact=${enc(next)}`).then(({ images, thinking: think }) => {
      if (choice !== choices) return; // a model was chosen again meanwhile
      imageField.hidden = !images;
      if (!think || !think.offered) return;
      // From the run's own setting; where the run recorded none, the chat format's own, which the
      // page does not know, so the switch shows neither until it is switched.
      if (think.trained === true || think.trained === false) thinking.checked = think.trained;
      else thinking.indeterminate = true;
      thinkingHint.textContent = "Lets the model reason before it answers. " + (think.trained === true || think.trained === false
        ? `It starts as your model trained: ${think.trained ? "on" : "off"}.` : "It starts as the model's chat format sets it.");
      thinkingField.hidden = false;
    }, (error) => { if (choice === choices) failure.replaceChildren(problem(`Whether your model reads images or thinks could not be checked: ${error.message}.`)); });
  }
  if (artifact) talkTo(artifact);
  text.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { // Enter sends; Shift+Enter is a new line
      event.preventDefault();
      form.requestSubmit();
    }
  });
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (send.disabled || !text.value.trim()) return; // Enter asks past a disabled Send
    for (const control of [creativity, longest]) { // a value it cannot send is said, never dropped
      if (!control.checkValidity()) {
        control.closest("details").open = true;
        control.reportValidity();
        return;
      }
    }
    failure.replaceChildren();
    send.disabled = fresh.disabled = true;
    send.textContent = "Waiting for its answer...";
    // The sent words leave the field for the conversation, so what is typed meanwhile is the next
    // message; a turn that fails gives them back, ahead of it.
    const words = text.value;
    const chosen = imageField.hidden ? null : image.files[0];
    let mine = null;
    text.value = "";
    try {
      const picture = chosen ? { url: await dataUrl(chosen), name: chosen.name } : null;
      const message = picture
        ? { role: "user", content: [{ type: "image_url", image_url: { url: picture.url } }, { type: "text", text: words }] }
        : { role: "user", content: words };
      mine = turn("You", words, picture);
      conversation.append(mine);
      const system = instructions.value.trim() ? [{ role: "system", content: instructions.value.trim() }] : [];
      const compared = both.checked;
      const out = await post("/chat", { artifact, messages: [...system, ...turns, message], ...settings(),
        ...(compared && { compare: true, original_messages: [...system, ...theirs, message] }) });
      if (!conversation.contains(mine)) return; // its conversation was left for another model
      const original = typeof out.original_reply === "string" ? out.original_reply : null;
      const reply = original !== null ? pair(original, out.message.content) : turn("Your model", out.message.content);
      turns.push(message, out.message);
      theirs.push(message, original !== null ? { role: "assistant", content: original } : out.message);
      conversation.append(reply);
      if (image.files[0] === chosen) image.value = ""; // not one chosen since
      holdsImage = holdsImage || Boolean(picture);
      syncCompare();
    } catch (error) {
      if (mine && !conversation.contains(mine)) return; // its conversation was left for another model
      const running = activity.active;
      if (mine) mine.remove();
      text.value = [words, text.value].filter((part) => part.trim()).join("\n");
      failure.replaceChildren(...nodes(problem(`No answer: ${error.message}`),
        running ? h("p", {}, h("a", { href: `#/runs/${enc(running.id)}/progress` }, "Show the run")) : null));
    } finally {
      send.disabled = fresh.disabled = false;
      send.textContent = "Send";
    }
  });
  return { element: h("div", { class: "chat-section" }, switchLabel, noCompare, conversation, form), talkTo };
}

// Chat: a model this computer trained (a finished run whose report kept its model files and
// verifies), or, under Customize, any model folder. Model names the one the conversation goes to:
// a folder chosen joins its list, as New Model adds a run's examples to its sources.
function chatScreen(main, params, id) {
  document.title = "Chat - Actuator";
  const picker = h("select", { id: "chat-model" });
  const model = field("chat-model", "Model", picker);
  model.hidden = true; // until it names one
  const folder = h("input", { type: "text", id: "chat-folder", form: "chat-folder-form", autocomplete: "off", spellcheck: "false" });
  const status = h("div", {}, quiet("Finding the models trained here..."));
  // One chat for the screen; a model chosen (in Model, by Another model folder, or the list's first)
  // is its model. Another model folder is in its Customize, which is inside the chat's form: its
  // field and button belong to a form of their own, so Enter in it opens the folder and never sends.
  const folderForm = h("form", { id: "chat-folder-form" });
  folderForm.addEventListener("submit", (event) => {
    event.preventDefault();
    if (folder.value.trim()) open(folder.value.trim());
  });
  const chat = chatSection(null, { what: "another model folder", element: h("div", {}, field("chat-folder", "Another model folder", folder,
    "Any folder a model was saved to (a run's model, or any save_pretrained folder)."),
  button("Chat with It", null, "back", { type: "submit", form: "chat-folder-form" })) }, params.get("compare") === "1");
  const open = (artifact) => {
    if (![...picker.options].some((entry) => entry.value === artifact)) picker.append(option(artifact, artifact));
    picker.value = artifact;
    model.hidden = false;
    chat.talkTo(artifact);
  };
  picker.addEventListener("change", () => open(picker.value));
  main.replaceChildren(h("h1", {}, "Chat"), h("div", { "aria-live": "polite" }, status, model), chat.element, folderForm);
  trainedModels().then((models) => {
    if (id !== screen) return;
    const asked = picker.value; // a folder chosen while the list was read stays chosen, listed by its run if it is one
    const trained = new Set(models.map(({ path }) => path));
    picker.replaceChildren(...models.map(({ job, path }) => option(path, `${jobName(job)}${modelOf(job) ? ` (from ${modelOf(job)})` : ""}`)),
      ...[...picker.options].filter((entry) => !trained.has(entry.value)));
    picker.value = asked;
    status.replaceChildren(...nodes(!models.length && [h("p", {}, "No model has been trained here yet."),
      h("a", { class: "button", href: "#/new" }, "Make Your First Model")]));
    const wanted = params.get("artifact");
    if (!asked && models.length) open(wanted && models.some(({ path }) => path === wanted) ? wanted : models[0].path);
  }, (error) => {
    if (id === screen) status.replaceChildren(problem(`The trained models could not be listed: ${error.message}.`));
  });
}

// The finished train and recipe runs whose report kept model files that verify, newest first,
// each with its report.
async function trainedModels() {
  const { jobs } = await api("/jobs");
  const finished = jobs.filter((job) => TRAINS.has(job.kind) && job.status === "finished" && !job.lost && !job.cancelled);
  const read = await Promise.all(finished.map((job) => documentsOf(job).then((docs) => ({ job, docs }), () => null)));
  return read.filter(Boolean).map(({ job, docs }) => ({ job, receipt: docs.receipt, ...usableModel(docs.receipt) }))
    .filter((entry) => entry.path);
}

// ---------------------------------------------------------------- Use it (export)

// The types most people choose; the rest come in llama.cpp's order.
const GGUF_FIRST = ["q4_k_m", "q5_k_m", "q8_0", "f16"];

// An `export` job, `actuator export <artifact> --gguf --quant <types> [--ollama <name>]`: GGUF
// files, the format Ollama and LM Studio load, then `ollama create` when Ollama is installed.
// Small is export's own default type (GET /v0/export/types `default`), Full size f16; more types,
// the importance matrix and a converter of the user's own are under Customize. The name is checked
// by `actuator export` before it converts. The latest export of this model is followed here.
// `anyway`: a model the check held back, exported on the person's word (`export_anyway`).
function exportPanel(artifact, run, id, anyway = false) {
  const name = h("input", { type: "text", id: "ollama-name", value: `actuator-${run.id.slice(0, 8).toLowerCase()}`, required: true, autocomplete: "off", spellcheck: "false" });
  const sizes = h("div", {}, quiet("Loading the sizes..."));
  const extra = h("div");
  const boxes = new Map();
  let small = null;
  api("/export/types").then(({ default: chosen, gguf }) => {
    small = chosen;
    const note = (type) => (gguf.find((entry) => entry.type === type) || {}).label || "";
    const hint = (said, type) => [said, h("span", { class: "power-only" }, `: ${type}, ${note(type)}`)];
    sizes.replaceChildren(
      choice("size", chosen, "Small", hint("Actuator's default", chosen), true),
      choice("size", "f16", "Full size", hint("not made smaller", "f16"), false));
    for (const { type } of gguf) boxes.set(type, h("input", { type: "checkbox" }));
    const label = ({ type, label: words }) => h("label", { class: "choice" }, boxes.get(type),
      h("span", { class: "choice-title" }, type), h("span", { class: "choice-hint" }, words));
    const first = GGUF_FIRST.map((type) => gguf.find((entry) => entry.type === type)).filter(Boolean);
    extra.replaceChildren(...first.map(label), h("details", { class: "more" },
      h("summary", {}, "Every type llama.cpp makes"), gguf.filter((entry) => !GGUF_FIRST.includes(entry.type)).map(label)));
  }, (error) => sizes.replaceChildren(problem(`The sizes could not be loaded: ${error.message}. Export still makes its default size.`)));
  const imatrix = h("input", { type: "checkbox" });
  const converter = h("input", { type: "text", id: "converter", autocomplete: "off", spellcheck: "false" });
  const add = button("Add to Ollama", () => send(true));
  const save = button("Save the File for Other Apps", () => send(false), "back");
  const ollamaNote = h("div");
  const failure = h("div", { "aria-live": "assertive" });
  const latest = h("div", { "aria-live": "polite" });
  // Whether Ollama is on this computer: the machine report's `tools.ollama`, where export looks.
  machine().then((report) => {
    if ((report.tools || {}).ollama) return;
    ollamaNote.replaceChildren(quiet("Ollama is not installed on this computer. Get it at ollama.com/download, " +
      "then add your model; or save the file, which LM Studio opens."));
    add.className = "back";
    save.className = "primary";
  }, () => {});
  function types() {
    const size = sizes.querySelector("input[name=size]:checked")?.value || small;
    const more = [...boxes].filter(([, box]) => box.checked).map(([type]) => type);
    return [...new Set([size, ...more].filter(Boolean))];
  }
  function send(toOllama) {
    if (toOllama && !name.reportValidity()) return;
    const chosen = types();
    startExport({ kind: "export", artifact, ...(chosen.length && { quant: chosen.join(",") }), ...(imatrix.checked && { imatrix: true }),
      ...(toOllama && name.value.trim() && { ollama: name.value.trim() }),
      ...(converter.value.trim() && { converter: converter.value.trim() }), ...(anyway && { export_anyway: true }), out: null });
  }
  async function startExport(body) {
    failure.replaceChildren();
    add.disabled = save.disabled = true;
    try {
      const job = await post("/jobs", body);
      watchActivity();
      follow(job);
    } catch (error) {
      failure.replaceChildren(problem(error.status === 400 ? "It could not start:" : "It could not be started:"), h("p", { class: "reason" }, error.message));
    } finally {
      add.disabled = save.disabled = false;
    }
  }
  // An export job of this model: what it is doing, then how it ended.
  let following = null;
  function follow(job) {
    following = job.id;
    const log = logReader(`/jobs/${enc(job.id)}`);
    const step = async () => {
      if (id !== screen || following !== job.id) return;
      let current;
      try {
        current = await api(`/jobs/${enc(job.id)}`);
        await log.read();
      } catch (error) {
        latest.replaceChildren(problem(`The export could not be read: ${error.message}.`));
        return;
      }
      if (id !== screen || following !== job.id) return;
      const last = log.lines[log.lines.length - 1];
      if (current.status !== "finished") {
        // The export's own lines (the quantizer's type names and such) are the power view's.
        latest.replaceChildren(h("p", {}, current.status === "queued" ? "Waiting to start." : "Making the file. ",
          last ? h("span", { class: "power-only" }, "The last thing it printed: ", h("code", {}, last)) : null),
        h("p", {}, h("a", { href: `#/runs/${enc(job.id)}/progress` }, "Follow the export")));
        setTimeout(step, POLL_MS);
        return;
      }
      latest.replaceChildren(h("h3", {}, "The latest export"), ...nodes(await endOf(current, last, log.lines)));
    };
    step();
  }
  api("/jobs").then(({ jobs }) => {
    const same = (source) => source === artifact || (!artifact.startsWith("/") && String(source).endsWith(`/${artifact.replace(/^\.\//, "")}`));
    const earlier = jobs.find((job) => job.kind === "export" && same(job.source));
    if (earlier && id === screen && following === null) follow(earlier);
  }, () => {});
  return h("div", { class: "export" },
    h("h2", {}, "Use your model in other apps"),
    field("ollama-name", "Name in Ollama", name, "You run it in Ollama by this name.", "--ollama"),
    h("fieldset", {}, h("legend", {}, "Size"), sizes),
    ollamaNote,
    h("div", { class: "actions" }, add, save), failure,
    customize("other sizes, your own converter",
      h("fieldset", {}, h("legend", {}, "More file types"), quiet("Each type is one more file. Smaller types make smaller files and lose more of the " +
        "model's quality; ", h("code", {}, "llama-quantize --help"), " lists every type with llama.cpp's own figures."), extra),
      h("label", { class: "choice" }, imatrix, h("span", { class: "choice-title" }, "Importance matrix"),
        h("span", { class: "choice-hint" }, "Quantize with what your own training examples show matters most, as the smallest types need."),
        h("code", { class: "key power-only" }, "--imatrix")),
      field("converter", "Your own converter", converter, "Empty: the one the installer set up. Otherwise the path of llama.cpp's " +
        "convert_hf_to_gguf.py, or the command that runs it.", "--converter")),
    latest);
}

// ---------------------------------------------------------------- Models

// Models on this computer: the downloaded starting models (GET /v0/cache) with the runs whose
// receipt names each, and the models trained here (the runs whose receipt kept model files).
function modelsScreen(main, id) {
  document.title = "Models - Actuator";
  const free = h("span", { class: "quiet" });
  const starting = h("div", { "aria-live": "polite" }, quiet("Reading what is downloaded..."));
  const yours = h("div", { "aria-live": "polite" }, quiet("Finding the models trained here..."));
  const failure = h("div", { "aria-live": "assertive" });
  main.replaceChildren(
    h("div", { class: "heading-row" }, h("h1", {}, "Models on this computer"), h("p", {}, free, " ", h("a", { href: "#/settings" }, "Change Folder"))),
    failure, h("h2", {}, "Starting models"), starting, h("h2", {}, "Your models"), yours);
  const trained = trainedModels();
  function render(cache) {
    free.textContent = `${gb(cache.disks.downloads.free_bytes)} free`;
    trained.then((models) => models, () => []).then((models) => {
      if (id !== screen) return;
      const usedBy = (modelId) => models.filter(({ receipt }) => String(receipt.run && receipt.run.model || "").split("@")[0] === modelId).length;
      starting.replaceChildren(cache.models.length ? table(["Model", "Size", "Used by", ""], cache.models.map((entry) => {
        const n = usedBy(entry.id);
        return [entry.id, gb(entry.size_bytes), n ? `${n} model${n === 1 ? "" : "s"} trained here` : "", removeCached(entry, render, failure)];
      })) : h("p", {}, "No model is downloaded yet. The first run downloads the model it starts from."),
      quiet("In ", h("code", {}, cache.cache), "."));
    });
  }
  api("/cache").then((cache) => { if (id === screen) render(cache); },
    (error) => { if (id === screen) starting.replaceChildren(problem(`The downloaded models could not be read: ${error.message}.`)); });
  trained.then((models) => {
    if (id !== screen) return;
    yours.replaceChildren(models.length ? table(["Model", "Started from", ""], models.map(({ job, path }) => [
      h("a", { href: `#/runs/${enc(job.id)}` }, jobName(job)), modelOf(job),
      [h("a", { class: "button back small", href: `#/chat?artifact=${enc(path)}` }, "Chat"), " ",
        revealButton(path, "Show the Folder") || h("code", { class: "quiet" }, path)],
    ])) : h("p", {}, "No model has been trained here yet."));
  }, (error) => { if (id === screen) yours.replaceChildren(problem(`The trained models could not be listed: ${error.message}.`)); });
}

// ---------------------------------------------------------------- Settings

// Settings: nothing here is gated by the power switch. The folders and offline are given to the
// server when it starts (`actuator ui --root DIR`, HF_HOME, HF_HUB_OFFLINE=1): in the desktop app
// they are saved and the server is started again with them (window.actuatorDesktop.relaunch); in
// a browser, the command that does it.
function settingsScreen(main, id) {
  document.title = "Settings - Actuator";
  const storage = h("div", {}, quiet("Reading the folders..."));
  const offline = h("div");
  const about = h("p", {}, "Reading the version...");
  const restart = h("div", { "aria-live": "assertive" });
  main.replaceChildren(h("h1", {}, "Settings"),
    section("General", h("label", { class: "choice" }, powerToggle("power-settings"), h("span", { class: "choice-title" }, "Show every setting"),
      h("span", { class: "choice-hint" }, "For people who know model training: every Customize opens, and each field shows its recipe key and flag."))),
    section("Storage", storage),
    section("Accounts", hubToken(true)),
    section("Offline", offline),
    section("About", about, h("p", {}, h("a", { class: "button back", href: "#/computer" }, "Check This Computer"))),
    restart);
  async function relaunch(wanted) {
    restart.replaceChildren(quiet("Starting Actuator again with the new setting..."));
    try {
      await desktop.relaunch(wanted);
    } catch (error) {
      restart.replaceChildren(problem(plainBridge(error)));
    }
  }
  function folderRow(label, path, freeBytes, key, hint, command) {
    const input = h("input", { type: "text", id: `folder-${key}`, autocomplete: "off", spellcheck: "false", placeholder: "The usual folder" });
    return h("div", { class: "setting" },
      h("p", {}, h("strong", {}, label), " ", h("code", {}, path), ` (${gb(freeBytes)} free) `, revealButton(path, "Show the Folder")),
      canRelaunch
        ? [field(`folder-${key}`, `Another ${label.toLowerCase()}`, input, hint),
          button("Save and Restart", () => relaunch({ [key]: input.value.trim() || null }), "back")]
        : quiet("To use another, start Actuator from a terminal with ", h("code", {}, command), "."));
  }
  api("/cache").then((cache) => {
    if (id !== screen) return;
    storage.replaceChildren(
      folderRow("Runs folder", cache.disks.jobs.path, cache.disks.jobs.free_bytes, "root",
        "The full path of a folder; empty for the usual one. It applies when no run is running.", "actuator ui --root DIR"),
      folderRow("Models folder", cache.cache, cache.disks.downloads.free_bytes, "hfHome",
        "The full path of a folder for downloaded models (HF_HOME); empty for the usual one.", "HF_HOME=DIR actuator ui"));
  }, (error) => { if (id === screen) storage.replaceChildren(problem(`The folders could not be read: ${error.message}.`)); });
  machine(true).then((report) => {
    if (id !== screen) return;
    const state = (report.hub || {}).offline; // null where huggingface_hub is not installed to ask
    const now = state === true;
    if (canRelaunch) {
      const box = h("input", { type: "checkbox", id: "offline", checked: now });
      box.addEventListener("change", () => relaunch({ offline: box.checked }));
      offline.replaceChildren(h("label", { class: "choice" }, box, h("span", { class: "choice-title" }, "Work offline"),
        h("span", { class: "choice-hint" }, "Use only what is downloaded. Actuator starts again to apply it.")));
    } else {
      offline.replaceChildren(h("p", {}, now ? "Working offline: only what is downloaded is used."
        : state === false ? "Online." : "Whether it works offline is not known: huggingface_hub is not installed."),
        quiet("To work offline, start Actuator from a terminal with ", h("code", {}, "HF_HUB_OFFLINE=1 actuator ui"), "."));
    }
  }, (error) => { if (id === screen) offline.replaceChildren(problem(`Whether Actuator is offline could not be read: ${error.message}.`)); });
  api("/version").then((version) => {
    if (id === screen) about.textContent = `Actuator ${version.actuator}, Job API ${version.api}.`;
  }, (error) => { if (id === screen) about.textContent = `The version could not be read: ${error.message}.`; });
}

// ---------------------------------------------------------------- the power commands

// Open Recipe File, Run Search, Run Workflow: a `recipe`, `search` or `workflow` job on a YAML
// file by its path, or its text pasted (`actuator run FILE`, `actuator search SPEC`, `actuator
// run-workflow FILE`); its report goes in a folder of the server's own unless another is named.
// `#/open-recipe?run=<job id>` is a run's Train Again with Changes: the text of the recipe that run
// ran (GET /v0/jobs/{id}/documents `recipe`), to change and run as a `recipe` job.
const SOURCE_KINDS = {
  recipe: ["Open Recipe File", "Trains a model from a recipe file. Its receipt records what was measured and the gate's verdict.", "actuator run FILE"],
  search: ["Run Search", "Tries several settings of a recipe and records which trial was chosen and how it scored on unseen items.", "actuator search SPEC"],
  workflow: ["Run Workflow", "Runs a workflow's stages, or admits a run that already finished, and records whether the result qualified.", "actuator run-workflow FILE"],
};
function sourceJobScreen(main, kind, params, id) {
  const runId = kind === "recipe" ? params.get("run") : null;
  const [title, what, command] = runId ? ["Train Again with Changes", "", "actuator run FILE"] : SOURCE_KINDS[kind];
  document.title = `${title} - Actuator`;
  const pathInput = h("input", { type: "text", id: "source-path", autocomplete: "off", spellcheck: "false" });
  const chooser = h("input", { type: "file", id: "source-file", accept: ".yaml,.yml" });
  chooser.addEventListener("change", () => {
    const path = pathOf(chooser.files[0]);
    if (path) pathInput.value = path; // else the path is typed
  });
  const textInput = h("textarea", { id: "source-text", rows: "14", spellcheck: "false" });
  const outInput = h("input", { type: "text", id: "out", autocomplete: "off", spellcheck: "false" });
  const pathField = h("div", {}, field("source-path", "File path", pathInput, "The full path to the .yaml file on this computer."),
    canPath ? field("source-file", "Or choose it", chooser) : null);
  const textField = field("source-text", "Its text (YAML)", textInput);
  const start = h("button", { type: "submit", class: "primary" }, runId ? "Start Training" : title);
  const failure = h("div", { "aria-live": "assertive" });
  const note = h("div", { class: "job-form", "aria-live": "polite" });
  const form = h("form", { class: "job-form" },
    h("fieldset", {}, h("legend", {}, "Where is it?"),
      choice("from", "path", "A file on this computer", null, !runId),
      choice("from", "text", "Paste its text", null, Boolean(runId))),
    pathField, textField,
    customize("where its report goes", field("out", "Report folder", outInput,
      "The report goes into a new folder, named after the run, inside this one. Empty: a folder of its own, beside the run.")),
    h("div", { class: "actions" }, start), failure);
  const from = () => form.elements.from.value;
  function sync() {
    pathField.hidden = from() !== "path";
    pathInput.required = from() === "path";
    textField.hidden = from() !== "text";
    textInput.required = from() === "text";
  }
  form.addEventListener("change", sync);
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const body = { kind, out: outInput.value.trim() || null };
    if (from() === "path") body.source_path = pathInput.value.trim();
    else body.source_text = textInput.value;
    startJob(body, start, failure);
  });
  sync();
  main.replaceChildren(h("h1", {}, title), quiet(what, what ? " " : "", "In a terminal: ", h("code", {}, command), "."), note, form);
  if (!runId) return;
  textInput.placeholder = "Reading the recipe...";
  form.inert = true; // as New Model's, while its field is filled; the note, outside it, is announced
  api(`/jobs/${enc(runId)}`).then((job) => documentsOf(job).then((docs) => [job, docs])).finally(() => { form.inert = false; textInput.placeholder = ""; }).then(([job, docs]) => {
    if (id !== screen) return;
    if (typeof docs.recipe !== "string") {
      note.replaceChildren(problem(`${jobName(job)} kept no recipe to train again from.`));
      return;
    }
    textInput.value = docs.recipe;
    note.replaceChildren(h("p", { class: "callout tone-busy" }, `The recipe ${jobName(job)} ran, every value with the reason for it. `,
      "Change what you like, then start training a new model from it."));
  }, (error) => {
    if (id === screen) note.replaceChildren(problem(`That run's recipe could not be read: ${error.message}.`));
  });
}

// ---------------------------------------------------------------- documents

function renderDocument(doc) {
  const render = RENDERERS[doc && doc.schema];
  if (!render) return unsupported(doc);
  try {
    return render(doc);
  } catch (error) {
    return h("section", { class: "document" },
      problem(`This report could not be displayed (${error.message}). Its raw text is below.`),
      h("pre", { class: "raw" }, JSON.stringify(doc, null, 2)));
  }
}

function unsupported(doc) {
  return h("section", { class: "document unsupported" },
    h("p", { class: "callout tone-open" }, `${UNSUPPORTED}.`),
    h("p", {}, "Report type: ", h("code", {}, doc && doc.schema ? String(doc.schema) : "not recorded")),
    h("pre", { class: "raw" }, JSON.stringify(doc, null, 2)));
}

// The one verdict path for every document. The server's readers attach `integrity_problems` (a
// missing key is an empty list); a record with problems does not get its verdict word or tone: the
// problems are listed verbatim and the recorded verdict is shown smaller, unverified.
function verdict(label, word, doc, ...lines) {
  const recorded = word === null || word === undefined ? "not recorded" : String(word);
  const problems = doc.integrity_problems;
  const notVerified = doesNotVerify(problems);
  return h("div", { class: `verdict tone-${notVerified ? "open" : toneOf(word)}` },
    h("h4", {}, label),
    h("p", { class: "verdict-word" }, notVerified ? "record does not verify" : recorded),
    notVerified && [
      h("p", {}, "Checking this record against the files on disk found:"),
      h("ul", {}, problems.map((item) => h("li", {}, item))),
      h("p", {}, "Recorded verdict, unverified: ", h("strong", {}, recorded)),
    ],
    lines.filter(Boolean).map((line) => h("p", {}, line)));
}

// actuator.receipt/v1: audit/receipt.py build_receipt.
function renderReceipt(doc) {
  const gate = doc.ship_gate || {};
  const exportSentence = gate.blocks_export === true ? "It blocks the export."
    : gate.blocks_export === false ? "It does not block the export." : null;
  const preserved = doc.preserved || [];
  return h("section", { class: "document receipt" },
    h("h3", {}, "Run receipt"),
    verdict("The gate", gate.status, doc, exportSentence, gate.reason),
    h("h4", {}, "What was measured"),
    h("div", { class: "measured" },
      preserved.length ? preserved.map((entry) => measuredProperty(entry, doesNotVerify(doc.integrity_problems)))
        : h("p", {}, "This run declared nothing to measure.")),
    h("h4", {}, "What intervened"),
    intervened(doc));
}

function measuredProperty(entry, unverified) {
  // met: true held, false missed, null unmeasurable (audit/receipt.py SetpointOutcome.met).
  const word = entry.met === true ? "held" : entry.met === false ? "missed" : "unmeasurable";
  return h("div", { class: "probe" },
    h("h5", {}, entry.probe),
    h("p", {}, "Outcome: ", recordedWord(word, unverified), `, against the requirement "${entry.declared}".`),
    entry.reason ? h("p", { class: "why" }, entry.reason) : null);
}

function intervened(doc) {
  const contract = doc.contract;
  if (!contract) return h("p", {}, "No controller writes recorded.");
  const rows = doc.interventions || [];
  return h("div", {},
    h("dl", { class: "facts" },
      fact("Decisions recorded", short(contract.decision_records)),
      fact("Changes applied to training", counts(contract.applied_writes)),
      fact("Changes recorded but not applied (shadow)", counts(contract.shadow_writes)),
      fact("Actions taken", counts(contract.verbs_applied))),
    rows.length
      ? h("ul", {}, rows.map((row) => h("li", {},
        `Step ${row.step}: ${row.controller} ${row.verb}, `,
        row.honoured ? "applied" : `withheld (${row.suppressed_by})`,
        `. Reason: ${row.reason || "not recorded"}.`)))
      : h("p", {}, "No controller staged an action during this run."));
}

// The workflow qualification: recipes/workflow.py, in render_workflow_result's order.
function renderQualification(doc) {
  return h("section", { class: "document qualification" },
    h("h3", {}, `Workflow qualification: ${doc.id ?? "unnamed"}`),
    verdict("The workflow's result", doc.status, doc, doc.reason),
    (doc.stages || []).map((entry) => stage(entry, doesNotVerify(doc.integrity_problems))));
}

function stage(entry, unverified) {
  const checks = (entry.runtime || {}).checks || [];
  return h("div", { class: "stage" },
    h("h4", {}, `Stage ${entry.id}`),
    h("p", {}, "Status: ", recordedWord(entry.status, unverified)),
    checks.length ? h("ul", { class: "checks" }, checks.map((check) => h("li", {}, checkLine(check, unverified)))) : null);
}

function checkLine(check, unverified) {
  const label = `${check.metric || check.name || check.kind || "check"}${check.field ? ` (${check.field})` : ""}`;
  const parts = ["value", "loss", "bound", "minimum", "maximum"].filter((key) => key in check).map((key) => `${key} ${short(check[key])}`);
  return [`${label}: `, recordedWord(check.status, unverified), parts.length ? `, ${parts.join(", ")}` : "",
    check.reason ? `. ${check.reason}` : ""];
}

// actuator.search/v1 (search/driver.py). The trials, finalists, budget curve, paired comparison
// and overlap check are in the full account, in render_search's words.
function renderSearch(doc) {
  const chosen = doc.chosen;
  const interval = (chosen && chosen.unseen_ci) || [];
  return h("section", { class: "document search" },
    h("h3", {}, "Search result"),
    verdict("The search's result", doc.status, doc, doc.reason),
    h("h4", {}, "The chosen model"),
    chosen
      ? [h("dl", { class: "facts" },
        fact("Trial", String(chosen.trial)),
        // 95%: search/driver.py calls wilson_interval at its fixed alpha 0.05; the record has no alpha.
        fact("Score on unseen items", `${percent(chosen.unseen_score)}, 95% interval ${percent(interval[0])} to ${percent(interval[1])}`),
        fact("The gate on this run", (chosen.ship_gate || {}).status ?? "not recorded"),
        fact("Seed of the chosen run", String(chosen.seed)))]
      : h("p", {}, "No trial was chosen."));
}

// ---------------------------------------------------------------- start

document.body.classList.toggle("power", power());
// The "..." menu closes as a menu does: on Escape (focus back on it) and on a click outside it.
document.addEventListener("keydown", (event) => {
  const menu = document.querySelector("details.overflow[open]");
  if (event.key === "Escape" && menu) {
    menu.open = false;
    menu.querySelector("summary").focus();
  }
});
document.addEventListener("click", (event) => {
  document.querySelectorAll("details.overflow[open]").forEach((menu) => { if (!menu.contains(event.target)) menu.open = false; });
});
const overflowToggle = document.getElementById("power-toggle");
if (overflowToggle) {
  overflowToggle.classList.add("power-toggle");
  overflowToggle.checked = power();
  overflowToggle.addEventListener("change", () => setPower(overflowToggle.checked));
}
window.addEventListener("hashchange", route);
route();
watchActivity();
