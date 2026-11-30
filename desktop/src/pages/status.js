// @ts-check
// The app's own page: shows the state the app sends (a heading, a sentence, the installer's
// steps and download line, a failure in the program's own words, what was printed) and offers
// the actions it names. It decides nothing; every action is the app's. Text is only ever
// inserted as text.
"use strict";

/** @type {any} */
const shell = /** @type {any} */ (window).actuatorShell;
const byId = (/** @type {string} */ id) => /** @type {HTMLElement} */ (document.getElementById(id));
const lines = byId("lines");
const details = /** @type {HTMLDetailsElement} */ (byId("details"));
let open = false;

/**
 * @param {{title: string, note: string, steps: string[], download: string, failure: string,
 *   lines: string, open: boolean, actions: {id: string, label: string}[]}} state
 */
function render(state) {
  document.title = state.title ? `${state.title} - Actuator` : "Actuator";
  byId("title").textContent = state.title;
  const note = byId("note");
  note.textContent = state.note;
  note.hidden = !state.note;
  const steps = byId("steps");
  steps.replaceChildren(...state.steps.map((text, index) => {
    const item = document.createElement("li");
    item.textContent = text;
    if (index === state.steps.length - 1 && !state.failure && state.actions.some((a) => a.id === "cancel")) {
      item.className = "now";
    }
    return item;
  }));
  steps.hidden = state.steps.length === 0;
  const download = byId("download");
  download.textContent = state.download;
  download.hidden = !state.download;
  const failure = byId("failure");
  failure.textContent = state.failure;
  failure.hidden = !state.failure;
  byId("actions").replaceChildren(...state.actions.map(({ id, label }, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = label;
    if (index > 0) button.className = "secondary"; // the first is the one to choose
    button.addEventListener("click", () => { shell.act(id); });
    return button;
  }));
  lines.textContent = state.lines;
  details.hidden = !state.lines;
  if (state.open !== open) { // the person's own opening of Details survives each new step
    open = state.open;
    details.open = open;
  }
  lines.scrollTop = lines.scrollHeight;
}

shell.onLines((/** @type {string} */ text) => {
  lines.append(text);
  details.hidden = false;
  lines.scrollTop = lines.scrollHeight;
});
shell.onState(render);
shell.state().then(render);
