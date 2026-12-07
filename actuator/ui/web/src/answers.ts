// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

// The answer check in a run's record (the receipt's `heldout.generation_sanity`): the trained model
// and the original each answer the first held-back questions, and each answer is checked for being
// blank, repeating itself, being unreadable and not stopping. It looks at how an answer is written,
// never at whether it is right. Every screen that speaks of it reads it here, so the headline, the
// sentence, the tiles and each example's tag say the same thing.

export type Problem = "blank" | "repeats" | "unreadable" | "no_stop";

/** Worst first, where two answers' problems tie; also the order an answer's own problems are named by. */
export const PROBLEMS: Problem[] = ["blank", "unreadable", "repeats", "no_stop"];

export interface ProblemCount {
  /** How many of the trained model's answers had it; null where the record does not say. */
  trained: number | null;
  /** How many of the original's; null where it was not checked. */
  original: number | null;
}

export interface AnswerCheck {
  /** How many questions both models answered. */
  n: number;
  /** The record says the check failed: the result is not to be trusted as an improvement. */
  failed: boolean;
  counts: Record<Problem, ProblemCount>;
  /** What the trained model did worse than the original, most first; on a failed check only. */
  failedOn: Problem[];
  /** The trained model's worst problem on each checked answer, in the record's order (the order of
   * its `examples`); null where the answer had none of them. */
  perAnswer: (Problem | null)[];
  /** Every problem of each of the trained model's checked answers, worst first, where the record
   * has one entry per answer; null where it does not (then only the counts are known). */
  answerProblems: Problem[][] | null;
  /** The original's, the same way; null where its answers were not checked. */
  originalProblems: Problem[][] | null;
  /** Whether each answer stopping on its own was recorded (it is not on every computer). */
  stopRecorded: boolean;
}

type Reply = { empty?: unknown; loop?: unknown; garbage?: unknown; eos_stopped?: unknown } | null | undefined;

/** One answer's problems, worst first (the check's own flags, `eval.sanity.inspect_reply`). */
function problemsOf(reply: Reply): Problem[] {
  if (!reply || typeof reply !== "object") return [];
  const found: Problem[] = [];
  if (reply.empty === true) found.push("blank");
  if (reply.garbage === true) found.push("unreadable");
  if (reply.loop === true) found.push("repeats");
  if (reply.eos_stopped === false) found.push("no_stop");
  return found;
}

const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);

/** The answer check of a held-back block, or null when no answer was checked. */
export function readAnswerCheck(held: Record<string, unknown> | null): AnswerCheck | null {
  const s = held?.generation_sanity as Record<string, unknown> | null | undefined;
  const n = num(s?.n_examples);
  if (!s || !n) return null;
  const per = (Array.isArray(s.per_example) ? s.per_example : []) as { base?: Reply; trained?: Reply }[];
  const perAnswer = per.map((p) => problemsOf(p?.trained)[0] ?? null);
  const whole = per.length === n;
  const originalChecked = per.some((p) => p?.base);
  const eosTrained = num(s.eos_rate_trained);
  const eosBase = num(s.eos_rate_base);
  const stopRecorded = eosTrained !== null;
  // Not stopping is counted from each answer where the record has them, else from its rate.
  const noStop = (key: "trained" | "base", rate: number | null): number | null => {
    if (rate === null) return null;
    if (whole && per.every((p) => p?.[key] && typeof p[key]!.eos_stopped === "boolean")) {
      return per.filter((p) => p[key]!.eos_stopped === false).length;
    }
    return Math.round((1 - rate) * n);
  };
  const orig = (key: string): number | null => (originalChecked ? num(s[key]) : null);
  const counts: Record<Problem, ProblemCount> = {
    blank: { trained: num(s.empty_count_trained), original: orig("empty_count_base") },
    repeats: { trained: num(s.loop_count_trained), original: orig("loop_count_base") },
    unreadable: { trained: num(s.garbage_count_trained), original: orig("garbage_count_base") },
    no_stop: { trained: noStop("trained", eosTrained), original: originalChecked ? noStop("base", eosBase) : null },
  };
  const failed = s.passed === false;
  let failedOn: Problem[] = [];
  if (failed) {
    // What it did worse than the original: every rule of the check asks that first. Where the
    // record failed on something it did as often as the original (most of its answers repeating),
    // what it did at all.
    const excess = (p: Problem) => (counts[p].trained ?? 0) - (counts[p].original ?? 0);
    failedOn = PROBLEMS.filter((p) => excess(p) > 0).sort((a, b) => excess(b) - excess(a));
    if (failedOn.length === 0) {
      failedOn = PROBLEMS.filter((p) => (counts[p].trained ?? 0) > 0).sort((a, b) => (counts[b].trained ?? 0) - (counts[a].trained ?? 0));
    }
  }
  return {
    n,
    failed,
    counts,
    failedOn,
    perAnswer,
    answerProblems: whole ? per.map((p) => problemsOf(p?.trained)) : null,
    originalProblems: whole && originalChecked && per.every((p) => p?.base) ? per.map((p) => problemsOf(p?.base)) : null,
    stopRecorded,
  };
}

/** Words for each problem: an answer's tag and a tile's label. */
export const PROBLEM_WORDS: Record<Problem, { tag: string; tile: string }> = {
  blank: { tag: "Blank answer", tile: "Blank" },
  repeats: { tag: "Repeats itself", tile: "Repeating" },
  unreadable: { tag: "Unreadable", tile: "Unreadable" },
  no_stop: { tag: "Did not stop", tile: "Did not stop" },
};

/** What `k` answers that each had `set` (worst first) did, as one phrase: an answer's problems are
 * said together, so an answer that repeated itself until the length limit is one answer. */
function did(set: Problem[], k: number): string {
  const one = k === 1;
  const has = (p: Problem) => set.includes(p);
  const self = one ? "itself" : "themselves";
  if (has("blank")) return one ? "was blank" : "were blank";
  if (has("unreadable")) {
    const was = one ? "was unreadable" : "were unreadable";
    if (has("repeats")) return has("no_stop") ? `${was}, repeating ${self} until the length limit` : `${was} and repeated ${self}`;
    return has("no_stop") ? `${was} and ran on to the length limit` : was;
  }
  if (has("repeats")) return has("no_stop") ? `repeated ${self} until ${one ? "it" : "they"} hit the length limit` : `repeated ${self} over and over`;
  return "ran on to the length limit without stopping";
}

/** One model's answers with a problem, grouped by what each did, worst first: `[set, how many]`,
 * from `sets` (one entry per answer). Only answers with a problem in `only`, where given. */
function grouped(sets: Problem[][], only?: Problem[]): [Problem[], number][] {
  const byKey = new Map<string, [Problem[], number]>();
  for (const set of sets) {
    if (set.length === 0 || (only && !set.some((p) => only.includes(p)))) continue;
    const key = set.join("+");
    const was = byKey.get(key);
    byKey.set(key, [set, (was?.[1] ?? 0) + 1]);
  }
  const rank = (set: Problem[]) => PROBLEMS.indexOf(set[0]) * 10 + set.length;
  return Array.from(byKey.values()).sort((a, b) => rank(a[0]) - rank(b[0]));
}

/** The trained answers with a problem, grouped by what each did (`grouped`). Where the record has
 * no entry per answer, each problem's count as the record tallies it: an answer may then be in two
 * of them, so each count is said out of all the answers (`counted`), never as if they added up. */
function groups(check: AnswerCheck, only?: Problem[]): [Problem[], number][] {
  if (!check.answerProblems) {
    return PROBLEMS.filter((p) => (!only || only.includes(p)) && (check.counts[p].trained ?? 0) > 0).map((p) => [[p], check.counts[p].trained ?? 0]);
  }
  return grouped(check.answerProblems, only);
}

/** "2 repeated themselves", or, where the counts are per problem and may overlap, "2 of the 5
 * repeated themselves". */
function counted(set: Problem[], k: number, n: number, perProblem: boolean): string {
  return `${k}${perProblem ? ` of the ${n}` : ""} ${did(set, k)}`;
}

/** "1 was blank, and 2 repeated themselves over and over": every trained answer with a problem. */
export function problemsSaid(check: AnswerCheck): string {
  return groups(check)
    .map(([set, k]) => counted(set, k, check.n, !check.answerProblems))
    .join(", and ");
}

/** "2 of its 5 test answers were blank, and 1 repeated itself over and over": what it did worse. */
export function failedSentence(check: AnswerCheck): string | null {
  const found = groups(check, check.failedOn);
  if (found.length === 0) return null;
  const [[set, k], ...rest] = found;
  const head = `${k} of its ${check.n} test answers ${did(set, k)}`;
  return rest.length ? `${head}, and ${rest.map(([s, j]) => counted(s, j, check.n, !check.answerProblems)).join(", and ")}` : head;
}

/** "a, b and c", as the server's sentence joins the same parts (`narrate.plain_gate_reason`). */
function joined(parts: string[]): string {
  return parts.length === 1 ? parts[0] : `${parts.slice(0, -1).join(", ")} and ${parts[parts.length - 1]}`;
}

/** A problem none of the original's answers had, in the server's words. */
const NONE_SAID: Record<Problem, string> = {
  blank: "none was blank",
  unreadable: "none was unreadable",
  repeats: "none repeated itself",
  no_stop: "all stopped",
};

/** What the original's answers to the same questions did of `problems` (the trained model's), each
 * answer once, in the words the trained model's are said in: "; of Qwen3-0.6B's answers to the same
 * questions, 5 repeated themselves until they hit the length limit", with "none was blank" (and the
 * like) for a problem none of them had, and "none was like that" where they had none of them.
 * Where the record has no entry per answer, each problem's count out of all the answers. "" where
 * the original's answers were not checked. */
export function originalSaid(check: AnswerCheck, problems: Problem[], original: string): string {
  const scope = problems.filter((p) => check.counts[p].original !== null);
  if (scope.length === 0) return "";
  const lead = `; of ${original}'s answers to the same questions, `;
  const sets = check.originalProblems;
  const found: [Problem[], number][] = sets
    ? grouped(sets, scope)
    : scope.filter((p) => (check.counts[p].original ?? 0) > 0).map((p) => [[p], check.counts[p].original ?? 0]);
  if (found.length === 0) return `${lead}none was like that`;
  const had = new Set(found.flatMap(([set]) => set));
  return `${lead}${joined([
    ...found.map(([set, k]) => counted(set, k, check.n, !sets)),
    ...scope.filter((p) => !had.has(p)).map((p) => NONE_SAID[p]),
  ])}`;
}

/** The ways the check judges an answer (`eval.sanity.check_generation_sanity`): repeating and not
 * stopping together, against the original's answers to the same questions; blank answers and
 * unreadable ones each on their own. */
const WAYS: { name: string; them: string; one: string; of: Problem[] }[] = [
  { name: "Repeating or not stopping", them: "it does", one: "answer that repeated itself or did not stop", of: ["repeats", "no_stop"] },
  { name: "Blank answers", them: "they do", one: "blank answer", of: ["blank"] },
  { name: "Unreadable answers", them: "they do", one: "unreadable answer", of: ["unreadable"] },
];

/** Why the problems a passed check found do not count against the model, in a sentence, for each
 * way the check judges them: no more of its answers did it than the original's; or a difference
 * this small among this few answers, which the check does not count (repeating and not stopping
 * by chance, the exact sign test; one blank answer among more than five). "" where nothing was
 * found or the check failed. */
export function whyNotCounted(check: AnswerCheck): string {
  if (check.failed || !check.answerProblems) return "";
  const n = check.n;
  const mine = check.answerProblems;
  const theirs = check.originalProblems;
  const found = WAYS.map((way) => {
    const hit = (set: Problem[]) => set.some((p) => way.of.includes(p));
    return { way, t: mine.filter(hit).length, b: theirs ? theirs.filter(hit).length : null };
  }).filter((w) => w.t > 0);
  if (found.length === 0) return "";
  const alone = found.length === 1;
  return found
    .map(({ way, t, b }) => {
      // Said of the answers just listed where there is one way, else named.
      if (b !== null && t <= b) {
        return alone
          ? "That is no more often than the original's answers did, so it does not count against it."
          : `${way.name} came no more often than in the original's answers, so ${way.them} not count against it.`;
      }
      if (way.of.includes("repeats")) {
        const lead = alone ? "The original's answers" : `${way.name}: the original's answers`;
        return b === null
          ? `${lead} were not checked to compare against, so ${alone ? "it does" : way.them} not count against it.`
          : `${lead} did that on ${b === 0 ? "none" : b} of the same questions, and a difference this small among ${n} answers can come by chance, so ${alone ? "it does" : way.them} not count against it.`;
      }
      return `${t === 1 ? `One ${way.one}` : `${t} ${way.one}s`} among ${n} ${t === 1 ? "is" : "are"} too few to count against it.`;
    })
    .join(" ");
}
