// What is typed in as text: how it was understood, and the words it can use.
import { ApiError } from "../core/api.js";
import { element } from "../core/format.js";

const WAIT = 200; // milliseconds after the last key

/**
 * Shows below some fields how the backend reads them, while one types.
 * ask: gives the answer of the backend for what the fields say now
 * problem: where to say that it cannot be read, or nothing to say it in the box
 * Returns a function that asks at once.
 */
export function watchReading(fields, box, ask, problem) {
  let waiting, asked = 0;
  const explain = async () => {
    clearTimeout(waiting);
    const mine = ++asked, mark = (bad) => fields.forEach((field) => (bad ? field.setAttribute("aria-invalid", "true") : field.removeAttribute("aria-invalid")));
    try {
      const answer = await ask();
      if (mine !== asked) return;
      showReading(box, answer);
      if (problem) problem.textContent = "";
      mark(false);
    } catch (error) {
      if (!(error instanceof ApiError)) throw error;
      if (mine !== asked) return;
      box.replaceChildren(...(problem ? [] : [element("p", { class: "problem" }, error.message)]));
      if (problem) problem.textContent = error.message;
      mark(true);
    }
  };
  for (const field of fields) field.addEventListener("input", () => { clearTimeout(waiting); waiting = setTimeout(explain, WAIT); });
  return explain;
}

function showReading(box, { lines, words, translated, doubts, does }) {
  const other = (word) => translated.filter(({ to }) => to === word).map(({ from }) => from).join(", ");
  box.replaceChildren(
    element("strong", {}, "Parsed as"),
    ...lines.map((line) => element("code", {}, line)),
    element("dl", {}, ...words.flatMap(({ word, means }) => [element("dt", {}, word), element("dd", {}, other(word) ? `${means} (your ${other(word)})` : means)])),
    ...(does.length ? [element("p", { class: "does", title: "Evaluated with the values chosen here." }, does.join(" "))] : []),
    ...doubts.map((doubt) => element("p", { class: "doubt" }, doubt)),
  );
}

/** Buttons that put a word where the cursor is. A function gets its brackets, with the cursor between them. */
export function wordButtons(words, field) {
  const insert = (word, call) => {
    // Nobody has put the cursor anywhere yet, so the word goes to the end.
    if (field !== document.activeElement && !field.selectionEnd) field.selectionStart = field.selectionEnd = field.value.length;
    const { selectionStart: from, selectionEnd: to, value } = field, chosen = value.slice(from, to);
    const before = /[\w)]$/.test(value.slice(0, from)) ? " " : "";
    field.focus();
    field.setRangeText(`${before}${word}${call ? `(${chosen})` : ""}`, from, to, "end");
    if (call && !chosen) field.selectionStart = field.selectionEnd -= 1;
    field.dispatchEvent(new Event("input"));
  };
  return words.map(({ word, means, call }) => element("button", {
    // Pressing a word must not end the typing, or half a rule would run.
    type: "button", title: means, onpointerdown: (event) => event.preventDefault(), onclick: () => insert(word, call),
  }, call ? `${word}( )` : word));
}
