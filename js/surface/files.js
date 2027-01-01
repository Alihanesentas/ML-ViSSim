// Reading a table and saving the steps.
import { element } from "../core/format.js";
import { $, lastStep, nameOf, state } from "./state.js";

export function readTable(name, content) {
  const first = content.replace(/^\ufeff/, "").trimStart().split(/\r?\n/, 1)[0];
  const separator = [";", "\t", ","].reduce((a, b) => (first.split(b).length > first.split(a).length ? b : a));
  const cells = first.split(separator).map((cell) => cell.trim().replace(/^"|"$/g, ""));
  const named = cells.some((cell) => cell && Number.isNaN(Number(cell.replace(",", "."))));
  state.table = { name, content };
  // Begin with the first two columns that hold numbers.
  const second = (content.split(/\r?\n/).slice(1).find((line) => line.trim()) ?? "").split(separator);
  const numbers = second.flatMap((cell, i) => (cell.trim() && !Number.isNaN(Number(cell.replace(",", "."))) ? [i] : []));
  const [x = 0, y = 1] = numbers;
  $("columns").hidden = !named;
  for (const [id, position] of [["x-column", x], ["y-column", y]]) {
    $(id).replaceChildren(...(named ? cells.map((cell, i) => element("option", { value: cell, selected: i === position }, cell)) : []));
  }
  $("file-note").textContent = name;
}

export function saveSteps() {
  const names = state.runs.map((run) => nameOf(run.walker)), columns = ["epoch", "w0", "w1", "cost", "excess_cost", "gradient_norm", "slope0", "slope1", "turn"];
  // JavaScript writes as many digits as it takes to read exactly the same number again.
  const quote = (text) => `"${text.replaceAll('"', '""')}"`;
  const lines = [["step", ...names.flatMap((name) => columns.map((c) => quote(`${name} ${c}`)))].join(",")];
  for (let k = 0; k <= lastStep(); k++) lines.push([k, ...state.runs.flatMap((run) => columns.map((c) => run[c][k] ?? ""))].join(","));
  const url = URL.createObjectURL(new Blob([lines.join("\n") + "\n"], { type: "text/csv" }));
  element("a", { href: url, download: "ml-vissim-steps.csv" }).click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
