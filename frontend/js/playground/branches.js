import { element as el, short } from "../core/format.js";

// Retain the recipe, never rounded weights as a replacement for optimizer state.
export function branches(anchor, state, request, restore) {
  const rows = el("div"), note = el("p", { class: "hint", role: "status" });
  const button = (label, onclick) => el("button", { type: "button", onclick }, label);
  const saved = [];
  function draw() {
    rows.replaceChildren(...saved.map(({ full, table, costs, label }, i) => {
      const at = full.turn.step;
      return el("div", {}, button(`Replay #${i + 1} · step ${at}`, () => {
        restore({ full, table });
        note.textContent = "Replaying from the start. Edit a weight or training setting to make a sibling.";
      }), el("p", { class: "hint" }, label, " · ", costs.join(" / ")));
    }));
  }
  function pin() {
    const { plan, result, asked, table } = state;
    if (!plan.turn || !asked?.turn || document.body.hasAttribute("aria-busy") ||
        JSON.stringify(request(plan)) !== JSON.stringify(asked)) {
      note.textContent = "Select an earlier step, choose Change from here, edit a weight or algorithm and wait for training.";
      return;
    }
    if (saved.length >= 6) {
      note.textContent = "Six branches saved. Clear to start another comparison.";
      return;
    }
    const { turn, ...base } = asked;
    const key = JSON.stringify([turn.step, base]);
    if (saved.length && saved[0].key !== key) {
      note.textContent = "Different starting run or step. Replay a saved branch or clear the comparison.";
      return;
    }
    const costs = result.runs.map((run, i) => {
      const old = result.before[i];
      if (!old) return null;
      const k = Math.min(old.cost.length, run.cost.length) - 1;
      if (k < turn.step) return null;
      return `${run.name} · fork cost ${short(run.cost[turn.step], 6)} · at ${k} original ${short(old.cost[k], 6)} → branch ${short(run.cost[k], 6)}`;
    });
    if (costs.some(cost => !cost)) {
      note.textContent = "No paired trajectory reaches this step. Try an earlier step.";
      return;
    }
    const label = JSON.stringify({ weights: turn.weights, algorithms: turn.walkers.map(w => [w.algorithm, w.settings]) });
    saved.push({ key, full: structuredClone(plan), table: plan.data.kind === "table" ? structuredClone(table) : null, costs, label });
    draw();
    note.textContent = "Pinned in this tab. Costs use the last shared step of each pair.";
  }
  const panel = el("details", { id: "time-travel" }, el("summary", {}, "Time Travel"),
    el("p", { class: "hint" }, "Use Change from here, edit, then pin. Replay rebuilds training with the original seed. Same optimizer type keeps memory at the fork. Switching type resets it. Random methods may differ."),
    button("Pin branch", pin), button("Clear branches", () => {
      saved.length = 0;
      draw();
      note.textContent = "";
    }), note, rows);
  panel.style.overflowWrap = "anywhere";
  anchor.after(panel);
}
