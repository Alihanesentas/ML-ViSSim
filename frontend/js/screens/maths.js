import { element, short } from "../core/format.js";
import { read } from "../playground/boxes.js";
import { draw } from "../playground/draw.js";
import { belongs } from "../core/linked.js";

// More terms than this are a list nobody reads. The largest stay, and the others are one row until somebody opens it.
const MOST = 11;
// Numbers with more signs than this do not fit into one line of a narrow screen.
const WIDE = 40;
const symbol = (text) => { try { return draw(read(text)[0]); } catch { return element("span", {}, text); } };
const value = (v) => short(v, 4);

/** The equations of whatever screen was touched last, with the numbers of its step. It knows none of them. */
export const maths = {
  name: "maths", title: "Math", group: "Model", about: "The equations of the selected screen with their values. Terms can be switched off.", takes: [], reads: true, follows: ["marked", "chosen"],
  open(host, desk) {
    const list = element("div", { class: "maths" }), opened = new Set();
    host.append(list);
    let nodes = new Map(), shape, told, whose, sums;

    /** The rows of a sum as they are to be seen now, each with the path that leads to it. */
    function* seen(rows, total, path, deep) {
      let shown = rows, rest;
      if (rows.length > MOST + 1 && !opened.has(`${path}…`)) {
        const large = [...rows].sort((a, b) => Math.abs(b.value) - Math.abs(a.value)).slice(0, MOST);
        shown = rows.filter((row) => large.includes(row));
        rest = rows.filter((row) => !large.includes(row));
      }
      const most = Math.max(...rows.map((row) => Math.abs(row.value)), 1e-300);
      for (const row of shown) {
        const key = `${path}/${row.key}`;
        yield { key, row, deep, most, opens: !!row.below };
        if (row.below && opened.has(key)) for (const [k, inner] of row.below().entries()) yield* seen(inner.rows, inner.total, `${key}/${k}`, deep + 1);
      }
      if (rest) yield { key: `${path}…`, row: { text: `${rest.length} more`, words: true, numbers: "", value: rest.reduce((sum, one) => sum + one.value, 0) }, deep, most, opens: true };
      if (total) yield { key: `${path}=`, row: total, deep, most, total: true };
    }

    function build(lines) {
      nodes = new Map();
      list.replaceChildren(...lines.map(({ key, lead, row, deep, opens, total }) => {
        if (lead !== undefined) { const node = element("h3", {}, lead); nodes.set(key, { node }); return node; }
        const name = element(opens ? "button" : "span", { class: "of", ...(opens ? { type: "button", "aria-expanded": String(opened.has(key)) } : {}) }), numbers = element("span", { class: "with" }), bar = element("i"), out = element("b");
        const node = element("div", { class: `term${total ? " total" : ""}${!row.words && (row.factor || row.long || row.text.length > 18) ? " long" : ""}`, style: `--deep:${deep}` }, name, numbers, element("span", { class: "size", "aria-hidden": "true" }, bar), out);
        if (row.switch) node.append(element("button", { type: "button", class: "switch", "aria-pressed": String(row.switch.on), "aria-label": `${row.text} ${row.switch.on ? "on" : "off"}`, title: row.switch.on ? "Remove this term and retrain" : "Restore this term", onclick: () => nodes.get(key).row.switch.turn() }));
        if (row.factor) {
          const box = element("input", { type: "number", class: "factor", min: 0, step: "any", value: row.factor.value, "aria-label": `Weight of ${row.text}`, title: "Weight of this term" });
          box.addEventListener("change", () => { const v = Number(box.value); if (box.value && v > 0) nodes.get(key).row.factor.set(v); else box.value = nodes.get(key).row.factor.value; });
          node.append(box);
        }
        name.append(row.words ? row.text : symbol(row.text));
        if (opens) name.addEventListener("click", () => { if (!opened.delete(key)) opened.add(key); render(); });
        node.addEventListener("pointerenter", ({ pointerType }) => { const { row: now } = nodes.get(key); if (pointerType !== "touch" && now.mark) desk.put({ marked: now.mark }); });
        node.addEventListener("pointerleave", ({ pointerType }) => { if (pointerType !== "touch" && nodes.get(key)?.row.mark) desk.put({ marked: null }); });
        nodes.set(key, { node, numbers, bar, out });
        return node;
      }));
    }

    /** A model whose sum is folded into one term is opened as far as there is only one thing to open. */
    function unfold() {
      const walk = (rows, path) => {
        const folded = rows.filter((row) => row.below);
        if (folded.length !== 1) return;
        const [row] = folded, key = `${path}/${row.key}`, inside = row.below();
        // A penalty adds up every weight there is, and nobody wants to read all of them first.
        if (inside.some((inner) => inner.rows.length > MOST + 1)) return;
        opened.add(key);
        inside.forEach((inner, k) => walk(inner.rows, `${key}/${k}`));
      };
      told?.equations?.forEach(({ rows }, k) => walk(rows, `${k}`));
    }

    function render() {
      const lines = (told?.equations ?? []).flatMap(({ lead, rows, total }, k) => [{ key: `${k}`, lead }, ...seen(rows, total, `${k}`, 0)]);
      // The rows stay while only the numbers change, so nothing jumps under the hand.
      const now = lines.map(({ key, lead, row, opens }) => `${key}|${lead ?? row.text}|${opens}|${opened.has(key)}|${row?.switch?.on}|${row?.factor?.value}`).join("\n");
      if (now !== shape) { shape = now; const { scrollTop } = list, { activeElement } = document, held = [...nodes].find(([, { node }]) => node.contains(activeElement))?.[0]; build(lines); list.scrollTop = scrollTop; nodes.get(held)?.node.querySelector("button")?.focus({ preventScroll: true }); }
      for (const { key, row, most, total } of lines) {
        const at = nodes.get(key);
        at.row = row;
        if (!row) continue;
        const says = [total ? row.numbers ?? "" : row.numbers, value(row.value)];
        if (at.numbers.textContent !== says[0]) {
          at.numbers.textContent = says[0] ?? "";
          // Many numbers take the whole width and as many lines as they need. The value stays beside them.
          at.numbers.style.cssText = row.long && says[0]?.length > WIDE ? "grid-column:1/4;white-space:normal;padding-left:12px" : "";
        }
        if (at.out.textContent !== says[1]) at.out.textContent = says[1];
        const part = total || row.bare ? 0 : row.value / most;
        at.bar.style.cssText = `left:${50 * Math.min(1, 1 + part)}%;width:${50 * Math.abs(part)}%`;
        at.node.classList.toggle("best", !!row.best);
        at.node.classList.toggle("off", row.switch?.on === false);
      }
    }

    /**
     * What is pointed at elsewhere, by the key of a row or by a name that a row needs. A chart and a picture point at a line or a place. From
     * one row to others only the letter leads, as many of them are about the same place.
     */
    function light(marked) {
      const lit = (row) => (marked.key && row.key === marked.key) || (!row.below && row.uses?.has(marked.name ?? marked.symbol)) || (!marked.row && belongs(row.mark, marked));
      for (const { node, row } of nodes.values()) if (row) node.classList.toggle("lit", !!marked && !!lit(row));
    }

    return { show({ marked }, { changed }) {
      if (changed.length !== 1 || changed[0] !== "marked" || !told) {
        told = desk.told();
        const now = `${told?.id} ${told?.equations?.map(({ rows }) => rows.map(({ text }) => text)).join()}`;
        if (told?.id !== whose) { whose = told?.id; opened.clear(); }
        if (now !== sums) { sums = now; unfold(); }
        render();
        desk.say(!told ? "" : told.equations ? `of ${told.title}${told.step === null ? "" : `, ${typeof told.step === "string" ? told.step : `step ${told.step}`}`}` : `${told.title} has no equations`);
      }
      light(marked);
    } };
  },
};
