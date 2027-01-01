import { element, short } from "../core/format.js";
import { changes, csvOf, look } from "../playground/sheet.js";

const TALL = 26, WIDE = 112, KINDS = { number: "numbers", words: "words", day: "dates", nothing: "empty" };

/** The rows themselves. Those of an own table can be changed here, and the model follows. */
export const table = {
  name: "table", title: "Table", group: "Data", about: "All rows with their values. In your own table every cell can be edited.", takes: ["table", "rows"], follows: ["row", "sheet"],
  acts: [
    { label: "Edit these rows", when: (_, { sheet }) => !sheet, act: (does) => does.ownSheet() },
    { label: "Add a row", when: (_, { sheet }) => sheet, act: (does, _, screen) => { does.changeSheet((one) => changes.addRow(one), "one row more"); screen.end(); } },
    { label: "Add a column", when: (_, { sheet }) => sheet, act: (does) => does.changeSheet((one) => changes.addColumn(one), "one column more") },
    { label: "Export CSV", act: (_does, _settings, screen) => screen.save() },
  ],
  open(host, desk) {
    const head = element("div", { class: "cells-head", role: "row" }), body = element("div", { class: "cells-rows" }), grid = element("div", { class: "cells", role: "grid", tabindex: 0, "aria-label": "The table. The arrow keys move, Enter edits a cell" }, head, body);
    host.append(grid);
    // names: the columns, rows: how many, cell(i, k): the text of one, own: the sheet if it can be changed
    let now, own, view, at = null, writing = null, shape;

    const measure = (board) => {
      const { sheet, table } = board;
      own = sheet?.sheet ?? null;
      if (own) return { names: own.columns.map(({ name }) => name), rows: own.rows.length, cell: (i, k) => own.rows[i][k] };
      const names = Object.keys(table.columns), lists = [...names.map((name) => table.columns[name]), table.y];
      return { names: [...names, "y"], rows: table.y.length, cell: (i, k) => short(lists[k][i], 5) };
    };
    /** Where a row of the sheet stands among those that are learned from, and the way back. */
    const learnedAt = (i) => { if (!own) return i; const k = now.sheet.kept.indexOf(i), at = now.table.places?.indexOf(k) ?? -1; return k < 0 || at < 0 ? null : at; };
    const rowOf = (row) => (!own ? row : now.table.places ? now.sheet.kept[now.table.places[row]] ?? null : null);

    function headOf() {
      head.replaceChildren(element("span", { class: "count" }), ...view.names.map((name, k) => {
        const target = own ? k === own.target : k === view.names.length - 1;
        if (!own) return element("span", { role: "columnheader", class: target ? "target" : "" }, element("b", {}, name));
        const { kind, empty, odd, why } = look(own, k), gaps = empty + odd, column = own.columns[k], use = target ? "target" : !column.use ? "out" : gaps ? column.gaps : "input";
        const title = element("b", { tabindex: 0, title: "Double-click to rename" }, name);
        const rename = () => { const box = element("input", { type: "text", value: name, "aria-label": `Name of ${name}` }); title.replaceWith(box); box.select(); box.addEventListener("change", () => desk.does.changeSheet((one) => changes.rename(one, k, box.value), `${name} is now ${box.value}`)); box.addEventListener("blur", () => { if (box.isConnected) headOf(); }); box.addEventListener("keydown", (event) => { event.stopPropagation(); if (event.key === "Enter" || event.key === "Escape") { if (event.key === "Escape") box.value = name; box.blur(); } }); box.focus(); };
        title.addEventListener("dblclick", rename);
        title.addEventListener("keydown", (event) => { if (event.key === "Enter") { event.preventDefault(); event.stopPropagation(); rename(); } });
        const options = { ...(gaps ? { middle: "Input, gaps: median", drop: "Input, gaps: drop row" } : { input: "Input" }), target: "Target y", out: "Not used" };
        const choice = element("select", { "aria-label": `Use of ${name}`, title: `${KINDS[kind]}${gaps ? `, ${gaps} missing` : ""}${why ? `, ${why}` : ""}`, onchange: ({ target: { value } }) => desk.does.changeSheet((one) => { if (value === "target") { one.columns[one.target].use = true; one.target = k; one.columns[k].use = true; } else { one.columns[k].use = value !== "out"; if (value === "middle" || value === "drop") one.columns[k].gaps = value; if (one.target === k) one.target = one.columns.findLastIndex(({ use }, j) => use && j !== k); } }, `${name}: ${options[value].toLowerCase()}`) }, ...Object.entries(options).map(([value, label]) => element("option", { value, selected: value === use }, label)));
        return element("span", { role: "columnheader", class: `${target ? "target" : ""}${column.use ? "" : " unused"}` }, title, element("button", { type: "button", class: "off", "aria-label": `Delete the column ${name}`, title: "Delete this column", onclick: () => desk.does.changeSheet((one) => changes.dropColumn(one, k), `without the column ${name}`) }, "×"), choice, element("small", {}, gaps ? `${KINDS[kind]}, ${gaps} missing` : KINDS[kind]));
      }));
    }

    function draw() {
      if (!view || !grid.clientHeight || writing) return;
      const from = Math.max(0, Math.floor(grid.scrollTop / TALL) - 3), to = Math.min(view.rows, from + Math.ceil(grid.clientHeight / TALL) + 6), chosen = rowOf(now.row), rows = [];
      for (let i = from; i < to; i++) {
        rows.push(element("div", { class: `cells-row${i === chosen ? " now" : ""}`, role: "row", style: `top:${i * TALL}px`, "data-row": i }, element("span", { class: "count", role: "rowheader" }, i + 1, ...(own ? [element("button", { type: "button", class: "off", tabindex: -1, "aria-label": `Delete row ${i + 1}`, title: "Delete this row", "data-drop": i }, "×")] : [])),
          ...view.names.map((_, k) => { const text = view.cell(i, k); return element("span", { role: "gridcell", "data-column": k, class: `${at && at[0] === i && at[1] === k ? "cursor" : ""}${own && !text ? " missing" : ""}${own && !own.columns[k].use ? " unused" : ""}` }, text); })));
      }
      body.replaceChildren(...rows);
    }

    function go(i, k) {
      at = [Math.min(Math.max(i, 0), view.rows - 1), Math.min(Math.max(k, 0), view.names.length - 1)];
      const top = at[0] * TALL, left = at[1] * WIDE, high = head.offsetHeight;
      if (top < grid.scrollTop) grid.scrollTop = top; else if (top + TALL + high > grid.scrollTop + grid.clientHeight) grid.scrollTop = top + TALL + high - grid.clientHeight;
      if (left < grid.scrollLeft) grid.scrollLeft = left; else if (left + WIDE + 52 > grid.scrollLeft + grid.clientWidth) grid.scrollLeft = left + WIDE + 52 - grid.clientWidth;
      const row = learnedAt(at[0]);
      if (row !== null && row !== now.row) desk.put({ row }); else draw();
    }

    function write(first) {
      if (!own || !at || writing) return;
      const [i, k] = at, node = body.querySelector(`[data-row="${i}"] [data-column="${k}"]`);
      if (!node) return;
      const box = element("input", { type: "text", value: first ?? view.cell(i, k), "aria-label": `${view.names[k]}, row ${i + 1}` });
      let over = false;
      const end = (keep, down = 0, right = 0) => {
        if (over) return;
        over = true;
        writing = null;
        const text = box.value.trim(), other = keep && text !== own.rows[i][k];
        if (other) desk.does.changeSheet((one) => changes.cell(one, i, k, text), `${view.names[k]}, row ${i + 1}: ${text || "empty"}`);
        go(i + down, k + right);
        if (down || right || !keep) grid.focus({ preventScroll: true });
      };
      box.addEventListener("keydown", (event) => { event.stopPropagation(); const act = { Enter: [true, 1], Tab: [true, 0, event.shiftKey ? -1 : 1], Escape: [false] }[event.key]; if (act) { event.preventDefault(); end(...act); } });
      box.addEventListener("blur", () => end(true));
      node.replaceChildren(box);
      writing = box;
      box.focus();
      if (first === undefined) box.select();
    }

    grid.addEventListener("scroll", () => { if (writing) writing.blur(); draw(); });
    body.addEventListener("click", ({ target }) => {
      const drop = target.closest("[data-drop]");
      if (drop) { const i = Number(drop.dataset.drop); return desk.does.changeSheet((one) => changes.dropRow(one, i), `without row ${i + 1}`); }
      const cell = target.closest("[data-row]"), k = target.closest("[data-column]")?.dataset.column ?? 0;
      if (cell && !writing) { go(Number(cell.dataset.row), Number(k)); grid.focus({ preventScroll: true }); }
    });
    body.addEventListener("dblclick", () => write());
    grid.addEventListener("keydown", (event) => {
      if (event.target !== grid || event.metaKey || event.ctrlKey || event.altKey) return;
      const by = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1], PageUp: [-15, 0], PageDown: [15, 0] }[event.key];
      if (by) { event.preventDefault(); event.stopPropagation(); return at ? go(at[0] + by[0], at[1] + by[1]) : go(0, 0); }
      if (!own || !at) return;
      if (event.key === "Enter" || event.key === "F2") { event.preventDefault(); write(); }
      else if (event.key === "Delete" || event.key === "Backspace") { event.preventDefault(); const [i, k] = at; desk.does.changeSheet((one) => changes.cell(one, i, k, ""), `${view.names[k]}, row ${i + 1}: empty`); }
      else if (event.key.length === 1 && event.key !== " ") { event.preventDefault(); event.stopPropagation(); write(event.key); }
    });
    // Cells from a spreadsheet go where one stands. Anywhere else they are a new table.
    grid.addEventListener("paste", (event) => {
      const text = event.clipboardData?.getData("text/plain");
      if (!own || !at || !text || event.target !== grid) return;
      event.preventDefault();
      event.stopPropagation();
      const [i, k] = at, lines = text.replace(/\r?\n$/, "").split(/\r?\n/).map((line) => line.split("\t"));
      desk.does.changeSheet((one) => lines.forEach((cells, down) => { while (one.rows.length <= i + down) one.rows.push(one.columns.map(() => "")); cells.forEach((cell, right) => { if (k + right < one.columns.length) one.rows[i + down][k + right] = cell.trim(); }); }), `${lines.length} × ${lines[0].length} cells pasted`);
    });
    new ResizeObserver(draw).observe(host);

    return {
      show(board, { changed }) {
        const fresh = !now || changed.some((name) => ["table", "sheet"].includes(name));
        now = board;
        if (fresh) {
          view = measure(board);
          body.style.height = `${view.rows * TALL}px`;
          grid.style.setProperty("--columns", view.names.length);
          grid.classList.toggle("own", !!own);
          const said = JSON.stringify([view.names, own?.target, own?.columns]);
          if (said !== shape || own) { shape = said; if (!head.contains(document.activeElement) || document.activeElement.tagName !== "INPUT") headOf(); }
          if (at) at = [Math.min(at[0], view.rows - 1), Math.min(at[1], view.names.length - 1)];
          desk.say(own ? `${view.rows.toLocaleString("en")} rows, ${view.names.length} columns` : `${view.rows.toLocaleString("en")} training rows from a formula`);
        } else if (changed.includes("row") && !grid.matches(":hover, :focus-within")) { const i = rowOf(board.row); if (i !== null) grid.scrollTop = Math.max(0, (i - 4) * TALL); }
        draw();
      },
      end() { go(own.rows.length, 0); grid.focus({ preventScroll: true }); },
      save() {
        const text = own ? csvOf(own) : `${view.names.join(",")}\n${Array.from({ length: view.rows }, (_, i) => [...Object.values(now.table.columns), now.table.y].map((list) => list[i]).join(",")).join("\n")}\n`, url = URL.createObjectURL(new Blob([text], { type: "text/csv" }));
        element("a", { href: url, download: `${(own?.title || "ml-vissim-table").replace(/\.\w+$/, "")}.csv` }).click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      },
    };
  },
};
