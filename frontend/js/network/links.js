// A neuron of the picture, its line in the equations, and its numbers.
import { element, short } from "../core/format.js";
import { point, ringsOver } from "../core/linked.js";

const MOST = 4;

/** now(): { run, frame, layout } while the network is drawn, or null. names: what the features are called. */
export function linkNeurons({ canvas, now, names }) {
  const tip = element("div", { class: "of-dot", hidden: true });
  canvas.after(tip);
  const centre = ([layer, i]) => { const { layout, run } = now() ?? {}; return layout && i < run.sizes[layer] ? layout.at(layer, i) : null; };
  const find = (x, y) => {
    const { run, layout } = now() ?? {};
    for (let layer = 1; run && layer < run.sizes.length - 1; layer++) for (let i = 0; i < run.sizes[layer]; i++) { const [a, b] = layout.at(layer, i); if (Math.max(Math.abs(x - a), Math.abs(y - b)) <= layout.side / 2) return [layer, i]; }
    return null;
  };
  const see = (x, y) => {
    const found = find(x, y);
    tip.hidden = !found;
    if (!found) return point(null, "picture");
    const [layer, i] = found, { run, frame: { weights } } = now(), before = (k) => (layer === 1 ? names(k) : `neuron ${k + 1}`);
    const into = weights[layer - 1].map((row, k) => [before(k), row[i]]).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])), on = weights[layer][i];
    const row = (name, value) => element("span", {}, element("i", {}, name), ` ${short(value, 3)}`);
    tip.replaceChildren(element("b", {}, `Layer ${layer}, neuron ${i + 1}`), element("span", {}, into.length > MOST ? `Largest of ${into.length} weights into it` : "Weights into it"), ...into.slice(0, MOST).map(([name, value]) => row(name, value)),
      ...(on.length === 1 ? [element("span", {}, "Weight to the output"), row("w", on[0])] : []));
    const [left, top] = centre(found), right = left > canvas.clientWidth - 260;
    Object.assign(tip.style, { left: right ? "auto" : `${left + 34}px`, right: right ? `${canvas.clientWidth - left + 34}px` : "auto", top: `${Math.min(Math.max(top - 20, 4), canvas.clientHeight - 170)}px` });
    point({ part: { layer, neuron: i } }, "picture");
    return undefined;
  };
  canvas.parentElement.addEventListener("pointermove", ({ clientX, clientY, pointerType }) => {
    if (pointerType === "touch") return;
    const box = canvas.getBoundingClientRect();
    see(clientX - box.left, clientY - box.top);
  });
  canvas.parentElement.addEventListener("pointerleave", () => see(-99, -99));
  return ringsOver(canvas, centre, { of: ({ part }) => (part?.neuron === undefined ? [] : [[part.layer, part.neuron]]), size: () => (now()?.layout.side ?? 20) + 8 });
}
