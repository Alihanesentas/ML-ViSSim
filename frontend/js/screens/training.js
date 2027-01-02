import { terms } from "../core/algebra.js";
import { element, short } from "../core/format.js";
import { onTheme } from "../core/theme.js";
import { Scene } from "../surface/scene.js";
import { phone } from "./phone.js";

const touch = matchMedia("(pointer: coarse) and (hover: none)");
const QUALITY = [["Performance", 1], ["Balanced", 1.25], ["Quality", 2]];

const AROUND = 72, REST = 160, FEW = 6;

/** The cost surface with the trajectory. */
export const training = {
  name: "training", title: "Training", group: "Model", about: "The trajectory of the weights on the cost surface.", takes: ["training", "model"], time: true,
  settings: [{ name: "lens", label: "Curvature at this step (Hessian)", usual: false, sign: "M4 8c4 11 12 11 16 0M12 16.2V5M9.5 7.5 12 5l2.5 2.5" }],
  open(host, desk) {
    const canvas = element("canvas", { class: "whole", "aria-label": "The cost surface with the trajectory" }), labels = element("div", { class: "labels", "aria-hidden": "true" });
    const quality = element("select", { class: "render-quality", "aria-label": "Rendering quality", title: "Maximum pixel ratio for the training surface" },
      ...QUALITY.map(([name, ratio]) => element("option", { value: String(ratio), selected: name === "Balanced" }, `${name} · ${ratio}×`)));
    host.append(canvas, labels, quality);
    const scene = new Scene(canvas, labels, { names: ["PC 1", "PC 2", "cost"], bold: 1.7, pixelRatioLimit: () => phone.matches && touch.matches ? Number(quality.value) : 2 });
    quality.addEventListener("change", () => { scene.updatePixelRatio(); scene.draw(); });
    Object.assign(scene, { tidy: true, honest: true });
    // Once somebody has turned the picture, it stays as they have left it.
    let turned = false;
    for (const what of ["pointerdown", "wheel"]) canvas.addEventListener(what, () => { turned = true; }, { passive: true });
    onTheme(() => scene.recolour());
    let last, bent, waiting, asked;

    /** The curvature takes a moment to calculate, so it is asked for where the step stays. */
    function bend({ training: now, model, step }) {
      const key = desk.settings.lens ? step : null;
      if (key === asked?.key && now === asked?.now) return;
      asked = { key, now };
      bent = null;
      scene.setLens(null);
      clearTimeout(waiting);
      if (key === null) return desk.again();
      const mine = asked;
      waiting = setTimeout(async () => {
        const found = await desk.ask("curvature", { at: model.weightsAt(step), directions: now.ground.directions }).catch((error) => { desk.say(error.message); });
        if (!found || asked !== mine) return;
        bent = found;
        scene.setLens(shapeOf(now.ground, step, found.plane));
        desk.again();
      }, REST);
    }

    return {
      scene,
      show(board, { changed }) {
        const { training: now, time, playing } = board;
        if (now !== last) {
          last = now;
          const { ground, runs, before } = now, walks = ground.whose.map(([old, k]) => (old ? { ...before[k], color: "--map" } : runs[k]));
          scene.names = [...(now.names ?? ["PC 1", "PC 2"]), "cost"];
          scene.setSurface(ground, { places: [], cost: Math.min(...ground.cost.flat()) }, null, true);
          scene.setRuns(ground.ways.map((way, k) => { const { color, cost, company } = walks[k], none = cost.map(() => 0); return { ...way, color, cost, company, slope0: none, slope1: none, bare: true }; }));
          scene.fills = phone.matches;
          if (!turned) scene.face();
        }
        // On a phone the surface takes all the room there is, also after the phone has been turned.
        else if (phone.matches && !turned && changed.includes("size")) scene.face();
        scene.setTime(time, !playing);
        bend(board);
        const { values } = bent ?? {}, down = values?.filter((v) => v < 0).length;
        desk.say(values ? (down ? `${down} of ${values.length} eigenvalues negative` : "all eigenvalues positive") : now.ground.held ? `${(100 * now.ground.held[0]).toFixed(0)} % of the trajectory` : "both weights");
      },
      math({ training: now, model, step, table }) {
        const [{ kept, program }] = table ? [{}] : model.at(step);
        const cost = program ? { lead: `Function value, step ${step}`, rows: terms(program, kept({}, 1)), total: { text: "J", value: model.costs[Math.min(step, model.costs.length - 1)] } } : { lead: `Cost, step ${step}`, rows: [], total: { text: "C", value: model.costs[Math.min(step, model.costs.length - 1)] } };
        if (!bent) return [cost];
        const { values, plane } = bent, ends = values.length > 2 * FEW ? [...values.slice(0, FEW).map((v, k) => [k, v]), ...values.slice(-FEW).map((v, k) => [values.length - FEW + k, v])] : values.map((v, k) => [k, v]);
        const least = values.at(-1), size = { text: "lambda1/lambdan", numbers: `${short(values[0], 3)} / ${short(least, 3)}`, value: values[0] / least };
        return [cost,
          { lead: `Eigenvalues of the Hessian, ${values.length} weights${ends.length < values.length ? `, ${FEW} largest and ${FEW} smallest` : ""}`, rows: ends.map(([k, value]) => ({ key: `value ${k}`, text: `lambda${k + 1}`, numbers: "", value })), ...(least > 0 ? { total: { ...size, text: `lambda1/lambda${values.length}` } } : {}) },
          ...(now.names ? [] : [{ lead: "Eigenvalues within the drawn plane", rows: plane.values.map((value, k) => ({ key: `plane ${k}`, text: `mu${k + 1}`, numbers: "", value })) }])];
      },
      close() { clearTimeout(waiting); scene.renderer.dispose(); scene.renderer.forceContextLoss(); },
    };
  },
};

/**
 * The matrix as a shape on the ground. Where it bends up both ways it is an ellipse: on its edge the cost is higher by the same amount
 * everywhere, so it is long where the ground is flat. Where it bends down one way there is no such edge, and only the two directions are drawn.
 */
function shapeOf({ w0, w1, ways: [way] }, step, { values, ways }) {
  const k = Math.min(step, way.w0.length - 1), from = [way.w0[k], way.w1[k]], sizes = values.map((v) => 1 / Math.sqrt(Math.max(Math.abs(v), 1e-300)));
  // As large as fits: the longest direction takes a third of the picture.
  const reach = Math.min(...ways.map(([a, b], i) => 0.33 / (sizes[i] * Math.max(Math.abs(a) / (w0.at(-1) - w0[0]), Math.abs(b) / (w1.at(-1) - w1[0])))));
  const place = (p, q) => [0, 1].map((c) => from[c] + reach * (p * sizes[0] * ways[0][c] + q * sizes[1] * ways[1][c]));
  const axes = [[1, 0], [0, 1]].map(([p, q], i) => ({ color: values[i] < 0 ? "--run-2" : "--ink", points: Array.from({ length: 21 }, (_, n) => place((p * (n - 10)) / 10, (q * (n - 10)) / 10)) }));
  if (values.some((v) => v <= 0)) return axes;
  return [...axes, { color: "--ink", points: Array.from({ length: AROUND + 1 }, (_, n) => place(Math.cos((2 * Math.PI * n) / AROUND), Math.sin((2 * Math.PI * n) / AROUND))) }];
}
