import { element } from "../core/format.js";
import { onTheme } from "../core/theme.js";
import { Scene } from "../surface/scene.js";

/** The cost over the plane in which the weights have moved most. */
export const training = {
  name: "training", title: "Training", group: "The model", takes: ["training"], time: true, size: [2, 1],
  open(host, desk) {
    const canvas = element("canvas", { class: "whole", "aria-label": "The cost over the plane in which the weights have moved most" }), labels = element("div", { class: "labels", "aria-hidden": "true" });
    host.append(canvas, labels);
    const scene = new Scene(canvas, labels, { names: ["main direction", "second direction", "cost"], bold: 1.4 });
    onTheme(() => scene.recolour());
    let last;
    return {
      show({ training: now, time, playing }) {
        if (now !== last) {
          last = now;
          const { ground, runs, before } = now, walks = ground.whose.map(([old, k]) => (old ? { ...before[k], color: "--map" } : runs[k]));
          scene.setSurface(ground, { places: [], cost: Math.min(...ground.cost.flat()) }, null, true);
          scene.setRuns(ground.ways.map((way, k) => { const { color, cost } = walks[k], none = cost.map(() => 0); return { ...way, color, cost, slope0: none, slope1: none, bare: true }; }));
          desk.say(`${(100 * ground.held[0]).toFixed(0)} % of the way lies in this plane`);
        }
        scene.setTime(time, !playing);
      },
      close() { scene.renderer.dispose(); scene.renderer.forceContextLoss(); },
    };
  },
};
