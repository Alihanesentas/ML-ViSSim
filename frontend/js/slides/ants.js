// An ant colony on 52 places in Berlin: the pheromone on the ways, and the best tour so far.
import { element } from "../core/format.js";
import { LabPlane } from "../lab/plane.js";

export default async function ants(host) {
  const { cities, box, frames } = await host.data("ants"), plane = new LabPlane(host.canvas()), last = frames.length - 1;
  const dots = { kind: "dots", at: cities, color: "ink", size: 0.9 };
  const layers = ({ scent, tour }) => [
    { kind: "lines", paths: scent.map(([a, b]) => [cities[a], cities[b]]), color: 4, width: scent.map(([, , wide]) => wide), alpha: scent.map(([, , , strong]) => strong) },
    { kind: "lines", paths: [tour.map((k) => cities[k])], color: 2, width: 2.2, alpha: 0.95 }, dots,
  ];
  const draw = (k) => plane.draw({ frames: [{ box, layers: [0, 1, 2] }], layers: layers(frames[k]), equal: true, rules: false }, 0);
  let shown = 0;
  // The plane leaves as much room below as the thing with this name is high.
  const { parentElement: stage, offsetHeight: high } = host.player, watcher = new ResizeObserver(() => draw(shown));
  stage.append(element("i", { id: "player", "aria-hidden": "true", style: `height:${high || 44}px;visibility:hidden` }));
  watcher.observe(stage);
  return {
    last, pace: 170, whole: true,
    show: (frame) => draw(shown = frame),
    now: (k) => `${frames[k].tours} tours`,
    facts: (k) => [
      ["--run-3", "Best tour", `+${frames[k].longer}`, "over the shortest known"],
      ["--run-5", "Pheromone", `${frames[k].scent.length} ways`, "above the usual"],
    ],
    stop: () => watcher.disconnect(),
  };
}
