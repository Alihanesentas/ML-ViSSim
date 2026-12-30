// The layers of a trained network, each as what it makes of the plane of the data.
import { Fold } from "../network/fold.js";

export default async function fold(host) {
  const run = await host.data("fold"), sheet = new Fold(host.canvas(), () => {}, host.labels()), last = run.sizes.length - 2;
  sheet.show(true);
  sheet.set(run, run.frame);
  return {
    last, pace: 1900,
    show(frame) {
      sheet.at = sheet.goal = frame;
      sheet.draw();
    },
    now: (k) => (k ? `Layer ${k} of ${last}` : "Data"),
    facts: () => [
      [null, "Neurons", run.sizes.slice(1, -1).join(" · "), ""],
      [null, "Right on new points", `${(100 * run.right).toFixed(1)} %`, `after ${run.epochs} epochs`],
    ],
    stop: () => sheet.renderer,
  };
}
