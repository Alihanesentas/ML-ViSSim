// Points on their way from noise to a shape, one frame for every step of the trained network.
import { bytes } from "../core/page.js";
import { Cloud } from "../diffusion/cloud.js";

export default async function noise(host) {
  const { path, reach, ...walk } = await host.data("noise");
  // The bar of the player lies on a large canvas and below a small one.
  const cover = (width) => (width < 560 ? [12, 12] : [40, 88]);
  const cloud = new Cloud(host.canvas(), host.labels(), cover), last = walk.levels.length - 1;
  cloud.setWalk({ ...walk, path: Float32Array.from(new Int16Array(bytes(path).buffer), (v) => (v / 32767) * reach) });
  cloud.setSpace(true);
  return {
    last, pace: 150, whole: true,
    show: (frame) => cloud.setFrame(frame),
    now: (k) => `Step ${k} of ${last}`,
    facts: (k) => [
      [null, "Noise left", `${Math.round(100 * (1 - walk.kept[k]))} %`, ""],
      [null, "Points", String(walk.count), ""],
    ],
    stop: () => cloud.renderer,
  };
}
