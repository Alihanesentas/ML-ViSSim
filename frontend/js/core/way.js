// The way for somebody who starts from nothing. A step more is one more line here.
import { element } from "./format.js";
// The page, the example to open there, the idea behind it, and what to look for.
export const WAY = [
  ["index.html", "How long should a step be?", "Learning means walking downhill", "The height of the ground says how wrong the model is. Three balls look for the lowest place with steps of different length. Which one never gets there?"],
  ["index.html", "Stuck in the wrong valley", "The nearest valley is not always the lowest", "Three balls begin at the same place, and two of them stop too early. Which one gets out, and what does it have that the others lack?"],
  ["race.html", "Ten times too fast", "There are many ways down", "All algorithms walk the same ground, with steps ten times too long. Who leaves the map, and who does not mind?"],
  ["borders.html", "Learned by heart", "Learning is not learning by heart", "Everything is right on the points it has learned. Look at the squares, which it has never seen, and then ask more neighbours."],
  ["network.html", "One neuron is too few", "One neuron draws one line", "Four corners need more than that. Add neurons to the layer and watch the corners come apart."],
  ["lab.html?page=digits", "Windows learn to see", "A network finds out what to look for", "The small windows begin as noise. What do they look for after it has seen some hundred digits?"],
  ["clusters.html", "How many groups?", "There is order without any answers", "Nobody says which points belong together, or how many groups there are. Where does the falling curve bend?"],
  ["maze.html", "Backwards through a maze", "Some things are learned by trying", "The agent knows nothing until it finds the goal by chance. Watch the good news walk back to the start, then build a wall in its way."],
  ["diffusion.html", "Out of noise, a heart", "What takes noise away can make something new", "The network has only learned to see the noise. Watch what is left when it is taken away in small steps, and choose another shape."],
  ["playground.html", "A neural network by hand", "Now one of your own", "Three neurons, written out as a formula. Change the 3 above the ∑, type another formula, or bring your own table."],
];
// After which step the pages of a group are easy to follow. A group without a number gets no hint.
export const AFTER = {
  "Going downhill": 3, "Learning from examples": 4, "Neural networks": 6, "When learning breaks": 6, "Finding order": 7, "Learning by trying": 8,
  "Making something new": 9, "Following in time": 4, "Evolution and swarms": 3, "Your own ideas": 10, "Learning a law of nature": 10,
};

/** The address of a step, counted from 1. */
export const wayTo = (step) => { const [href] = WAY[step - 1]; return `${href}${href.includes("?") ? "&" : "?"}way=${step}`; };
/** The furthest step somebody has opened. A browser may refuse to remember that. */
export const reached = () => { try { return Math.min(Number(localStorage.getItem("way")) || 0, WAY.length); } catch { return 0; } };

const asked = () => Number(new URLSearchParams(location.search).get("way"));
export const onTheWay = () => WAY[asked() - 1] !== undefined;

/** The step below the list of pages, for somebody who came along the way. */
export function showWay(pages) {
  const at = asked(), step = WAY[at - 1];
  if (!step) return;
  try { localStorage.setItem("way", Math.max(at, reached())); } catch { /* Then the gallery begins with the first step. */ }
  const [, example, idea, look] = step, last = at === WAY.length;
  const open = () => {
    const list = document.getElementById("example");
    list.value = [...list.options].find((one) => one.textContent === example).value;
    list.dispatchEvent(new Event("change", { bubbles: true }));
  };
  pages.after(element("section", { class: "way", "aria-label": "Your way through the pages" },
    element("small", {}, `Step ${at} of ${WAY.length}`),
    element("h2", {}, idea),
    element("p", {}, look),
    element("button", { type: "button", onclick: open }, `Open “${example}”`),
    element("p", { class: "steps" }, at > 1 ? element("a", { href: wayTo(at - 1) }, "Back") : "", element("a", { href: "simulations.html#way" }, "All steps"),
      element("a", { class: "next", href: last ? "simulations.html#simulations" : wayTo(at + 1) }, last ? "Go where you like" : "Next step"))));
}
