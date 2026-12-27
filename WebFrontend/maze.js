// The page on which agents learn to cross a maze. Every value and every move is one of the training.
import { ApiError, get, post } from "./api.js";
import { filmButton } from "./film.js";
import { element, short } from "./format.js";
import { EXAMPLES, USUAL } from "./mazeexamples.js";
import { FREE, GOAL, MazeScene, PIT, PRIZE, WALL, WAYS } from "./mazescene.js";
import { plot } from "./plot.js";
import { showPages } from "./pages.js";
import { fill, slider } from "./slider.js";
import { offerTour } from "./tour.js";

const $ = (id) => document.getElementById(id);
const amount = (name, label, low, high, more = {}) => ({ name, label, low, high, ...more });
const whole = { whole: true }, fine = { fine: true };
const CONTROLS = {
  "maze-controls": [
    { name: "kind", label: "Kind", pick: true }, amount("size", "Size", 5, 20, whole), amount("pits", "Pits", 0, 20, whole),
    amount("maze_seed", "Seed of the maze", 0, 99, whole), amount("slip", "Slippery floor", 0, 1),
  ],
  "reward-controls": [amount("goal", "Goal gives", 0, 100, fine), amount("pit", "Pit takes", 0, 100, fine), amount("cost", "Every move takes", 0, 5, fine)],
  "habit-controls": [amount("rate", "Learning rate α", 0.01, 1), amount("discount", "Discount γ", 0, 0.999), amount("guess", "First guess", -20, 20)],
  "explore-controls": [amount("explore", "Random moves at first", 0, 1), amount("explore_end", "Never below", 0, 1), amount("decay", "Left after an episode", 0.9, 1)],
  "training-controls": [amount("episodes", "Episodes", 1, 1000, whole), amount("limit", "Moves at most", 10, 1000, whole), amount("seed", "Seed of the agent", 0, 99, whole)],
};
/** What makes another maze. The changes made by hand belong to the old one. */
const SHAPE = ["kind", "size", "pits", "maze_seed"];
const COLORS = { q: "--run-1", sarsa: "--run-2", expected: "--run-3" };
const ENDS = { [FREE]: "Ran out of moves", [GOAL]: "Reached the goal", [PIT]: "Fell into a pit", [PRIZE]: "Took the small prize" };
const MOVES = ["Up", "Right", "Down", "Left"];
const MEAN = 20;

const state = { plan: structuredClone(USUAL), choices: null, run: null, frame: 0, step: 0, agent: 0, show: "learned", playing: false };
const scene = new MazeScene($("surface"), $("labels"), { onpick: (cell) => change(cell), onhover: (cell) => showPlace(cell) });
scene.nameOf = (cell) => {
  const { cells, reachable } = state.run.maze;
  if (cells[cell] !== FREE) return { [WALL]: "wall", [GOAL]: "goal", [PIT]: "pit", [PRIZE]: "small prize" }[cells[cell]];
  return reachable.includes(cell) ? short(scene.values[cell]) : "out of reach";
};

// ---- Training

let working = false, again = false;
async function train(then) {
  again = true;
  if (then) train.then = then;
  if (working) return;
  working = true;
  document.body.setAttribute("aria-busy", "true");
  try {
    while (again) {
      again = false;
      const plan = structuredClone(state.plan), run = await post("train_agent", plan);
      if (!again) show(run, plan);
    }
    say("");
    for (const id of ["stage", "facts", "record"]) $(id).inert = false;
  } catch (error) {
    if (!(error instanceof ApiError)) throw error;
    say(error.message);
  } finally {
    working = false;
    document.body.removeAttribute("aria-busy");
  }
  if (again) return train();
  const { then: next } = train;
  train.then = null;
  if (state.run) next?.();
}

let quiet;
function say(text, bad = !!text) {
  $("message").textContent = text;
  $("message").classList.toggle("bad", bad);
  clearTimeout(quiet);
  if (text && !bad) quiet = setTimeout(() => say(""), 4000);
}

function show(run, plan) {
  const { maze, agents, truth } = run, top = truth.map((row) => Math.max(...row));
  const label = (rule) => state.choices.rules.find((r) => r.name === rule).label;
  for (const agent of agents) Object.assign(agent, { name: label(agent.rule), color: COLORS[agent.rule], kept: null });
  state.run = { ...run, plan, top };
  state.agent = Math.min(state.agent, agents.length - 1);
  state.run.ranges = rangesOf(state.run);
  $("time").max = agents[0].frames.length - 1;
  scene.setMaze(maze, agents.map((agent) => agent.color));
  drawPlan();
  $("whose").hidden = agents.length < 2;
  $("whose").replaceChildren(...agents.map((agent, k) => element("label", {}, element("input", { type: "radio", name: "whose", value: k, checked: k === state.agent, onchange: () => { state.agent = k; redraw(); } }), element("span", {}, element("i", { class: "dot", style: `--run:var(${agent.color});display:inline-block;width:9px;height:9px;margin-right:6px` }), agent.name))));
  for (const keys of document.querySelectorAll("#record .keys")) keys.replaceChildren(...agents.map((agent) => element("span", { style: `--run:var(${agent.color})` }, element("i"), agent.name)));
  if (agents.some(({ rule }) => rule !== "q")) document.querySelector("#panel-error .keys").append(element("span", {}, "SARSA learns what its own walks bring, random moves included. As long as it moves at random, some error stays."));
  history.replaceState(null, "", `#${encodeURIComponent(JSON.stringify(plan))}`);
  setFrame(agents[0].frames.length - 1);
}

/** One scale for the whole training, so that a height always means the same value. */
function rangesOf({ maze, agents, top }) {
  const values = [0, ...maze.reachable.map((cell) => top[cell]), ...maze.rewards.filter((_, cell) => [GOAL, PRIZE].includes(maze.cells[cell]))], errors = [0];
  for (const agent of agents) {
    agent.frames.forEach(({ places }, k) => {
      // At the start of a walk any place can be new, after that only the one just left.
      for (let step = 0; step < places.length; step++) {
        const table = tableAt(agent, k, step);
        for (const cell of step ? [places[step - 1]] : maze.reachable) {
          const value = Math.max(...table[cell]);
          values.push(value);
          errors.push(Math.abs(value - top[cell]));
        }
      }
    });
  }
  return { values: extent(values), error: extent(errors) };
}

const extent = (list) => list.reduce(([low, high], value) => [Math.min(low, value), Math.max(high, value)], [Infinity, -Infinity]);

// ---- One moment of the training: `step` moves of the walk in one of the episodes shown

const walkLength = (k) => Math.max(...state.run.agents.map(({ frames }) => frames[k].actions.length));

/** Go to an episode, by default to its end. */
function setFrame(k, step = Infinity) {
  if (!state.run) return;
  state.frame = Math.min(Math.max(k, 0), state.run.agents[0].frames.length - 1);
  state.step = Math.min(Math.max(step, 0), walkLength(state.frame));
  update();
}

/** One move further or back, into the next episode if this one is over. */
function move(by) {
  const last = state.run.agents[0].frames.length - 1;
  if (by > 0 && state.step === walkLength(state.frame)) return state.frame < last && setFrame(state.frame + 1, 1);
  if (by < 0 && state.step === 0) return state.frame > 0 && setFrame(state.frame - 1, walkLength(state.frame - 1) - 1);
  setFrame(state.frame, state.step + by);
}

/** The table of an agent after so many moves: every move changed one number of it. */
function tableAt(agent, k, step) {
  const { table, places, actions, values } = agent.frames[k];
  let { kept } = agent;
  if (kept?.k !== k || kept.step > step) kept = agent.kept = { k, step: 0, table: table.map((row) => [...row]) };
  for (; kept.step < Math.min(step, actions.length); kept.step++) kept.table[places[kept.step]][actions[kept.step]] = values[kept.step];
  return kept.table;
}

/** The best moves of a place. When all are equally good there is nothing to show. */
function bestOf(row) {
  const most = Math.max(...row), ways = [0, 1, 2, 3].filter((way) => row[way] === most);
  return ways.length === 4 ? [] : ways;
}

/** From 0 to 1: how many of the four moves have changed its mind, and only half of it for a tie. */
const sureness = (row, guess) => ((0.15 + 0.85 * (row.filter((value) => value !== guess).length / 4)) * (bestOf(row).length > 1 ? 0.5 : 1));

/** The way the best moves make from the start, until it ends, repeats itself or is not known. */
function routeOf(table, { cells, columns, rows, start }) {
  const route = [start], met = new Set(route);
  for (let cell = start; cells[cell] === FREE;) {
    const [way] = bestOf(table[cell]);
    if (way === undefined) return { route, end: "unknown" };
    const row = Math.floor(cell / columns) + WAYS[way][0], column = (cell % columns) + WAYS[way][1], next = row * columns + column;
    if (row < 0 || column < 0 || row >= rows || column >= columns || cells[next] === WALL || met.has(next)) return { route, end: "circle" };
    cell = next;
    met.add(cell);
    route.push(cell);
  }
  return { route, end: cells[route.at(-1)] };
}

function update() {
  const { run, frame, step, show } = state, { maze, agents, truth, top, ranges } = run;
  const tables = agents.map((agent) => tableAt(agent, frame, step)), table = tables[state.agent];
  const values = table.map((row, cell) => ({ learned: Math.max(...row), true: top[cell], error: Math.abs(Math.max(...row) - top[cell]) })[show]);
  const ways = tables.map((own) => routeOf(own, maze));
  state.now = { table, ways };
  scene.leader = state.agent;
  const range = show === "error" ? ranges.error : ranges.values;
  const sure = table.map((row) => (show === "true" ? 1 : sureness(row, run.plan.guess)));
  scene.show(values, range, (show === "true" ? truth : table).map(bestOf), sure, agents.map((agent, k) => ({ places: agent.frames[frame].places.slice(0, step + 1), route: ways[k].route })));
  [$("lowest").textContent, $("highest").textContent] = range.map((value) => short(value, 3));
  document.querySelector("#depth-scale b").style.background = scene.gradient();
  $("scale-name").textContent = show === "error" ? "error" : "value";
  const { frames } = agents[0], { episode } = frames[frame], length = walkLength(frame);
  $("time").value = frame;
  $("time").setAttribute("aria-valuetext", `Episode ${episode}, move ${step} of ${length}`);
  fill($("time"));
  $("now").textContent = `Episode ${episode} · ${step} of ${length}`;
  showFacts();
  if (scene.pointed !== null) showPlace(scene.pointed);
  if (state.drawn !== `${frame}`) drawCharts(episode);
  state.drawn = `${frame}`;
}

function showFacts() {
  const { run, frame, step } = state, { maze, top, best } = run, agent = run.agents[state.agent], now = agent.frames[frame];
  const { episode, places, actions, slips } = now, done = Math.min(step, actions.length), k = episode - 1;
  const off = maze.reachable.map((cell) => Math.abs(Math.max(...state.now.table[cell]) - top[cell]));
  const mean = Math.sqrt(off.reduce((sum, x) => sum + x * x, 0) / off.length);
  const over = done === actions.length, reward = over ? agent.history.reward[k] : places.slice(1, done + 1).reduce((sum, cell) => sum + maze.rewards[cell], 0);
  $("scores").replaceChildren(...[[short(now.worth), over ? "value of the learned way" : "learned way after this walk"], [short(best), "value of the best way"]].map(([value, text]) => element("div", {}, element("strong", {}, value), element("span", {}, text))));
  const rows = [
    ["This walk", over ? ENDS[agent.history.end[k]] : "On its way"], ["Moves", String(done)], [over ? "Reward" : "Reward so far", short(reward)],
    ["Random moves", `${short(100 * now.explore, 3)} %`], ...(run.plan.slip ? [["Pushed by the floor", String(slips.filter((s) => s < done).length)]] : []),
    ["Error over all places", short(mean)], ["Largest error", short(Math.max(...off))], ["Error at the start", short(Math.abs(Math.max(...state.now.table[maze.start]) - top[maze.start]))],
    ["Places ever tried", `${agent.history.visited[k]} of ${maze.reachable.length}`],
  ];
  $("about").replaceChildren(...rows.flatMap(([name, value]) => [element("dt", {}, name), element("dd", {}, value)]));
  $("say").textContent = verdict(now, state.now.ways[state.agent], over);
}

function verdict({ worth }, { route, end }, over) {
  const { maze, best } = state.run;
  if (maze.shortest === null) return "The goal is walled off.";
  if (over && best - worth < 1e-9 * Math.max(1, Math.abs(best))) return "No way from the start is better than the one it has learned.";
  // A push of the floor can be part of the plan, so the arrows alone do not tell where it ends.
  if (state.run.plan.slip) return `On this floor, its way is worth ${short(best - worth, 3)} less than the best one.`;
  if (end === "unknown") return "It knows no way yet.";
  if (end === "circle") return "Its best moves lead in a circle: it knows no way yet.";
  if (end === PIT) return "Its best moves lead into a pit.";
  if (end === PRIZE) return "It is content with the small prize.";
  return `It has found a way to the goal with ${route.length - 1} moves. The shortest has ${maze.shortest}.`;
}

/** How many places have a way, and where the others end. */
function showFates(count, all) {
  const { cells } = state.run.maze, names = [[GOAL, "--goal", "reach the goal"], [PRIZE, "--prize", "take the small prize"], [PIT, "--lost", "fall into a pit"], ["circle", "--circle", "go in circles"], ["unknown", "--soft", "know no way"]];
  const lines = names.filter(([end]) => count[end] || end === GOAL || end === "circle" || cells.includes(end));
  $("fates").replaceChildren(element("strong", {}, `From all ${all} places`), ...lines.map(([end, color, text]) => element("span", {}, element("i", { class: "dot", style: `--run:var(${color})` }), `${count[end] ?? 0} ${text}`)));
}

/** The four numbers the agent has for one place, next to the true ones. */
function showPlace(cell) {
  const { run } = state;
  if (cell === null || !run?.maze.reachable.includes(cell)) return $("place").replaceChildren(element("p", { class: "hint" }, "Point at a place to see what the agent expects of every move there."));
  const { columns } = run.maze, learned = state.now.table[cell], best = bestOf(learned);
  $("place").replaceChildren(
    element("h2", {}, `Row ${Math.floor(cell / columns) + 1}, column ${(cell % columns) + 1}`),
    element("table", {}, element("tr", {}, element("th", {}, "Move"), element("th", {}, "learned"), element("th", {}, "true")),
      ...MOVES.map((name, way) => element("tr", { class: best.includes(way) ? "best" : false }, element("td", {}, name), element("td", {}, short(learned[way])), element("td", {}, short(run.truth[cell][way]))))),
  );
}

function drawCharts(episode) {
  const { agents, best, maze } = state.run, x = { title: "Episode", range: [0, agents[0].history.reward.length] };
  const lines = (name, from = 0) => agents.map((agent) => ({ name: agent.name, color: `var(${agent.color})`, points: agent.history[name].map((value, k) => [k + from, value]) }));
  // Single episodes jump up and down, so their mean is drawn as well.
  const smooth = (name) => lines(name, 1).flatMap((line) => {
    let sum = 0;
    const mean = line.points.map(([k, value], i) => { sum += value - (i >= MEAN ? line.points[i - MEAN][1] : 0); return [k, sum / Math.min(i + 1, MEAN)]; });
    return [...(agents.length === 1 ? [{ ...line, name: "this episode", faded: 0.13 }] : []), { ...line, name: agents.length === 1 ? `mean of ${MEAN}` : `${line.name}, mean of ${MEAN}`, points: mean }];
  });
  const draw = (name, spec) => $(`panel-${name}`).hidden || plot($(name), { x, cursor: episode, tooltip: true, ...spec });
  draw("reward", { y: { title: `Reward, mean of ${MEAN} episodes` }, lines: smooth("reward") });
  draw("moves", { y: { title: `Moves, mean of ${MEAN} episodes` }, lines: smooth("moves"), references: maze.shortest === null ? [] : [{ axis: "y", at: maze.shortest, name: "shortest way" }] });
  draw("error", { y: { title: "Error over all places (root mean square)" }, lines: lines("error") });
  draw("worth", { y: { title: "What the learned way really brings on average" }, references: [{ axis: "y", at: best, name: "best possible" }],
    lines: agents.map((agent) => ({ name: agent.name, color: `var(${agent.color})`, points: agent.frames.map((f) => [f.episode, f.worth]) })) });
}

function redraw() {
  state.drawn = null;
  if (state.run) update();
}

let moving;
function play(on) {
  state.playing = on;
  cancelAnimationFrame(moving);
  $("play").setAttribute("aria-label", on ? "Pause" : "Play");
  $("play-icon").setAttribute("d", on ? "M7 5h3v14H7zM14 5h3v14h-3z" : "M7 4v16l13-8z");
  if (!on || !state.run) return;
  const last = state.run.agents[0].frames.length - 1;
  if (state.frame === last && state.step === walkLength(last)) setFrame(0, 0);
  let before = performance.now(), debt = 0;
  const tick = (now) => {
    debt += Math.min(now - before, 200);
    before = now;
    let { frame, step } = state;
    for (;;) {
      const length = walkLength(frame), pace = paceOf(frame, length), rest = step >= length;
      if (debt < pace) break;
      if (rest && frame === last) break;
      debt -= pace;
      if (rest) [frame, step] = [frame + 1, $("speed").value === "episodes" ? Infinity : 0];
      else step++;
      step = Math.min(step, walkLength(frame));
    }
    if (frame !== state.frame || step !== state.step) setFrame(frame, step);
    if (frame === last && step >= walkLength(last)) play(false);
    else moving = requestAnimationFrame(tick);
  };
  moving = requestAnimationFrame(tick);
}

/** Milliseconds for one move. A quick playback gives long walks no more time than short ones. */
function paceOf(frame, length) {
  const { value } = $("speed");
  if (value === "episodes") return 70;
  if (value === "moves") return 130;
  return Math.min(60, Math.max(1100 - 60 * frame, 260) / length);
}

/** The training for a video, at the chosen speed. */
function trainingFilm() {
  if (!state.run) return null;
  play(false);
  setFrame(0, 0);
  const { run } = state;
  const words = () => run.agents.map(({ name, color, frames }) => ({ color, text: `${name}, episode ${frames[state.frame].episode}: its way is worth ${short(frames[state.frame].worth)}` }));
  return { scene, words, play: () => play(true), over: () => !state.playing, gone: () => state.run !== run };
}

// ---- Settings

function changed() {
  $("example").value = "";
  $("example-text").textContent = "";
  play(false);
  train();
}

/** Put a wall on a place, or take it away, and train again. */
function change(cell) {
  const { cells, start } = state.run.maze;
  if (cell === start || cells[cell] === GOAL || cells[cell] === PRIZE) return;
  const own = new Set(state.plan.changed);
  if (!own.delete(cell)) own.add(cell);
  state.plan.changed = [...own];
  showUndo();
  changed();
}

function showUndo() {
  const { length } = state.plan.changed;
  $("undo").hidden = !length;
  $("undo").textContent = `Undo ${length} change${length === 1 ? "" : "s"}`;
}

/** The maze from above, as buttons that the keyboard reaches as well. */
function drawPlan() {
  const { cells, columns, start } = state.run.maze, focus = $("plan").contains(document.activeElement);
  const names = { [FREE]: "free", [WALL]: "wall", [GOAL]: "goal", [PIT]: "pit", [PRIZE]: "small prize" }, css = { [WALL]: "wall", [GOAL]: "goal", [PRIZE]: "goal", [PIT]: "pit" };
  const current = Math.min(drawPlan.current ?? start, cells.length - 1);
  $("plan").style.gridTemplateColumns = `repeat(${columns}, 1fr)`;
  $("plan").replaceChildren(...cells.map((kind, cell) => {
    const name = cell === start ? "start" : names[kind], mark = [cell === start ? "start" : css[kind], state.plan.changed.includes(cell) && "changed"].filter(Boolean).join(" ");
    return element("button", { type: "button", class: mark, tabindex: cell === current ? 0 : -1, "aria-label": `Row ${Math.floor(cell / columns) + 1}, column ${(cell % columns) + 1}: ${name}`, "data-cell": cell });
  }));
  if (focus) $("plan").children[current].focus();
}

function showControls() {
  const { plan, choices } = state;
  for (const [id, controls] of Object.entries(CONTROLS)) {
    $(id).replaceChildren(...controls.map((control) => {
      const { name, label } = control, set = (value) => {
        plan[name] = value;
        if (SHAPE.includes(name)) plan.changed = [];
        showUndo();
        changed();
      };
      if (!control.pick) return slider(control, plan[name], set);
      return element("label", { class: "row" }, label, element("select", { "aria-label": label, onchange: (event) => set(event.target.value) },
        ...choices[name].map((c) => element("option", { value: c.name, selected: c.name === plan[name] }, c.label))));
    }));
  }
  $("agents").replaceChildren(...choices.rules.map(({ name, label }) => element("label", { class: "agent", style: `--run:var(${COLORS[name]})` },
    element("input", { type: "checkbox", checked: plan.rules.includes(name), onchange: (event) => {
      const chosen = choices.rules.map((r) => r.name).filter((r) => (r === name ? event.target.checked : plan.rules.includes(r)));
      if (!chosen.length) event.target.checked = true;
      else { plan.rules = chosen; changed(); }
    } }), element("i", { class: "dot" }), label)));
  showUndo();
}

function recall() {
  try {
    const kept = JSON.parse(decodeURIComponent(location.hash.slice(1)));
    for (const control of Object.values(CONTROLS).flat()) {
      const value = kept[control.name];
      const fits = control.pick ? state.choices[control.name].some((c) => c.name === value) : Number.isFinite(value) && value >= control.low && value <= control.high && (!control.whole || Number.isInteger(value));
      if (fits) state.plan[control.name] = value;
    }
    const rules = state.choices.rules.map((r) => r.name).filter((name) => kept.rules?.includes?.(name));
    if (rules.length) state.plan.rules = rules;
    if (Array.isArray(kept.changed) && kept.changed.every((cell) => Number.isInteger(cell) && cell >= 0)) state.plan.changed = kept.changed;
  } catch {
    // An address from elsewhere, or none.
  }
}

function connect() {
  $("setup").addEventListener("submit", (event) => event.preventDefault());
  $("example").append(...EXAMPLES.map(([label], i) => element("option", { value: i }, label)));
  $("example").addEventListener("change", (event) => {
    const [, text, plan] = EXAMPLES[event.target.value];
    state.plan = structuredClone({ ...USUAL, ...plan });
    showControls();
    $("example-text").textContent = text;
    play(false);
    train(() => play(true));
  });
  $("another").addEventListener("click", () => { Object.assign(state.plan, { maze_seed: (state.plan.maze_seed + 1) % 100, changed: [] }); showControls(); changed(); });
  $("undo").addEventListener("click", () => { state.plan.changed = []; showUndo(); changed(); });
  $("play").addEventListener("click", () => play(!state.playing));
  $("reset").addEventListener("click", () => { play(false); setFrame(0, 0); });
  $("time").addEventListener("input", (event) => { const frame = event.target.valueAsNumber; play(false); setFrame(frame); });
  for (const radio of document.getElementsByName("view")) radio.addEventListener("change", () => { $("stage").classList.toggle("flat", radio.value === "2d"); scene.setView(radio.value); });
  for (const radio of document.getElementsByName("show")) radio.addEventListener("change", () => { state.show = radio.value; redraw(); });
  for (const what of ["arrows", "routes"]) $(what).addEventListener("change", () => scene.setShown(what, $(what).checked));
  // The lights show the best moves as well, so the arrows only stand in their way.
  let arrows = true;
  $("flow").addEventListener("change", () => {
    const on = $("flow").checked;
    if (on) arrows = $("arrows").checked;
    $("arrows").checked = !on && arrows;
    scene.setShown("arrows", $("arrows").checked);
    $("fates").hidden = !on;
    scene.setFlow(on, showFates);
  });
  filmButton($("film"), trainingFilm, say);
  const follow = (on) => { $("follow").setAttribute("aria-pressed", on); scene.follow(on); };
  $("follow").addEventListener("click", () => follow($("follow").getAttribute("aria-pressed") !== "true"));
  document.querySelector("[data-place]").addEventListener("click", () => { follow(false); scene.whole(); });

  const cellOf = (event) => { const cell = event.target.dataset?.cell; return cell === undefined ? null : Number(cell); };
  $("plan").addEventListener("click", (event) => { const cell = cellOf(event); if (cell !== null) { drawPlan.current = cell; change(cell); } });
  for (const [name, to] of [["pointerover", cellOf], ["focusin", cellOf], ["pointerleave", () => null], ["focusout", () => null]]) $("plan").addEventListener(name, (event) => scene.point(to(event)));
  $("plan").addEventListener("keydown", (event) => {
    const way = { ArrowUp: 0, ArrowRight: 1, ArrowDown: 2, ArrowLeft: 3 }[event.key], cell = cellOf(event);
    if (way === undefined || cell === null) return;
    event.preventDefault();
    const { rows, columns } = state.run.maze, row = Math.floor(cell / columns) + WAYS[way][0], column = (cell % columns) + WAYS[way][1];
    if (row < 0 || column < 0 || row >= rows || column >= columns) return;
    event.target.tabIndex = -1;
    drawPlan.current = row * columns + column;
    const next = $("plan").children[drawPlan.current];
    next.tabIndex = 0;
    next.focus();
  });

  const tabs = [...document.querySelectorAll("[role=tab]")];
  tabs.forEach((tab, i) => {
    const open = () => {
      for (const other of tabs) {
        other.setAttribute("aria-selected", other === tab);
        other.tabIndex = other === tab ? 0 : -1;
        $(other.getAttribute("aria-controls")).hidden = other !== tab;
      }
      redraw();
    };
    tab.addEventListener("click", open);
    tab.addEventListener("keydown", (event) => {
      const by = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
      if (!by) return;
      event.stopPropagation();
      const next = tabs[(i + by + tabs.length) % tabs.length];
      next.click();
      next.focus();
    });
  });
  document.addEventListener("keydown", (event) => {
    if (event.target.closest("input, select, button") || event.metaKey || event.ctrlKey || event.altKey) return;
    if (scene.cameras.press(event.key.toLowerCase(), true)) return;
    const action = { " ": () => play(!state.playing), ArrowRight: () => { play(false); move(1); }, ArrowLeft: () => { play(false); move(-1); }, r: () => { play(false); setFrame(0, 0); },
      f: () => $("follow").click(), 0: () => document.querySelector("[data-place]").click() }[event.key];
    if (!action || !state.run) return;
    event.preventDefault();
    action();
  });
  document.addEventListener("keyup", (event) => scene.cameras.press(event.key.toLowerCase(), false));
  new ResizeObserver(redraw).observe($("record"));
}

const TOUR = [
  ["#stage", "An agent in a maze", "At first it knows nothing: not where the goal is, and not where the pits are. It tries a move, sees what that brings, and remembers it."],
  ["#player", "Watch it learn", "Every place stands as high as the value the agent has for it. Once it has met the goal, the value comes back place by place, until it reaches the start.", () => { play(false); setFrame(0, 0); play(true); }],
  ["#plan", "Build a maze", "Choose a place to put a wall there or take it away. The agent then learns the new maze from the start."],
  ["#scores", "How good is its way?", "What the way it has learned is worth, next to the best way there is. Both are calculated exactly."],
  ["#example", "Begin with an example", "An agent that never explores gets stuck. Another one learns to keep away from a cliff."],
];

showPages();
// A link to certain settings is there to show them, not the tour.
const shared = location.hash.length > 1;
state.choices = await get("maze_choices").catch((error) => { say(error.message); throw error; });
if (location.hash.length > 1) recall();
showControls();
showPlace(null);
connect();
train(() => {
  play(true);
  offerTour("learning-agent", TOUR, !shared);
});
