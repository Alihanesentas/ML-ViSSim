// The page on which agents learn to cross a maze. Every value and every move is one of the training.
import { ApiError, get, post } from "../core/api.js";
import { showChecked } from "../core/checked.js";
import { filmButton } from "../core/film.js";
import { element, short } from "../core/format.js";
import { EXAMPLES, USUAL } from "./examples.js";
import { FREE, GOAL, MazeScene, PIT, PRIZE, WALL, WAYS } from "./scene.js";
import { chartTime } from "../core/linked.js";
import { $, say, showScores, showAbout, connectTabs, connectKeys, clock } from "../core/page.js";
import { showPages } from "../core/pages.js";
import { fits, row } from "../core/planform.js";
import { showCourse } from "../core/course.js";
import { connectPast, pale } from "../core/past.js";
import { plot } from "../core/plot.js";
import { fill } from "../core/slider.js";
import { offerTour } from "../core/tour.js";
import { onTheme } from "../core/theme.js";
import { connectTime } from "../core/travel.js";
import { line, tell } from "../core/told.js";

const amount = (name, label, low, high, more = {}) => ({ name, label, low, high, ...more });
const whole = { whole: true }, fine = { fine: true };
const CONTROLS = {
  "maze-controls": [
    { name: "kind", label: "Kind", pick: true }, amount("size", "Size", 5, 20, whole), amount("pits", "Pits", 0, 20, whole),
    amount("maze_seed", "Seed of the maze", 0, 99, whole), amount("slip", "Slippery floor", 0, 1),
  ],
  "reward-controls": [amount("goal", "Reward of the goal", 0, 100, fine), amount("pit", "Penalty of a pit", 0, 100, fine), amount("cost", "Cost per move", 0, 5, fine)],
  "habit-controls": [amount("rate", "Learning rate α", 0.01, 1), amount("discount", "Discount γ", 0, 0.999), amount("guess", "Initial value", -20, 20)],
  "explore-controls": [amount("explore", "Initial exploration rate ε", 0, 1), amount("explore_end", "Minimum ε", 0, 1), amount("decay", "Decay of ε per episode", 0.9, 1)],
  "training-controls": [amount("episodes", "Episodes", 1, 1000, whole), amount("limit", "Maximum moves per episode", 10, 1000, whole), amount("seed", "Seed of the agent", 0, 99, whole)],
};
/** What makes another maze. The changes made by hand belong to the old one. */
const SHAPE = ["kind", "size", "pits", "maze_seed"];
const COLORS = { q: "--way-1", sarsa: "--way-2", expected: "--way-3" };
const ENDS = { [FREE]: "Move limit reached", [GOAL]: "Reached the goal", [PIT]: "Fell into a pit", [PRIZE]: "Took the small reward" };
const MOVES = ["Up", "Right", "Down", "Left"];
const MEAN = 20;

const state = { plan: structuredClone(USUAL), choices: null, run: null, frame: 0, step: 0, agent: 0, show: "learned", playing: false };
const scene = new MazeScene($("surface"), $("labels"), { onpick: (cell) => change(cell), onhover: (cell) => showPlace(cell) });
scene.nameOf = (cell) => {
  const { cells, reachable } = state.run.maze;
  if (cells[cell] !== FREE) return { [WALL]: "wall", [GOAL]: "goal", [PIT]: "pit", [PRIZE]: "small reward" }[cells[cell]];
  return reachable.includes(cell) ? short(scene.values[cell]) : "unreachable";
};

// ---- Training

let working = false, again = false, past;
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

function show(run, plan) {
  const { maze, agents, truth } = run, top = truth.map((row) => Math.max(...row));
  const label = (rule) => state.choices.rules.find((r) => r.name === rule).label;
  for (const agent of agents) Object.assign(agent, { name: label(agent.rule), color: COLORS[agent.rule], kept: null });
  state.run = { ...run, plan, top };
  past.note(plan, { end: `policy value ${agents.map(({ frames }) => short(frames.at(-1).worth)).join(", ")}`, run: state.run });
  state.agent = Math.min(state.agent, agents.length - 1);
  state.run.ranges = rangesOf(state.run);
  $("time").max = agents[0].frames.length - 1;
  scene.setMaze(maze, agents.map((agent) => agent.color));
  drawPlan();
  $("whose").hidden = agents.length < 2;
  $("whose").replaceChildren(...agents.map((agent, k) => element("label", {}, element("input", { type: "radio", name: "whose", value: k, checked: k === state.agent, onchange: () => { state.agent = k; redraw(); } }), element("span", {}, element("i", { class: "dot", style: `--run:var(${agent.color});display:inline-block;width:9px;height:9px;margin-right:6px` }), agent.name))));
  for (const keys of document.querySelectorAll("#record .keys")) keys.replaceChildren(...agents.map((agent) => element("span", { style: `--run:var(${agent.color})` }, element("i"), agent.name)));
  if (agents.some(({ rule }) => rule !== "q")) document.querySelector("#panel-error .keys").append(element("span", {}, "SARSA learns the values of its own behaviour, including random moves. As long as it explores, some error remains."));
  history.replaceState(null, "", `#${encodeURIComponent(JSON.stringify(plan))}`);
  showCourse($("time"), agents.map((agent) => agent.frames.map(({ episode }) => agent.history.error[episode])), { what: "the RMS error of the learned values over all cells",
    names: agents.map(({ name }) => (agents.length > 1 ? `RMS error of ${name}` : "RMS error")), steps: agents[0].frames.map(({ episode }) => episode), unit: "episode" });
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

/** So many moves further or back, into the next episode if this one is over. */
function move(by) {
  const last = state.run.agents[0].frames.length - 1;
  let { frame, step } = state;
  for (let k = 0; k < Math.abs(by); k++) {
    if (by > 0 && step < walkLength(frame)) step++;
    else if (by > 0 && frame < last) [frame, step] = [frame + 1, 1];
    else if (by < 0 && step > 0) step--;
    else if (by < 0 && frame > 0) [frame, step] = [frame - 1, walkLength(frame - 1) - 1];
  }
  setFrame(frame, step);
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
  const own = agents[state.agent], done = Math.min(step, own.frames[frame].actions.length);
  tell(equationsOf(own, frame, done), `episode ${own.frames[frame].episode}, move ${done}`);
  if (scene.pointed !== null) showPlace(scene.pointed);
  if (state.drawn !== `${frame}`) drawCharts(episode);
  state.drawn = `${frame}`;
}

/** What the last move has changed. Every number is one that the training calculated with. */
function equationsOf(agent, k, step) {
  const { run } = state, { columns, rewards, cells } = run.maze, { rate: α, discount: γ } = run.plan, { places, actions, values, before, ahead, aims } = agent.frames[k];
  if (!step) return null;
  const i = step - 1, from = places[i], there = places[step], over = ahead[i] === null, r = rewards[there], T = aims[i];
  const place = (cell) => `row ${Math.floor(cell / columns) + 1}, column ${(cell % columns) + 1}`, sums = [{
    lead: `${MOVES[actions[i]]} from ${place(from)}`,
    rows: [over ? line("T = r", T, { r }) : line("T = r + γ*Q_next", T, { r, γ, Q_next: ahead[i] }), line("Q = Q_old + α*(T - Q_old)", values[i], { Q_old: before[i], α, T })],
  }];
  if (over) return [...sums, { lead: "Next cell", rows: [{ text: ENDS[cells[there]], words: true, value: r }] }];
  const next = [...tableAt(agent, k, i)[there]], most = Math.max(...next), taken = agent.rule === "sarsa" ? next.indexOf(ahead[i]) : next.indexOf(most);
  const lead = { q: "Q_next: highest value of the next cell", sarsa: "Q_next: value of the next action", expected: "Q_next: mean over the ε-greedy policy" }[agent.rule];
  return [...sums, { lead, choice: true, rows: next.map((value, way) => ({ text: MOVES[way], words: true, value, best: way === taken })) },
    ...(agent.rule === "expected" ? [{ lead: "Policy mean", rows: [line("Q_next = (1 - ε)*Q_max + ε*Q_mean", ahead[i], { ε: agent.frames[k].explore, Q_max: most, Q_mean: next.reduce((a, b) => a + b, 0) / 4 })] }] : [])];
}

function showFacts() {
  const { run, frame, step } = state, { maze, top, best } = run, agent = run.agents[state.agent], now = agent.frames[frame];
  const { episode, places, actions, slips } = now, done = Math.min(step, actions.length), k = episode - 1;
  const off = maze.reachable.map((cell) => Math.abs(Math.max(...state.now.table[cell]) - top[cell]));
  const mean = Math.sqrt(off.reduce((sum, x) => sum + x * x, 0) / off.length);
  const over = done === actions.length, reward = over ? agent.history.reward[k] : places.slice(1, done + 1).reduce((sum, cell) => sum + maze.rewards[cell], 0);
  showScores([[short(now.worth), over ? "value of the learned policy" : "learned policy after this episode"], [short(best), "value of the optimal policy"]]);
  const rows = [
    ["This episode", over ? ENDS[agent.history.end[k]] : "Running"], ["Moves", String(done)], [over ? "Reward" : "Reward so far", short(reward)],
    ["Random moves", `${short(100 * now.explore, 3)} %`], ...(run.plan.slip ? [["Moves changed by slipping", String(slips.filter((s) => s < done).length)]] : []),
    ["RMS error over all cells", short(mean)], ["Largest error", short(Math.max(...off))], ["Error at the start", short(Math.abs(Math.max(...state.now.table[maze.start]) - top[maze.start]))],
    ["Cells visited", `${agent.history.visited[k]} of ${maze.reachable.length}`],
  ];
  showAbout(rows);
  $("say").textContent = verdict(now, state.now.ways[state.agent], over);
}

function verdict({ worth }, { route, end }, over) {
  const { maze, best } = state.run;
  if (maze.shortest === null) return "The goal is walled off.";
  if (over && best - worth < 1e-9 * Math.max(1, Math.abs(best))) return "The learned policy is optimal from the start cell.";
  // A push of the floor can be part of the plan, so the arrows alone do not tell where it ends.
  if (state.run.plan.slip) return `On this floor its policy is worth ${short(best - worth, 3)} less than the optimal one.`;
  if (end === "unknown") return "No path learned yet.";
  if (end === "circle") return "Its greedy policy runs in a loop: no path learned yet.";
  if (end === PIT) return "Its greedy policy leads into a pit.";
  if (end === PRIZE) return "Its greedy policy ends at the small reward.";
  return `It has learned a path to the goal with ${route.length - 1} moves. The shortest has ${maze.shortest}.`;
}

/** How many places have a way, and where the others end. */
function showFates(count, all) {
  const { cells } = state.run.maze, names = [[GOAL, "--goal", "reach the goal"], [PRIZE, "--prize", "end at the small reward"], [PIT, "--lost", "fall into a pit"], ["circle", "--circle", "run in a loop"], ["unknown", "--soft", "have no policy yet"]];
  const lines = names.filter(([end]) => count[end] || end === GOAL || end === "circle" || cells.includes(end));
  $("fates").replaceChildren(element("strong", {}, `From all ${all} cells`), ...lines.map(([end, color, text]) => element("span", {}, element("i", { class: "dot", style: `--run:var(${color})` }), `${count[end] ?? 0} ${text}`)));
}

/** The four numbers the agent has for one place, next to the true ones. */
function showPlace(cell) {
  const { run } = state;
  if (cell === null || !run?.maze.reachable.includes(cell)) return $("place").replaceChildren(element("p", { class: "hint" }, "Point at a cell to see its action values."));
  const { columns } = run.maze, learned = state.now.table[cell], best = bestOf(learned);
  $("place").replaceChildren(
    element("h2", {}, `Row ${Math.floor(cell / columns) + 1}, column ${(cell % columns) + 1}`),
    element("table", {}, element("tr", {}, element("th", {}, "Action"), element("th", {}, "learned"), element("th", {}, "true")),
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
  const draw = (name, spec) => $(`panel-${name}`).hidden || plot($(name), { x, cursor: episode, tooltip: true, time: time(agents[0].frames.map((f) => f.episode)), ...spec });
  draw("reward", { y: { title: `Reward (mean of ${MEAN} episodes)` }, lines: smooth("reward") });
  draw("moves", { y: { title: `Moves (mean of ${MEAN} episodes)` }, lines: smooth("moves"), references: maze.shortest === null ? [] : [{ axis: "y", at: maze.shortest, name: "shortest path" }] });
  const old = past.before()?.agents.map((agent) => ({ color: `var(${agent.color})`, points: agent.history.error.map((value, k) => [k, value]) })) ?? [], errors = lines("error");
  draw("error", { y: { title: "RMS error over all cells" }, lines: [...pale(old, errors, { last: x.range[1] }), ...errors] });
  draw("worth", { y: { title: "True value of the learned policy" }, references: [{ axis: "y", at: best, name: "optimal" }],
    lines: agents.map((agent) => ({ name: agent.name, color: `var(${agent.color})`, points: agent.frames.map((f) => [f.episode, f.worth]) })) });
}

function redraw() {
  state.drawn = null;
  if (state.run) update();
}

const time = chartTime({ state, play: (on) => play(on), setFrame, now: () => [state.frame, state.step] });

let debt = 0;
const moving = clock((passed) => {
  debt += Math.min(passed, 200);
  const last = state.run.agents[0].frames.length - 1;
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
  return state.playing;
});
function play(on) {
  state.playing = on;
  if (!on || !state.run) return moving(false);
  const last = state.run.agents[0].frames.length - 1;
  if (state.frame === last && state.step === walkLength(last)) setFrame(0, 0);
  debt = 0;
  moving(true);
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
  const words = () => run.agents.map(({ name, color, frames }) => ({ color, text: `${name}, episode ${frames[state.frame].episode}: policy value ${short(frames[state.frame].worth)}` }));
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
  const names = { [FREE]: "free", [WALL]: "wall", [GOAL]: "goal", [PIT]: "pit", [PRIZE]: "small reward" }, css = { [WALL]: "wall", [GOAL]: "goal", [PRIZE]: "goal", [PIT]: "pit" };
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
      const { name } = control, set = (value) => {
        plan[name] = value;
        if (SHAPE.includes(name)) plan.changed = [];
        showUndo();
        changed();
      };
      return row(control, plan[name], choices[name], set);
    }));
  }
  $("agents").replaceChildren(...choices.rules.map(({ name, label }) => element("label", { class: "agent", style: `--run:var(${COLORS[name]})` },
    element("input", { type: "checkbox", checked: plan.rules.includes(name), onchange: (event) => {
      const chosen = choices.rules.map((r) => r.name).filter((r) => (r === name ? event.target.checked : plan.rules.includes(r)));
      if (!chosen.length) event.target.checked = true;
      else { plan.rules = chosen; changed(); }
    } }), element("i", { class: "dot" }), label)));
  showChecked({ subject: `agent ${plan.rules[0]}` });
  showUndo();
}

function recall() {
  try {
    const kept = JSON.parse(decodeURIComponent(location.hash.slice(1)));
    for (const control of Object.values(CONTROLS).flat()) {
      const value = kept[control.name];
      if (fits(control, value, state.choices[control.name])) state.plan[control.name] = value;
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
    train();
  });
  $("another").addEventListener("click", () => { Object.assign(state.plan, { maze_seed: (state.plan.maze_seed + 1) % 100, changed: [] }); showControls(); changed(); });
  $("undo").addEventListener("click", () => { state.plan.changed = []; showUndo(); changed(); });
  $("play").addEventListener("click", () => play(!state.playing));
  $("reset").addEventListener("click", () => { play(false); setFrame(0, 0); });
  // Backwards it goes as fast as forwards, and by whole episodes if only those are shown.
  const rate = () => { const length = walkLength(state.frame); return ((($("speed").value === "episodes" ? length : 0) + 1) * 1000) / paceOf(state.frame, length); };
  connectTime((by) => { play(false); move(by); }, { what: "move", rate, begun: () => !state.frame && !state.step, place: () => (state.step < walkLength(state.frame) ? state.frame - 0.5 : state.frame) });
  past = connectPast({ back: (plan) => { state.plan = plan; showControls(); changed(); } });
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

  onTheme(() => {
    if (!state.run) return;
    scene.setMaze(state.run.maze, state.run.agents.map((agent) => agent.color));
    redraw();
  });
  connectTabs(redraw);
  connectKeys({ " ": () => play(!state.playing), ArrowRight: () => { play(false); move(1); }, ArrowLeft: () => { play(false); move(-1); }, r: () => { play(false); setFrame(0, 0); },
      f: () => $("follow").click(), 0: () => document.querySelector("[data-place]").click() }, () => state.run, (key, down) => scene.cameras.press(key, down));
  new ResizeObserver(redraw).observe($("record"));
}

const TOUR = [
  ["#stage", "Reinforcement learning in a maze", "The agent does not know where the goal or the pits are. It tries actions, receives rewards, and updates its value estimates."],
  ["#player", "Training", "The height of a cell is its learned value. Once the goal is found, the values spread backwards towards the start.", () => { play(false); setFrame(0, 0); play(true); }],
  ["#plan", "Edit the maze", "Click a cell to add or remove a wall. The agent is then trained again from scratch."],
  ["#scores", "Evaluation", "The value of the learned policy next to that of the optimal policy. Both are computed exactly."],
  ["#example", "Examples", "An agent without exploration, the cliff walking problem, a slippery floor and others."],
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
  offerTour("learning-agent", TOUR, !shared);
});
