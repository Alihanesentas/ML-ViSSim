// The tab "Sensitivity" of a lab: how a result depends on one setting over its whole range, and on every setting around the values of now.
// Every point is a run of its own. The runs are asked for while the tab is open, and only those that what is shown needs.
import { ApiError } from "../core/api.js";
import { drawing, element, short } from "../core/format.js";
import { plot } from "../core/plot.js";
import { GRID, MORE, beside, coarseFirst, colourWords, common, depthOf, finer, goodSide, gridOf, outcomesOf, readOut, trackOf } from "../core/sensitivity.js";
import { cssLight } from "../core/spectrum.js";
import { onTheme } from "../core/theme.js";
import { WITHIN } from "../core/transport.js";

/** With a server two runs go at once. Python in the page has only one place. */
const PLACES = WITHIN ? 1 : 2;
const KEPT = 900, QUIET = 180, SEEDS = [1, 3, 5], SEED = /seed$/;
const GONE = "no finite value, the run diverges";
const sides = { last: () => "At the last step", shown: () => "At the step shown", low: (side) => (side === "low" ? "Best of the run (lowest)" : "Lowest of the run"), high: (side) => (side === "high" ? "Best of the run (highest)" : "Highest of the run") };
const large = (text) => text[0].toUpperCase() + text.slice(1);

/**
 * settings: the settings of the method and of the data that can be changed now, as [[name of the group, settings], ...]
 * ask: gets the numbers of a run, given a plan and a signal. about: what a run depends on besides its plan, as text
 * set: gives a setting another value. changed: something else is asked, so the address can remember it
 */
export function sensitivity({ host, state, settings, ask, about, set, changed }) {
  const known = new Map(), running = new Map(), more = new Map(), asked = new Set();
  const now = { setting: null, outcome: null, when: "last", seeds: 1, all: false, stopped: false, trouble: "" };
  const everyOne = () => settings().flatMap(([, list]) => list), chosen = () => everyOne().find(({ name }) => name === now.setting);
  const view = { setting: element("select", { id: "sense-setting", onchange: ({ target }) => choose(target.value) }), outcome: element("select", { id: "sense-outcome", onchange: ({ target }) => change({ outcome: JSON.parse(target.value) }) }),
    when: element("select", { id: "sense-when", onchange: ({ target }) => change({ when: target.value }) }), seeds: element("select", { id: "sense-seeds", onchange: ({ target }) => change({ seeds: Number(target.value) }) }, ...SEEDS.map((n) => element("option", { value: n }, String(n)))),
    all: element("button", { type: "button", id: "sense-all", "aria-pressed": "false", onclick: () => change({ all: !now.all }) }, "All settings"), progress: element("output", { id: "sense-progress" }), stop: element("button", { type: "button", id: "sense-stop", hidden: true, onclick: () => (now.stopped ? change({}) : stop()) }, "Stop"),
    curve: drawing("svg", { id: "sense-curve", role: "group" }), options: element("div", { id: "sense-options" }), words: element("p", { id: "sense-words", class: "hint" }), rows: element("div", { id: "sense-rows", role: "group", "aria-label": "Effect of every setting" }) };
  const asks = (label, select) => element("label", {}, label, select);
  host.append(element("div", { class: "sense-asks" }, asks("Setting", view.setting), asks("Outcome", view.outcome), asks("Read", view.when), asks("Seeds", view.seeds), view.all, view.progress, view.stop),
    element("div", { class: "sense-views" }, element("div", { class: "sense-one" }, view.curve, view.options, view.words), view.rows));

  // ---- Runs

  const withValue = (one, value, plan = state.plan) => ({ ...plan, [one.name]: value });
  const keyOf = (plan) => JSON.stringify([Object.entries(plan).sort(([a], [b]) => (a < b ? -1 : 1)), about()]);
  /** The seeds of a plan, without the one that is varied itself. */
  const seedsOf = (one) => everyOne().filter(({ name, options }) => !options && SEED.test(name) && name !== one?.name);
  const reseeded = (one, plan, k) => ({ ...plan, ...Object.fromEntries(seedsOf(one).map(({ name, low, high }) => [name, low + ((plan[name] - low + k) % (high - low + 1))])) });
  const repeats = (one) => (one.options || !seedsOf(one).length ? 1 : now.seeds);
  /** undefined: not there yet. null: the run has no such number */
  const result = (plan) => { const found = known.get(keyOf(plan)); return found && (found.failed ? null : readOut(found.frames, { ...now.outcome, when: now.when }, state.run.frames[Math.floor(state.frame)].step)); };
  const why = (plan) => known.get(keyOf(plan))?.failed ?? GONE;
  const placeOf = (one) => JSON.stringify([keyOf(withValue(one, null)), one.name, now.outcome, now.when]);

  /** The values that are tried for a setting. Once all of them are there, some more go to where the curve bends. */
  function valuesOf(one) {
    if (one.options) return Object.keys(one.options);
    const key = placeOf(one), grid = gridOf(one), found = more.get(key) ?? [], sorted = () => [...new Set([...grid, ...found])].sort((a, b) => a - b), all = sorted();
    if (grid.length === GRID && found.length < MORE && !found.over && all.every((value) => known.has(keyOf(withValue(one, value))))) {
      const next = finer(one, all.map((value) => [value, result(withValue(one, value))]), Math.min(PLACES, MORE - found.length));
      found.push(...next);
      found.over = !next.length;
      more.set(key, found);
    }
    return sorted();
  }

  /** What every setting is compared with: a tenth of its slider down and up, or every other choice. */
  const moved = (one) => (one.options ? Object.keys(one.options).filter((name) => name !== state.plan[one.name]) : beside(one, state.plan[one.name]).filter((value) => value !== null));

  /** All runs that what is shown needs, the first ones first. */
  function wanted() {
    const one = chosen(), values = coarseFirst(valuesOf(one)), plans = [state.plan, ...values.map((value) => withValue(one, value))];
    for (let k = 1; k < repeats(one); k++) plans.push(...values.map((value) => reseeded(one, withValue(one, value), k)));
    if (now.all) plans.push(...everyOne().flatMap((other) => moved(other).map((value) => withValue(other, value))));
    return new Map(plans.map((plan) => [keyOf(plan), plan]));
  }

  const open = () => !host.hidden && state.run && now.outcome && chosen();
  let waiting;
  const soon = () => { clearTimeout(waiting); waiting = setTimeout(go, QUIET); };

  function go() {
    clearTimeout(waiting);
    const plans = open() ? wanted() : new Map();
    for (const [key, one] of running) if (!plans.has(key) || now.stopped) { one.abort(); running.delete(key); }
    // The run of the page itself comes first.
    if (!now.stopped && !document.body.hasAttribute("aria-busy")) for (const [key, plan] of plans) {
      if (running.size >= PLACES) break;
      if (!known.has(key) && !running.has(key)) fetchOne(key, plan);
    }
    if (open()) draw(plans);
    colour();
  }

  async function fetchOne(key, plan) {
    const mine = new AbortController();
    running.set(key, mine);
    try { keep(key, { frames: (await ask(plan, mine.signal)).frames }); } catch (error) {
      if (!(error instanceof ApiError)) throw error;
      // Settings that the method refuses are a result as well. Without a backend there is none at all.
      if (error.status) keep(key, { failed: error.message });
      else Object.assign(now, { stopped: true, trouble: error.message });
    }
    running.delete(key);
    go();
  }

  function keep(key, found) {
    known.set(key, found);
    while (known.size > KEPT) known.delete(known.keys().next().value);
  }

  function stop() {
    now.stopped = true;
    go();
  }

  // ---- What is asked

  function change(what) {
    Object.assign(now, what, { stopped: false, trouble: "" });
    if (now.setting) asked.add(now.setting);
    ask_();
    go();
    changed();
  }
  const choose = (name) => change({ setting: name });

  /** The lists follow the method and the numbers of its run. What was chosen stays as long as it exists. */
  function ask_() {
    const groups = settings(), outcomes = outcomesOf(state.run.frames), same = (a) => (b) => b.title === a?.title && b.line === a?.line;
    if (!chosen()) now.setting = (groups.flatMap(([, list]) => list.filter(({ options, name }) => !options && !SEED.test(name)))[0] ?? everyOne()[0]).name;
    // A run that has diverged from the start has no number, and it is asked about all the same.
    if (now.outcome && !outcomes.some(same(now.outcome)) && state.run.frames.some(({ marks }) => now.outcome.title in marks)) outcomes.push(now.outcome);
    if (!outcomes.length) {
      Object.assign(now, { outcome: null });
      view.words.textContent = "This run has no numbers to compare.";
      return;
    }
    if (!outcomes.some(same(now.outcome))) {
      const judged = outcomes.filter(({ title, line }) => goodSide(title, line)), [first] = judged.length ? judged : outcomes, lines = outcomes.filter(({ title }) => title === first.title);
      now.outcome = lines.find(({ line }) => /test|best|this|others/.test(line ?? "")) ?? first;
    }
    asked.add(now.setting);
    const side = goodSide(now.outcome.title, now.outcome.line), titles = [...new Set(outcomes.map(({ title }) => title))];
    view.setting.replaceChildren(...groups.filter(([, list]) => list.length).map(([label, list]) => element("optgroup", { label }, ...list.map((one) => element("option", { value: one.name, selected: one.name === now.setting }, one.label)))));
    const option = (one, text) => element("option", { value: JSON.stringify(one), selected: same(now.outcome)(one) }, large(text));
    view.outcome.replaceChildren(...titles.map((title) => { const lines = outcomes.filter((one) => one.title === title); return lines[0].line === null ? option(lines[0], title) : element("optgroup", { label: large(title) }, ...lines.map((one) => option(one, one.line))); }));
    view.when.replaceChildren(...Object.entries(sides).map(([name, words]) => element("option", { value: name, selected: name === now.when }, words(side))));
    view.seeds.value = now.seeds;
    view.seeds.disabled = !!chosen().options || !seedsOf(chosen()).length;
    view.all.setAttribute("aria-pressed", now.all);
  }

  // ---- What is shown

  const titleOf = () => large(now.outcome.line === null ? now.outcome.title : `${now.outcome.title}: ${now.outcome.line}`);
  const sideOf = () => goodSide(now.outcome.title, now.outcome.line);
  const named = (one, value) => (one.options ? one.options[value] : short(value, 3));
  /** [value, result] for what is there already, from the lowest value to the highest, with the value of now. */
  const curveOf = (one) => [...new Set([...valuesOf(one), state.plan[one.name]])].sort((a, b) => (one.options ? 0 : a - b)).map((value) => [value, result(withValue(one, value))]).filter(([, y]) => y !== undefined);

  function draw(plans = wanted()) {
    const done = [...plans.keys()].filter((key) => known.has(key)).length, over = done === plans.size;
    view.progress.textContent = now.trouble || (over ? `${done} runs` : `${done} of ${plans.size} runs`);
    view.stop.hidden = over;
    view.stop.textContent = now.stopped ? "Continue" : "Stop";
    const one = chosen(), points = curveOf(one);
    view.curve.toggleAttribute("hidden", !!one.options);
    view.options.hidden = !one.options;
    if (one.options) view.options.replaceChildren(table([[one, Object.keys(one.options).map((value) => [value, result(withValue(one, value))])]], (_, value) => set(one.name, value), one));
    else drawCurve(one, points);
    view.words.textContent = wordsOf(one, points);
    view.rows.hidden = !now.all;
    if (now.all) drawAll();
  }

  /** Every seed of a value: [value, lowest, highest, mean]. */
  const bandOf = (one) => (repeats(one) < 2 ? [] : valuesOf(one).map((value) => [value, Array.from({ length: repeats(one) }, (_, k) => result(k ? reseeded(one, withValue(one, value), k) : withValue(one, value))).filter(Number.isFinite)]).filter(([, all]) => all.length > 1).map(([value, all]) => [value, Math.min(...all), Math.max(...all), all.reduce((a, b) => a + b, 0) / all.length]));

  function drawCurve(one, points) {
    const band = bandOf(one), heights = [...points.map(([, y]) => y), ...band.flatMap(([, low, high]) => [low, high])].filter(Number.isFinite), { log, low, high } = common(heights);
    const room = 0.07 * (high - low || Math.abs(high) || 1), [bottom, top] = heights.length ? [low - room, high + room].map((v) => (log ? 10 ** v : v)) : [0, 1], side = sideOf(), depth = depthOf(points.map(([, y]) => y), side), here = state.plan[one.name];
    const note = (value, y) => `${one.label} ${short(value, 3)}: ${y === null ? why(withValue(one, value)) : short(y)}${value === here ? ", the present value" : ""}`, pick = (value) => set(one.name, value), held = document.activeElement?.closest?.("#sense-curve") && document.activeElement.dataset.value;
    view.curve.setAttribute("aria-label", `${titleOf()} over ${one.label}. Every point is a run, and choosing one sets the setting.`);
    plot(view.curve, {
      x: { title: one.label, log: !!one.fine && one.low > 0, range: [one.low, one.high] }, y: { title: titleOf(), log, range: [bottom, top] }, table: points,
      lines: [{ name: titleOf(), color: "var(--soft)", points: points.map(([value, y]) => [value, y ?? NaN]) }, ...(band.length ? [{ name: "mean of the seeds", color: "var(--ink)", dashed: true, points: band.map(([value, , , mean]) => [value, mean]) }] : [])],
      bars: band.map(([value, least, most]) => [value, least, most]), references: [{ axis: "x", at: here, name: "now", top: true }],
      // A run without a number stands hollow at the edge, on the side of the bad ones.
      dots: points.map(([value, y]) => ({ points: [[value, y ?? (side === "high" ? bottom : top), note(value, y), y === null]], color: y === null ? "var(--ink)" : cssLight(depth(y)), radius: value === here ? 6 : 4.5, onpick: () => pick(value) })),
    });
    // The points work with the keyboard as well. They are drawn anew with every answer, and the chosen one keeps the focus.
    [...view.curve.querySelectorAll("circle[fill=transparent]")].forEach((spot, k) => {
      const [value, y] = points[k];
      for (const [name, text] of Object.entries({ tabindex: 0, role: "button", "aria-label": note(value, y), "data-value": value })) spot.setAttribute(name, text);
      spot.addEventListener("keydown", (event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); event.stopPropagation(); pick(value); } });
      if (held === String(value)) spot.focus({ preventScroll: true });
    });
  }

  /** What the picture says, in numbers. */
  function wordsOf(one, points) {
    const good = points.filter(([, y]) => y !== null), here = result(withValue(one, state.plan[one.name])), side = sideOf(), worst = points.length - good.length, parts = [];
    if (here !== undefined) parts.push(`Now ${named(one, state.plan[one.name])}: ${here === null ? why(state.plan) : short(here)}.`);
    if (good.length > 1) {
      const ordered = [...good].sort(([, a], [, b]) => (side === "high" ? b - a : a - b)), [best] = ordered, last = ordered.at(-1), [first, second] = side === "high" ? ["Highest", "lowest"] : ["Lowest", "highest"];
      parts.push(best[1] === last[1] ? `The same at all ${good.length} values.` : `${first} ${short(best[1])} at ${named(one, best[0])}, ${second} ${short(last[1])} at ${named(one, last[0])}.`);
    }
    if (worst) parts.push(`No finite value at ${points.filter(([, y]) => y === null).map(([value]) => named(one, value)).join(", ")}.`);
    const band = one.options ? [] : bandOf(one);
    if (band.length > 1) {
      const means = band.map(([, , , mean]) => mean);
      parts.push(`The mean of ${now.seeds} seeds moves by ${short(Math.max(...means) - Math.min(...means), 3)} over the range. At one value the seeds are up to ${short(Math.max(...band.map(([, low, high]) => high - low)), 3)} apart.`);
    }
    if (!one.options) parts.push("Click a point to set the value.");
    return parts.join(" ");
  }

  function drawAll() {
    const rows = everyOne().map((one) => [one, moved(one).map((value) => [value, result(withValue(one, value))])]);
    view.rows.replaceChildren(element("p", { class: "hint" }, `One setting at a time, moved by a tenth of its slider around the present values. Settings that are changed together can act differently. ${large(now.outcome.title)} now: ${short(result(state.plan))}.`), table(rows, (one) => choose(one.name)));
  }

  /**
   * Bars from the result of now to the result of every other value. All of them share one scale, and the largest effect stands on top.
   * rows: [[setting, [[value, result], ...]], ...]. pick: what a click does. single: the setting whose options are the rows
   */
  function table(rows, pick, single) {
    const base = result(state.plan), all = [base, ...rows.flatMap(([, list]) => list.map(([, y]) => y))].filter(Number.isFinite), { f, low, high } = common(all), depth = depthOf(all, sideOf()), at = (y) => 100 * ((f(y) - low) / (high - low || 1));
    const swing = ([, list]) => { const ys = [base, ...list.map(([, y]) => y)]; return list.some(([, y]) => y === null) ? Infinity : Math.max(...ys.filter(Number.isFinite).map(f)) - Math.min(...ys.filter(Number.isFinite).map(f)); };
    const line = (one, [value, y]) => {
      const from = Number.isFinite(base) ? at(base) : 0, to = Number.isFinite(y) ? at(y) : 100;
      const bar = y === undefined ? "" : element("i", { class: y === null ? "gone" : null, style: y === null ? null : `left:${Math.min(from, to)}%;width:${Math.abs(to - from)}%;background:${cssLight(depth(y))}` });
      return [element("span", { class: "value", title: one.options ? named(one, value) : null }, named(one, value)), element("span", { class: "bar", style: `--from:${from}%`, "aria-hidden": "true" }, bar), element("span", { class: "result" }, y === undefined ? "…" : y === null ? "diverges" : short(y))];
    };
    const button = (one, list, name, more) => element("button", { type: "button", ...more }, ...(name ? [element("b", {}, name)] : []), ...list.map((each) => element("span", { class: "try" }, ...line(one, each))));
    if (single) return element("div", { class: "tries" }, ...rows[0][1].map((each) => button(single, [each], null, { "data-value": each[0], "aria-pressed": String(each[0] === state.plan[single.name]), onclick: () => pick(single, each[0]) })));
    return element("div", { class: "tries" }, ...rows.sort((a, b) => swing(b) - swing(a)).map(([one, list]) => button(one, list, one.label, { "data-of": one.name, "aria-pressed": String(one.name === now.setting), title: "Shows the curve of this setting", onclick: () => pick(one) })));
  }

  /** Every slider whose curve is known wears its colours, as long as the curve is that of the present values. */
  function colour() {
    for (const one of everyOne().filter(({ options }) => !options)) {
      const bar = document.querySelector(`#setup .setting[data-name="${one.name}"] > input[type=range]`), points = state.run && now.outcome && asked.has(one.name) ? curveOf(one) : [];
      if (!bar) continue;
      const ready = points.length >= Math.min(gridOf(one).length, GRID) && points.some(([, y]) => y !== null);
      bar.classList.toggle("known", ready);
      bar.style.setProperty("--known", ready ? trackOf(one, points, sideOf()) : "");
      bar.title = ready ? `Colour: ${titleOf()}, ${sides[now.when](sideOf()).toLowerCase()}. ${colourWords(sideOf())}` : "";
    }
  }

  let shown = null;
  onTheme(() => { colour(); if (open()) draw(); });
  new ResizeObserver(() => { if (open() && view.curve.clientWidth) draw(); }).observe(host);
  return {
    colour,
    /** The run that the page shows, and its frame. */
    show(run, k) {
      if (run !== shown) {
        shown = run;
        ask_();
        soon();
        if (open()) draw();
      } else if (now.when === "shown" && open()) { draw(); colour(); }
    },
    opened() { if (state.run) change({}); },
    asked: () => [now.setting, now.outcome, now.when, now.seeds, now.all],
    recall([setting, outcome, when, seeds, all]) { Object.assign(now, { setting, outcome, when: Object.hasOwn(sides, when) ? when : "last", seeds: SEEDS.includes(seeds) ? seeds : 1, all: all === true }); },
  };
}
