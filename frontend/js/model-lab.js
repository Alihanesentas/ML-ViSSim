// Scratch: a drawing of the model laboratory with numbers from proto.py. Not for main.
import { drawing, element, short } from "./core/format.js";
import { plot } from "./core/plot.js";
import { read } from "./playground/boxes.js";
import { draw } from "./playground/draw.js";
const q = new URLSearchParams(location.search), view = q.get("view") ?? "test", which = q.get("data") ?? "wave";
if (q.get("light")) document.documentElement.dataset.theme = "light";
const get = (n) => fetch(`lab/${n}.json`).then((r) => r.json());
const [test, extra] = await Promise.all([get(`${which}_tuned`), get("why")]).then(([a, b]) => [a[`${which}_tuned`], b]);
const main = document.querySelector("main"), E = element, S = drawing, wave = which === "wave", phone = innerWidth < 700;
const OWN = "var(--run-1)", RIVAL = "var(--run-2)";
const f = (v, d = 3) => (wave ? v.toFixed(d) : v.toFixed(1)).replace("-", "−");
const mean = (l) => l.reduce((a, b) => a + b, 0) / l.length, sd = (l) => Math.sqrt(l.reduce((a, b) => a + (b - mean(l)) ** 2, 0) / (l.length - 1));
const all = test.labels.map((label, k) => ({ label, k, errors: test.errors[k], mean: mean(test.errors[k]), sd: sd(test.errors[k]), against: test.against[k] }));
const own = all[0], guess = all[1], sorted = [...all].sort((a, b) => a.mean - b.mean), chosen = all.find((a) => a.label === (wave ? "Gradient boosting" : "Linear regression"));
const judged = ({ against: a }) => (!a ? "" : a.low > 0 ? "worse" : a.high < 0 ? "better" : "no clear difference");
const formula = wave ? "a * exp(-b * x) * sin(c * x + d)" : "w0 + w1*bmi + w2*bp + w3*s5 + w4*sex + w5*s3 + w6*bmi*bp";
const rivals = test.labels.slice(1);

// ---- What all screens share
const line = (name, value, pick) => E("div", { class: `line-of${pick ? " pick" : ""}` }, E("span", {}, name), E("b", {}, value));
const sw = (names, on) => E("div", { class: "switch" }, ...names.map((n) => E("label", {}, E("input", { type: "radio", checked: n === on }), E("span", {}, n))));
const setup = E("form", { id: "setup" },
  E("header", {}, E("h1", {}, "ML-ViSSim"), E("button", { type: "button", id: "theme" }, S("svg", { viewBox: "0 0 24 24" }, S("path", { d: "M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18" }), S("path", { class: "half", d: "M12 3a9 9 0 0 1 0 18z" }))), E("button", { type: "button" }, "Tour")),
  E("nav", { class: "pages" }, E("div", { class: "head" }, E("span", {}, "Playground"), E("small", {}, "all 58"))),
  E("fieldset", {}, E("legend", {}, "Data"), sw(["From a rule", "Own table"], wave ? "From a rule" : "Own table"), wave ? line("Rows", "300") : line("Table", "diabetes.csv"), wave ? line("Noise", "0.12") : line("Rows, columns", "442, 10"), ...(wave ? [] : [line("Target y", "target", true)])),
  E("fieldset", {}, E("legend", {}, "Compare with"), ...rivals.map((n, k) => E("div", { class: "rival on" }, E("i", { class: "box" }), n, ...(k === 0 ? [E("small", {}, "always there")] : []))), line("Their settings", "tuned per split", true)),
  E("fieldset", {}, E("legend", {}, "Test"), line("Parts × rounds", "5 × 4"), line("Hold back", "random rows", true), line("Starts per split", wave ? "3" : "1"), line("Rows locked for the end", "none"), E("button", { type: "button", class: "go" }, "Run again"), E("p", { class: "hint" }, "20 splits, 10 models.")));
const bench = (mode) => E("section", { id: "bench" }, E("div", { class: "modes" }, ...["Build", "Test", "Code"].map((m) => E("span", { class: m === mode ? "on" : "" }, m))),
  E("div", { id: "small-formula" }, E("span", { style: "display:flex;align-items:center" }, E("span", { class: "front" }, "p ="), draw(read(formula)[0])), E("small", {}, `${wave ? 4 : 7} weights`)));
const run = (color, m, more) => E("div", { class: "run", style: `--run:${color}` }, E("div", { class: "top" }, E("i", { class: "dot" }), m.label), E("div", { class: "value" }, f(m.mean), " ", E("small", {}, "error on unseen rows")), E("dl", {}, ...more.flatMap(([a, b]) => [E("dt", {}, a), E("dd", {}, b)])));
const facts = (...c) => E("aside", { id: "facts" }, ...c), stage = (...c) => E("section", { id: "stage" }, ...c);
const record = (tabs, on, ...c) => E("section", { id: "record" }, E("div", { class: "tabs" }, ...tabs.map((t) => E("button", { type: "button", "aria-selected": String(t === on) }, t))), E("div", { role: "tabpanel" }, ...c));
const TABS = ["Difference per split", "Starts", "Error by place", "Rows missed most", "All numbers"];

// ---- The rows of the test
function rows(svg) {
  const W = svg.clientWidth, H = svg.clientHeight, left = phone ? 150 : 186, right = phone ? 14 : 268, top = 26, bottom = 40, step = (H - top - bottom) / sorted.length;
  const most = Math.max(...all.flatMap((a) => a.errors)), least = wave ? 0 : 40, high = Math.min(most, guess.mean * 1.45), x = (v) => left + ((Math.min(v, high) - least) / (high - least)) * (W - left - right);
  const t = (X, Y, s, c = "", a = "start") => S("text", { x: X, y: Y, class: c, "text-anchor": a }, s), out = [];
  const ticks = wave ? [0, 0.2, 0.4, 0.6, 0.8] : [40, 50, 60, 70, 80, 90];
  for (const v of ticks.filter((v) => v <= high)) out.push(S("line", { x1: x(v), x2: x(v), y1: top, y2: H - bottom, stroke: "var(--grid)" }), t(x(v), H - bottom + 18, String(v), "", "middle"));
  out.push(t(W - right, H - 6, "Root mean squared error, lower is better", "word", "end"));
  if (!phone) out.push(t(W - right + 22, 14, "Mean ± spread"), t(W, 14, "Against yours", "", "end"));
  sorted.forEach((m, i) => {
    const y = top + step * (i + 0.5), mine = m === own, c = mine ? OWN : m === chosen ? RIVAL : "var(--soft)", says = judged(m);
    if (mine) out.push(S("rect", { x: 0, y: y - step / 2 + 2, width: W, height: step - 4, fill: "color-mix(in srgb, var(--run-1) 9%, transparent)" }));
    out.push(t(8, y + 4.5, phone ? m.label.replace("Support vector machine", "Support vector m.").replace(", 32 + 32", "") : m.label, mine ? "strong" : "word"));
    m.errors.forEach((e, k) => out.push(S("circle", { cx: x(e), cy: y + (((k * 7) % 5) - 2) * Math.min(3.2, step / 9), r: 3, fill: c, opacity: mine || m === chosen ? 0.75 : 0.5 })));
    out.push(S("line", { x1: x(m.mean), x2: x(m.mean), y1: y - step * 0.34, y2: y + step * 0.34, stroke: "var(--strong)", "stroke-width": 2.5 }));
    if (!phone) out.push(t(W - right + 22, y + 4.5, `${f(m.mean)} ± ${f(m.sd)}`, "word"), t(W, y + 4.5, mine ? "" : says, says === "no clear difference" ? "" : "word", "end"));
  });
  svg.replaceChildren(...out);
}
/** Rival minus own for every split, and the interval that counts. */
function splitsOf(svg) {
  const W = svg.clientWidth, H = svg.clientHeight, d = chosen.errors.map((e, k) => e - own.errors[k]), a = chosen.against, all2 = [...d, a.low, a.high, 0], lo = Math.min(...all2), hi = Math.max(...all2), top = 24, bottom = 12, left = 64, y = (v) => top + ((hi - v) / (hi - lo)) * (H - top - bottom), end = phone ? 126 : 190, w = (W - left - end) / 20, pad = phone ? 1 : 4, out = [];
  const t = (X, Y, s, c = "", an = "start") => S("text", { x: X, y: Y, class: c, "text-anchor": an }, s);
  out.push(t(0, 14, phone ? "Its error minus yours. Above 0 yours is better." : `Error of ${chosen.label.toLowerCase()} minus yours, on the same rows. Above 0 yours is better.`, "word"));
  for (const v of [hi, 0, ...(lo < -0.15 * hi ? [lo] : [])]) out.push(t(left - 10, y(v) + 4, f(v), "", "end"));
  out.push(S("line", { x1: left, x2: W, y1: y(0), y2: y(0), stroke: "var(--line)" }));
  d.forEach((v, k) => out.push(S("rect", { x: left + k * w + pad, y: Math.min(y(0), y(v)), width: w - 2 * pad, height: Math.max(1, Math.abs(y(v) - y(0))), fill: v > 0 ? OWN : RIVAL, opacity: 0.85 })));
  const X = W - end + 16;
  out.push(S("line", { x1: X, x2: X, y1: y(a.high), y2: y(a.low), stroke: "var(--ink)", "stroke-width": 2 }), ...[a.high, a.low].map((v) => S("line", { x1: X - 6, x2: X + 6, y1: y(v), y2: y(v), stroke: "var(--ink)", "stroke-width": 2 })), S("circle", { cx: X, cy: y(a.mean), r: 5, fill: "var(--ink)" }));
  out.push(t(X + 12, y(a.mean) - 4, `mean ${f(a.mean)}`, "word"), t(X + 12, y(a.mean) + 13, `${f(a.low)} to ${f(a.high)}`));
  svg.replaceChildren(...out);
}
const wins = chosen.against.wins, a = chosen.against, clear = all.slice(1).filter((m) => judged(m) === "worse").length;
const verdict = E("div", { class: "verdict" }, E("p", { class: "big" }, clear === rivals.length ? "Your model is the best here." : own === sorted[0] ? `Lowest error. Clearly ahead of ${clear} of ${rivals.length}.` : `Not the best here: ${sorted[0].label.toLowerCase()} is ahead.`));

if (view === "test") {
  const svg = S("svg", { class: "own" }), below = S("svg", { class: "own", style: "flex:1;width:100%;min-height:0" });
  const words = E("ul", { class: "notes" }, ...(wave
    ? [["", "The support vector machine comes as close, but its answer is no formula."], ["", "The noise in the data is 0.12. On average no model gets below that."], ["", `${extra.starts.cost.filter((c) => c < 1.05 * Math.min(...extra.starts.cost)).length} of ${extra.starts.cost.length} random starts end at the same answer.`]]
    : [["bad", `The gap to linear regression can be luck: the interval contains 0.`], ["", "442 rows. Twice as many would make the interval about a third narrower."], ["bad", "Third model you test on this table. The more you try, the better the best one looks by chance."]]).map(([c, s]) => E("li", { class: c }, s)));
  main.replaceChildren(setup, bench("Test"), stage(E("div", { class: "plate" }, E("h2", {}, "Error on rows the models have not seen"), E("p", { class: "hint" }, "A dot is one split, the line is the mean. Every model gets the same 20 splits."), svg)),
    facts(verdict, run(OWN, own, [["Spread over the splits", `± ${f(own.sd)}`], ["Weights", wave ? "4" : "7"]]), run(RIVAL, chosen, [["Higher than yours by", f(a.mean)], ["95 % interval", `${f(a.low)} to ${f(a.high)}`], ["Yours is better in", `${wins} of 20 splits`]]), E("h2", {}, "What to know about this test"), words),
    record(TABS, TABS[0], below));
  rows(svg); splitsOf(below);
}
if (view === "why") {
  const w = extra.why, k = Number(q.get("step") ?? 40), tree = Number(q.get("tree") ?? 13), left = S("svg", { class: "plot", id: "p1" }), right = S("svg", { class: "plot", id: "p2" }), below = S("svg", { class: "plot", id: "p3" });
  const shown = (svg, ys, color, name) => plot(svg, { x: { title: "x", range: [0, 8] }, y: { title: "y", range: [-1.7, 2.1] }, dots: [{ points: w.x.map((x, i) => [x, w.y[i]]), color: "var(--soft)", radius: 2.6 }], lines: [{ name: "true", color: "var(--soft)", points: w.line.map((x, i) => [x, w.clean[i]]), faded: 0.45 }, { name, color, points: w.line.map((x, i) => [x, ys[i]]) }] });
  // Error by place, from the test itself.
  const parts = 16, by = (k2) => Array.from({ length: parts }, (_, p) => { const some = w.x.map((x, i) => [x, test.off[k2][i]]).filter(([x]) => x >= (8 * p) / parts && x < (8 * (p + 1)) / parts); return some.length ? [(8 * (p + 0.5)) / parts, Math.sqrt(mean(some.map(([, e]) => e * e)))] : null; }).filter(Boolean);
  const sq = (k2, lo, hi) => w.x.reduce((s, x, i) => (x >= lo && x < hi ? s + test.off[k2][i] ** 2 : s), 0), gap = sq(chosen.k, 0, 9) - sq(0, 0, 9), first = (sq(chosen.k, 0, 3) - sq(0, 0, 3)) / gap;
  const names = ["a", "b", "c", "d"], weights = w.weights[k];
  main.replaceChildren(setup, bench("Test"), stage(E("div", { class: "plate" }, E("h2", {}, "How each of them learns"), E("p", { class: "hint" }, "Both see the same 300 rows. The pale line is the rule that made them."),
    E("div", { class: "pair-of" }, E("div", {}, E("h3", { style: `--run:${OWN}` }, E("i", { class: "dot" }), "Your model", E("small", {}, `step ${k} of 300`)), left), E("div", {}, E("h3", { style: `--run:${RIVAL}` }, E("i", { class: "dot" }), "Gradient boosting", E("small", {}, `tree ${tree} of 100`)), right))),
    E("div", { id: "player" }, E("button", { id: "reset" }, S("svg", { viewBox: "0 0 24 24" }, S("path", { d: "M6 5v14M19 5 9 12l10 7z" }))), E("button", {}, S("svg", { viewBox: "0 0 24 24" }, S("path", { d: "m14 6-6 6 6 6" }))), E("button", { id: "play" }, S("svg", { viewBox: "0 0 24 24" }, S("path", { id: "play-icon", d: "M7 4v16l13-8z" }))), E("button", {}, S("svg", { viewBox: "0 0 24 24" }, S("path", { d: "m10 6 6 6-6 6" }))), E("input", { type: "range", id: "time", min: 0, max: 300, value: k, style: `--fill:${k / 3}%` }), E("output", { id: "now" }, `${Math.round(k / 3)} % of the training`))),
    facts(E("div", { class: "verdict" }, E("p", { class: "big" }, `${Math.round(100 * first)} % of the difference lies between x = 0 and 3.`), E("p", { class: "hint" }, `Only ${Math.round((100 * w.x.filter((x) => x < 3).length) / w.x.length)} % of the rows lie there. The wave is at its steepest, and boosting answers with flat stairs.`)),
      E("h2", {}, "Your model at this step"), E("dl", {}, ...names.flatMap((n, i) => [E("dt", {}, n), E("dd", {}, short(weights[i], 4))])), E("h2", { style: "margin-top:18px" }, "Error on unseen rows"), E("dl", {}, E("dt", {}, "Your model"), E("dd", {}, f(own.mean)), E("dt", {}, chosen.label), E("dd", {}, f(chosen.mean)), E("dt", {}, "Noise in the data"), E("dd", {}, "0.120"))),
    record(TABS, TABS[2], E("div", { class: "keys" }, E("span", { style: `--run:${OWN}` }, E("i"), "Your model"), E("span", { style: `--run:${RIVAL}` }, E("i"), "Gradient boosting")), below));
  shown(left, w.own[k], OWN, "Your model"); shown(right, w.boost[tree], RIVAL, "Gradient boosting");
  plot(below, { x: { title: "x", range: [0, 8] }, y: { title: "Error on unseen rows" , range: [0, Math.max(...by(chosen.k).map(([, v]) => v)) * 1.08] }, lines: [{ name: "Gradient boosting", color: RIVAL, points: by(chosen.k) }, { name: "Your model", color: OWN, points: by(0) }] });
}
if (view === "code") {
  const b = extra.why.best, n = (v) => Number(v.toPrecision(6)), html = `<span class="c"># Your model from the Playground, trained on all 300 rows.</span>
import pandas as pd
import torch

WEIGHTS = {<span class="s">"a"</span>: <span class="n">${n(b[0])}</span>, <span class="s">"b"</span>: <span class="n">${n(b[1])}</span>, <span class="s">"c"</span>: <span class="n">${n(b[2])}</span>, <span class="s">"d"</span>: <span class="n">${n(b[3])}</span>}

class Model(torch.nn.Module):
    def __init__(self, a, b, c, d):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor([a, b, c, d], dtype=torch.float64))

    def forward(self, x):
        a, b, c, d = self.w
        return a * torch.exp(-b * x) * torch.sin(c * x + d)

def cost(model, x, y):
    return ((model(x) - y) ** <span class="n">2</span>).mean()

def train(x, y):
    model = Model(a=<span class="n">1</span>, b=<span class="n">0.1</span>, c=<span class="n">1.7</span>, d=<span class="n">0</span>)
    lbfgs = torch.optim.LBFGS(model.parameters(), max_iter=<span class="n">100</span>, line_search_fn=<span class="s">"strong_wolfe"</span>)
    def closure():
        lbfgs.zero_grad()
        now = cost(model, x, y)
        now.backward()
        return now
    lbfgs.step(closure)
    return model

<span class="c"># The same 20 splits as on the page. This prints ${own.mean.toFixed(4)}, as the page says.</span>
rows = pd.read_csv(<span class="s">"rows.csv"</span>)
x, y = torch.tensor(rows.x), torch.tensor(rows.y)
errors = []
for k in range(<span class="n">20</span>):
    held = torch.tensor(rows[f<span class="s">"round_{k // 5}"</span>] == k % <span class="n">5</span>)
    errors.append(cost(train(x[~held], y[~held]), x[held], y[held]) ** <span class="n">0.5</span>)
print(round(float(sum(errors) / <span class="n">20</span>), <span class="n">4</span>))`, pre = E("pre", { class: "code" }); pre.innerHTML = html;
  const cell = (t) => E("td", {}, t);
  main.replaceChildren(setup, bench("Code"), stage(E("div", { class: "plate" }, E("div", { style: "display:flex;align-items:center;gap:18px" }, sw(["PyTorch", "NumPy", "scikit-learn"], "PyTorch"), E("span", { style: "flex:1" }), E("button", { type: "button" }, "Copy"), E("button", { type: "button", class: "go", style: "width:auto;margin:0" }, "Download notebook")), pre)),
    facts(E("h2", {}, "In the download"), E("ul", { class: "notes" }, ...["model.ipynb, runs in Jupyter and Google Colab", "model.py, the model alone", "rows.csv, the rows and the number of their split"].map((s) => E("li", {}, s))), E("h2", { style: "margin-top:18px" }, "Trained on"), sw(["All rows", "One split"], "All rows"), E("dl", {}, ...["a", "b", "c", "d"].flatMap((m, i) => [E("dt", {}, m), E("dd", {}, short(b[i], 6))]))),
    record(["Numbers the file has to reach"], "Numbers the file has to reach", E("div", { class: "scroll" }, E("table", {}, E("thead", {}, E("tr", {}, ...["Model", "Error on unseen rows", "Spread", "First split", "Last split"].map((h) => E("th", {}, h)))), E("tbody", {}, ...[own, ...sorted.filter((m) => m !== own).slice(0, 3)].map((m) => E("tr", {}, cell(m.label), cell(m.mean.toFixed(6)), cell(m.sd.toFixed(6)), cell(m.errors[0].toFixed(6)), cell(m.errors[19].toFixed(6)))))))));
}
if (view === "layers") {
  const L = [["Input", "10", "", 0], ["Dense", "64", "ReLU", 704], ["Dropout", "0.1", "", 0], ["Dense", "64", "ReLU", 4160], ["Output", "1", "", 65]], most = 4160;
  main.style.cssText = "display:block;padding:14px;height:auto!important";
  main.replaceChildren(E("section", { id: "bench", style: "display:block;padding:12px 16px 16px" }, E("div", { style: "display:flex;gap:28px;align-items:center;margin-bottom:10px" }, E("div", { class: "modes" }, ...["Build", "Test", "Code"].map((m, k) => E("span", { class: k ? "" : "on" }, m))), E("span", { style: "flex:1" }), sw(["Symbols", "Text", "Layers"], "Layers")),
    E("div", { class: "stack-of" }, ...["", "Layer", "Size", "Activation", "Weights", ""].map((h) => E("div", { class: "h" }, h)), ...L.flatMap(([a1, b1, c1, n1], k) => [E("div", { class: "num", style: "color:var(--soft)" }, String(k + 1)), E("div", {}, a1), E("div", { class: "num f" }, b1), E("div", { class: c1 ? "f" : "" }, c1), E("div", { class: "num" }, n1 ? E("span", { style: "display:flex;align-items:center;gap:10px;width:100%" }, E("i", { class: "bars", style: `width:${(70 * n1) / most}%` }), n1.toLocaleString("en")) : ""), E("div", {}, k && k < 4 ? E("button", { class: "remove", type: "button" }, S("svg", { viewBox: "0 0 24 24" }, S("path", { d: "M6 6l12 12M18 6 6 18" }))) : "")])),
    E("div", { style: "display:flex;gap:12px;align-items:center;margin-top:14px" }, E("button", { type: "button" }, "Add a layer"), E("span", { class: "hint", style: "margin:0" }, "4,929 weights. Learns on the graphics card; without one, the page says so and offers a smaller network."))));
}
document.body.dataset.ready = "1";
