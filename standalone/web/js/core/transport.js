// The way to the backend when there is no server: Python runs in a worker of this page.
//
// What a page asks for when it is opened was answered beforehand by the same Python, see standalone/opening.py. So
// nobody waits before there is something to see. Python follows behind it and answers everything else.
export const SILENT = "Python could not be loaded. Check the internet connection and reload the page.";
export const WITHIN = true;

// A download can get stuck without an error. After so many milliseconds without news, Python is
// loaded from the beginning. Each further try gets twice the time, for the slowest of phones.
const PATIENCE = 40_000;
// The pictures and the first answers come first: Python waits until there was no question for so many milliseconds.
const QUIET = 700;

// ---- The first answers

/** `lab.html?page=flow` is `lab-flow`, as in standalone/opening.py. Only these parts of an address change what is asked first. */
const asked = new URLSearchParams(location.search);
const name = [location.pathname.split("/").pop().replace(/\.html$/, "") || "index", ...["page", "goal", "example"].map((one) => asked.get(one)).filter(Boolean)].join("-");
const place = (file) => new URL(`../../first/${file}`, import.meta.url);
const read = async (file) => {
  const response = await fetch(place(file));
  if (!response.ok) throw new Error(`${file} is missing`);
  return response.json();
};

/** The answers of this page. The large ones are fetched right away, but nobody waits for all of them. */
const first = read(`${name}.json`).then((all) => all.map((one) => {
  const content = one.file ? read(one.file) : Promise.resolve(one.content);
  content.catch(() => {}); // Python is asked instead
  return { ...one, content };
}), () => []);

/** Whether two requests are the same. Another processor may round the last digit of a number differently. */
function same(a, b) {
  if (typeof a === "number" && typeof b === "number") return Math.abs(a - b) <= 1e-9 * Math.max(Math.abs(a), Math.abs(b));
  if (typeof a !== "object" || typeof b !== "object" || !a || !b) return a === b;
  const keys = Object.keys(a);
  return Array.isArray(a) === Array.isArray(b) && keys.length === Object.keys(b).length && keys.every((key) => key in b && same(a[key], b[key]));
}

const given = new Set(); // the first answers that the page has got

async function known(path, body) {
  const asked = body === undefined ? null : JSON.parse(body), plain = path.replace(/\?$/, "");
  const one = (await first).find((other) => other.path === plain && same(other.body, asked));
  if (!one) return null;
  try {
    const content = structuredClone(await one.content);
    given.add(one);
    return new Response(JSON.stringify(content), { status: 200 });
  } catch {
    return null;
  }
}

// ---- Python

// Questions without an answer. Python gets one after the other, so one that is taken back before its turn costs nothing.
const waiting = new Map();
let turn = null;
let worker, latest = 0, broken = false, tries = 0, silence, quiet, caughtUp;

export async function send(path, { method = "GET", body, signal } = {}) {
  clearTimeout(quiet);
  const answer = await known(path, body);
  if (answer) {
    if (!worker) quiet = setTimeout(launch, QUIET);
    return answer;
  }
  return fromPython(path, { method, body, signal });
}

/** Asks Python, also for what is known already. */
export async function fromPython(path, { method = "GET", body, signal } = {}) {
  if (!worker) launch();
  // Python may still have to learn what the page has shown already.
  if (body && "id" in JSON.parse(body)) await caughtUp;
  return ask(path, { method, body, signal });
}

/** One request to Python. The page does not wait for a `silent` one. */
function ask(path, { method = "POST", body, silent = false, signal } = {}) {
  if (broken) return Promise.reject(new Error(SILENT));
  return new Promise((done, failed) => {
    const request = { id: ++latest, path, method, body }, back = () => failed(new DOMException("Taken back", "AbortError"));
    if (signal?.aborted) return back();
    waiting.set(request.id, { done, failed, request, silent });
    signal?.addEventListener("abort", () => { if (turn !== request.id && waiting.delete(request.id)) back(); });
    next();
    showProgress();
  });
}

/** The next question to Python, if it has nothing to do. */
function next() {
  if (turn !== null || !waiting.size) return;
  const [{ request }] = waiting.values();
  turn = request.id;
  worker.postMessage(request);
}

/** Starts Python, and hands it everything that has no answer yet. */
function launch() {
  clearTimeout(quiet);
  worker = new Worker(new URL("worker.js", import.meta.url), { type: "module" });
  worker.onmessage = receive;
  worker.onerror = giveUp;
  turn = null;
  next();
  watch();
  caughtUp ??= catchUp().catch(() => {});
}

/** Gives Python what the first answers have left behind: data, settings, trainings. */
async function catchUp() {
  const all = [...given];
  // Python answers one after the other, so these are there before any question that follows.
  const made = all.flatMap((one) => one.again ?? []).map(([path, body]) => ask(path, { body: JSON.stringify(body), silent: true }));
  await Promise.all(made);
  for (const { trains } of all) {
    if (!trains) continue;
    const [path, body] = trains;
    for (let state = "running"; state === "running" || state === "learning";) ({ state } = await (await ask(path, { body: JSON.stringify(body), silent: true })).json());
  }
}

function watch() {
  clearTimeout(silence);
  silence = setTimeout(() => {
    worker.terminate();
    tries++;
    show("That took too long. Loading Python once more");
    launch();
  }, PATIENCE * 2 ** tries);
}

function receive({ currentTarget, data }) {
  if (currentTarget !== worker) return; // a last word of one that was stopped
  // Once it runs, it is never started again: it holds the data and the trainings of the visitor.
  if (!begun) watch();
  if ("doing" in data) return show(data.doing);
  if ("arrived" in data) {
    const bar = note.querySelector("progress");
    bar.value = data.arrived;
    return bar.style.setProperty("--arrived", bar.value);
  }
  const { done, failed } = waiting.get(data.id);
  waiting.delete(data.id);
  turn = null;
  next();
  if (data.failed) {
    show(null);
    failed(new Error(SILENT));
  } else done(new Response(data.content, { status: data.status }));
}

// The worker itself could not run, as in a browser that is too old.
function giveUp() {
  broken = true;
  show(null);
  for (const { failed } of waiting.values()) failed(new Error(SILENT));
  waiting.clear();
}

// ---- What the visitor sees while Python is on its way

const note = document.createElement("div");
note.id = "loading";
note.setAttribute("role", "status");
note.innerHTML = `<i></i><div>
  <h2>See how a machine learns</h2><p>One step after the other, down a cost surface.</p>
  <strong></strong><progress max="1" value="0" aria-label="Loaded"></progress><small></small></div>`;
const style = document.createElement("link");
Object.assign(style, { rel: "stylesheet", href: new URL("../../css/loading.css", import.meta.url).href });
document.head.append(style);

let begun = false, doing = "Loading Python";
function show(now) {
  doing = now;
  if (now === null) {
    begun = true;
    clearTimeout(silence);
  }
  showProgress();
}

/** Only somebody who waits for an answer is told what Python is doing. */
function showProgress() {
  if (doing === null || ![...waiting.values()].some(({ silent }) => !silent)) return note.remove();
  note.classList.toggle("again", begun || given.size > 0);
  note.querySelector("strong").textContent = `${doing} …`;
  note.querySelector("small").textContent = begun
    ? "Only this once. The calculation goes on by itself."
    : given.size
      ? "New calculations run inside this page. That needs Python once, about 11 MB."
      : "There is no server: all calculations run inside this page. The first visit loads about 11 MB, the next ones much less.";
  if (!note.isConnected) document.body.append(note);
}
