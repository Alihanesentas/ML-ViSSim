// The way to the backend when there is no server: Python runs in a worker of this page.
export const SILENT = "Python could not be loaded. Check the internet connection and reload the page.";
export const WITHIN = true;

// A download can get stuck without an error. After so many milliseconds without news, Python is
// loaded from the beginning. Each further try gets twice the time, for the slowest of phones.
const PATIENCE = 40_000;

const waiting = new Map();
let worker, latest = 0, broken = false, tries = 0, silence;

export function send(path, { method = "GET", body } = {}) {
  if (broken) return Promise.reject(new Error(SILENT));
  return new Promise((done, failed) => {
    const request = { id: ++latest, path, method, body };
    waiting.set(latest, { done, failed, request });
    worker.postMessage(request);
  });
}

/** Starts Python, and hands it everything that has no answer yet. */
function launch() {
  worker = new Worker(new URL("worker.js", import.meta.url), { type: "module" });
  worker.onmessage = receive;
  worker.onerror = giveUp;
  for (const { request } of waiting.values()) worker.postMessage(request);
  watch();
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

let begun = false;
function show(doing) {
  if (doing === null) {
    begun = true;
    clearTimeout(silence);
    note.remove();
    return;
  }
  note.classList.toggle("again", begun);
  note.querySelector("strong").textContent = `${doing} …`;
  note.querySelector("small").textContent = begun
    ? "Only this once. The calculation goes on by itself."
    : "There is no server: all calculations run inside this page. The first visit loads about 11 MB, the next ones much less.";
  document.body.append(note);
}
show("Loading Python");
launch();
