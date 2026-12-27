// The way to the backend when there is no server: Python runs in a worker of this page.
export const SILENT = "Python could not be loaded. Check the internet connection and reload the page.";

const worker = new Worker(new URL("worker.js", import.meta.url), { type: "module" });
const waiting = new Map();
let latest = 0, broken = false;

export function send(path, { method = "GET", body } = {}) {
  if (broken) return Promise.reject(new Error(SILENT));
  return new Promise((done, failed) => {
    waiting.set(++latest, { done, failed });
    worker.postMessage({ id: latest, path, method, body });
  });
}

worker.onmessage = ({ data }) => {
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
};

// The worker itself could not run, as in a browser that is too old.
worker.onerror = () => {
  broken = true;
  show(null);
  for (const { failed } of waiting.values()) failed(new Error(SILENT));
  waiting.clear();
};

// ---- What the visitor sees while Python is on its way

const note = document.createElement("div");
note.id = "loading";
note.setAttribute("role", "status");
note.innerHTML = `<i></i><div>
  <h2>See how a machine learns</h2><p>One step after the other, down a cost surface.</p>
  <strong></strong><progress max="1" value="0" aria-label="Loaded"></progress><small></small></div>`;
const style = document.createElement("link");
Object.assign(style, { rel: "stylesheet", href: new URL("loading.css", import.meta.url).href });
document.head.append(style);

let begun = false;
function show(doing) {
  if (doing === null) {
    begun = true;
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
