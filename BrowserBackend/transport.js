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
note.innerHTML = "<i></i><p><strong></strong><span></span></p>";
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
  note.querySelector("strong").textContent = `${doing} …`;
  note.querySelector("span").textContent = begun
    ? "Only this once. The calculation goes on by itself."
    : "The whole backend runs inside this page. The first visit loads about 11 MB, later ones much less.";
  document.body.append(note);
}
show("Loading Python");
