// Runs the Python backend in the visitor's browser, next to the page, so that the page stays quick.
// Pyodide is Python for the browser. It checks every package it loads against a known fingerprint.
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";

const say = (doing) => postMessage({ doing });

async function start() {
  say("Loading Python");
  const [{ loadPyodide }, backend] = await Promise.all([import(`${PYODIDE}pyodide.mjs`), load("backend.zip")]);
  const python = await loadPyodide({ indexURL: PYODIDE, packages: ["numpy", "markupsafe"] });
  say("Starting the backend");
  python.unpackArchive(backend, "zip");
  const { answer } = python.pyimport("bridge");
  say(null);
  return { python, answer };
}

async function load(file) {
  const response = await fetch(new URL(file, import.meta.url));
  if (!response.ok) throw new Error(`${file} is missing`);
  return response.arrayBuffer();
}

const started = start();

async function calculate({ path, method, body }) {
  const { python, answer } = await started;
  for (let tried = null; ; ) {
    const given = answer(path, method, body), [status, content] = given.toJs();
    given.destroy();
    if (status) return { status, content };
    // The first request that needs a large package waits for it.
    if (content === tried) throw new Error(`${content} cannot be loaded`);
    tried = content;
    say(`Loading ${{ scipy: "SciPy", sklearn: "scikit-learn" }[content] ?? content}`);
    try {
      await python.loadPackagesFromImports(`import ${content}`);
    } finally {
      say(null);
    }
  }
}

// One request after the other, as Python can only do one thing at a time.
let last = started.catch(() => {});
onmessage = ({ data: { id, ...request } }) => {
  last = last.then(() => calculate(request)).then(
    (answer) => postMessage({ id, ...answer }),
    (error) => {
      console.error(error);
      postMessage({ id, failed: true });
    },
  );
};
