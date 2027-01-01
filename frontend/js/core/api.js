// All calculations happen in Python. This file only sends requests.
import { withContext } from "./context.js";
import { SILENT, send } from "./transport.js";

export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

export async function get(path, query = {}) {
  return answer(send(`${path}?${new URLSearchParams(query)}`));
}

// With a number in front of its questions a page tells the backend which one is the last. It then stops with those before.
const PAGE = Math.random().toString(36).slice(2, 12);
let turn = 0;

/** With a `signal` the question can be taken back: its answer then never comes, and nobody has to deal with it. */
export async function post(path, body, signal, last = false) {
  return answer(send(path, {
    method: "POST",
    signal,
    headers: { "Content-Type": "application/json", ...(last ? { "X-Turn": `${PAGE}:${++turn}` } : {}) },
    body: JSON.stringify(withContext(path, body)),
  }), signal);
}

async function answer(request, signal) {
  let response;
  try {
    response = await request;
  } catch {
    if (signal?.aborted) return new Promise(() => {});
    throw new ApiError(SILENT);
  }
  const content = await response.json().catch(() => null);
  if (signal?.aborted) return new Promise(() => {});
  if (!response.ok || !content) {
    throw new ApiError(content?.error ?? `The backend answered with error ${response.status}`, response.status);
  }
  return content;
}
