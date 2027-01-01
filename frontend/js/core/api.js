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

export async function post(path, body) {
  return answer(send(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(withContext(path, body)),
  }));
}

async function answer(request) {
  let response;
  try {
    response = await request;
  } catch {
    throw new ApiError(SILENT);
  }
  const content = await response.json().catch(() => null);
  if (!response.ok || !content) {
    throw new ApiError(content?.error ?? `The backend answered with error ${response.status}`, response.status);
  }
  return content;
}
