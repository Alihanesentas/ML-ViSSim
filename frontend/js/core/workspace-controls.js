import { element as el } from "./format.js";

export const button = (label, onclick) => el("button", {type:"button", onclick}, label);
export function read(store, name, fallback) {
  try { return JSON.parse(window[store].getItem(name)) ?? fallback; } catch { return fallback; }
}
export function save(store, name, value) {
  try { window[store].setItem(name, JSON.stringify(value)); return true; } catch { return false; }
}
