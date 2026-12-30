// The way to the backend. The version without a server has another file in this place: standalone/web/js/core/transport.js.
export const SILENT = "The backend does not answer. Is app.py still running?";
/** Whether Python runs in this page and not in a program of its own, which is much quicker. */
export const WITHIN = false;
export const send = (path, options) => fetch(path, options);
