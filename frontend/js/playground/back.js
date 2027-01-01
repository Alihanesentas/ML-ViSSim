// The way back of a phone. Whoever presses it wants what lies over the desk to go, and not to leave the page.
import { phone } from "../screens/phone.js";

/**
 * layers: [{ open(), close() }], the uppermost first. kept(): writes the address again, because the entry one comes back to has an older one.
 * Gives a function to call whenever one of them may have opened or closed.
 */
export function backCloses(layers, kept) {
  let guarded = false, before = false;
  addEventListener("popstate", () => {
    if (!guarded) return;
    guarded = false;
    const top = layers.find((one) => one.open());
    // Everything had been closed by its own button, so this press was meant for the page.
    if (!top) return void history.back();
    top.close();
    kept();
  });
  return () => {
    const now = phone.matches && layers.some((one) => one.open());
    // What is open from the start, like a simulation somebody has followed a link to, is left the way one came.
    if (now && !before && !guarded && navigator.userActivation?.isActive) { guarded = true; history.pushState(null, "", location.href); }
    before = now;
  };
}
