import { element } from "../core/format.js";

/** Any page of the site as a screen. It takes nothing from the desk and follows only its own steps. */
export const page = (name, title, address) => ({
  name, title, group: "With their own example", takes: [], size: [2, 1],
  open(host, desk) {
    host.classList.add("page");
    host.append(element("iframe", { src: `${address}${address.includes("?") ? "&" : "?"}screen=1`, title }));
    desk.say("its own example and steps");
    return { show() {} };
  },
});
