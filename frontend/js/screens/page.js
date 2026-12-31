import { element } from "../core/format.js";

// Of the page only its picture is shown. Its own bar of steps stays there unseen, and the desk moves it.
const ONLY = "main { display: flex !important; flex-direction: column; height: 100vh !important; min-height: 0 !important; padding: 0 !important; gap: 0 !important; } main > :not(#stage), #player, #view, #company, #places { display: none !important; } #stage { flex: 1; min-height: 0 !important; margin: 0 !important; border-radius: 0 !important; } html, body { height: 100%; min-height: 0 !important; overflow: hidden; }";

// The pages leave fixed room for their own words. In a smaller screen they are drawn at this size and shown smaller.
const LEAST = { width: 620, height: 400 };

/** Any page of the site as a screen. It takes nothing from the desk but the step. */
export const page = (name, title, address) => ({
  name, title, group: "With their own example", takes: [], time: true, free: true, size: [2, 1],
  open(host, desk) {
    let bar, shown;
    const frame = element("iframe", { src: address, title, onload: () => {
      const inside = frame.contentDocument;
      inside.head.append(Object.assign(inside.createElement("style"), { textContent: ONLY }));
      bar = inside.getElementById("time");
      const count = () => { if (Number(bar.max) > 1) { shown = null; desk.steps(Number(bar.max)); desk.again(); } };
      new MutationObserver(count).observe(bar, { attributes: true, attributeFilter: ["max"] });
      count();
    } });
    host.classList.add("page");
    host.append(frame);
    new ResizeObserver(() => {
      const { clientWidth: width, clientHeight: height } = host;
      if (!width || !height) return;
      const scale = Math.min(1, width / LEAST.width, height / LEAST.height);
      Object.assign(frame.style, { width: `${width / scale}px`, height: `${height / scale}px`, transform: `scale(${scale})` });
    }).observe(host);
    desk.say("its own example");
    return { show({ step }) {
      if (!bar || step === shown) return;
      shown = step;
      bar.value = step;
      bar.dispatchEvent(new frame.contentWindow.Event("input", { bubbles: true }));
    } };
  },
});
