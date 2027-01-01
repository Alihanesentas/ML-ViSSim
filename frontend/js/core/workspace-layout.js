import { element as el } from "./format.js";
import { button, read, save } from "./workspace-controls.js";

const key = "vissim.layout.1";

export function installLayout({main, header, title, close}) {
  const layout = read("localStorage", key, {});
  let persisted = JSON.stringify(layout);
  const desktop = matchMedia("(min-width:1101px)");
  const facts = main.querySelector("#facts");
  const restore = button("Show tools", () => { layout.leftOff = false; apply(); });
  restore.className = "restore-tools";
  const exit = button("Exit view", normal);
  exit.className = "exit-view";
  exit.hidden = true;
  const dock = el("aside",{class:"graph-pin", hidden:true});
  document.body.append(restore,exit,dock);
  const handles = ["left","right"].map(side => {
    const bar = el("div",{class:"resize-bar",role:"separator",tabindex:0,"aria-label":side+" panel width","aria-orientation":"vertical"});
    const width = () => (side === "left" ? header.parentElement : facts).getBoundingClientRect().width;
    function resize(px) {
      layout[side] = Math.round(Math.max(260,Math.min(innerWidth * .34,px)));
      apply();
    }
    bar.onpointerdown = e => {
      const x = e.clientX, start = width();
      bar.setPointerCapture(e.pointerId);
      bar.onpointermove = e => resize(start + (side === "left" ? 1 : -1)*(e.clientX-x));
      bar.onlostpointercapture = () => { bar.onpointermove = null; };
    };
    bar.onkeydown = e => {
      if (!["ArrowLeft","ArrowRight"].includes(e.key)) return;
      e.preventDefault(); e.stopPropagation();
      resize(width() + ((e.key === "ArrowRight") === (side === "left") ? 10 : -10));
    };
    document.body.append(bar);
    return bar;
  });
  function apply() {
    if (JSON.stringify(layout) !== persisted) {
      save("localStorage",key,layout);
      persisted = JSON.stringify(layout);
    }
    main.classList.toggle("roomy",!!layout.roomy);
    main.classList.toggle("no-settings",desktop.matches && !!layout.leftOff);
    main.classList.toggle("no-facts",desktop.matches && !!layout.rightOff);
    restore.hidden = !main.classList.contains("no-settings");
    const size = side => layout[side+"Off"] ? "0px" : Math.min(layout[side] ?? 284,Math.floor(innerWidth * .34))+"px";
    main.style.gridTemplateColumns = desktop.matches && (layout.left || layout.right || layout.leftOff || layout.rightOff)
      ? size("left")+" minmax(0,1fr)"+(facts ? " "+size("right") : "") : "";
    [header.parentElement,facts].forEach((node,i) => {
      const bar = handles[i];
      bar.hidden = !desktop.matches || !node || (i ? layout.rightOff : layout.leftOff) || !!document.body.dataset.viewMode;
      if (bar.hidden) return;
      const rect = node.getBoundingClientRect();
      Object.assign(bar.style,{top:rect.top+"px",height:rect.height+"px",left:((i ? rect.left : rect.right)-3)+"px"});
      bar.setAttribute("aria-valuemin","260");
      bar.setAttribute("aria-valuemax",Math.floor(innerWidth * .34));
      bar.setAttribute("aria-valuenow",Math.round(rect.width));
    });
  }
  window.addEventListener("resize",apply);
  if (window.ResizeObserver) {
    const observer = new window.ResizeObserver(apply);
    observer.observe(header.parentElement);
    if (facts) observer.observe(facts);
  }
  apply();

  function normal() {
    delete document.body.dataset.viewMode;
    exit.hidden = dock.hidden = true;
    dock.replaceChildren();
    if (document.fullscreenElement === document.body) document.exitFullscreen().catch(()=>{});
    apply();
    window.dispatchEvent(new Event("resize"));
  }
  function focus(mode) {
    close();
    document.body.dataset.viewMode = mode;
    if (mode !== "split") {
      dock.hidden = true;
      dock.replaceChildren();
    }
    exit.hidden = false;
    apply();
    if (mode === "full") document.body.requestFullscreen?.().catch(()=>{});
    window.dispatchEvent(new Event("resize"));
  }
  document.addEventListener("fullscreenchange",()=>{
    if (!document.fullscreenElement && document.body.dataset.viewMode === "full") normal();
  });
  function pin(chart) {
    const copy = chart.cloneNode(true);
    copy.removeAttribute("id");
    for (const node of copy.querySelectorAll("[id]")) {
      const original = node.id;
      node.id = "pin-"+original;
      for (const ref of copy.querySelectorAll("[clip-path],[fill],[stroke],[mask],[filter]")) {
        for (const attr of [...ref.attributes]) {
          if (attr.value === "url(#"+original+")") ref.setAttribute(attr.name,"url(#"+node.id+")");
        }
      }
    }
    copy.querySelector(".tip")?.remove();
    copy.querySelector("rect > title")?.parentElement.remove();
    const box = chart.getBoundingClientRect();
    if (!copy.hasAttribute("viewBox")) copy.setAttribute("viewBox",`0 0 ${box.width} ${box.height}`);
    const current = main.querySelector("#method")?.selectedOptions[0]?.textContent;
    const caption = [current || title,chart.getAttribute("aria-label"),main.querySelector("#now")?.textContent].filter(Boolean);
    dock.replaceChildren(el("strong",{},caption.join(" · ")),copy);
    dock.hidden = false;
    focus("split");
  }

  return { layout, desktop, facts, apply, focus, pin, normal, exit };
}
