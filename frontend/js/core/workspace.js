import { matchesExperiment } from "./search.js";
import { element as el } from "./format.js";
import { button } from "./workspace-controls.js";
import { installLayout } from "./workspace-layout.js";
import { installTabs } from "./workspace-tabs.js";

export function workspace(header, pages, title) {
  const main = document.querySelector("main");
  const panel = el("dialog", {class:"desk", "aria-label":"Workspace"});
  const query = el("input",{type:"search", placeholder:"Find a command or simulation", "aria-label":"Search workspace"});
  const actions = el("div",{class:"commands"});
  const note = el("p",{role:"status"});
  const close = () => panel.close();
  panel.append(el("header",{},query,button("Close",close)),note,actions);
  const comparison = el("div",{class:"parameter-diff"});
  note.after(comparison);
  const launch = button("Tools", open);
  launch.title = "Search, save or compare experiments (Ctrl / ⌘ K)";
  launch.className = "desk-launch";
  header.append(launch);
  document.body.append(panel);
  const { layout, desktop, facts, apply, focus, pin, normal, exit } = installLayout({main,header,title,close});
  const { remember, listTabs } = installTabs({header,main,title,query,actions,note,comparison,render,open});

  const edits = [], future = [];
  const method = () => main.querySelector("#method")?.value;
  function replay(from,to,prop) {
    const entry = from.at(-1);
    if (!entry) return;
    const field = [...main.querySelectorAll(".setting input[type=number]")].find(n=>n.closest(".setting").dataset.name === entry.id && n.getAttribute("aria-label") === entry.label);
    if (method() !== entry.method || !field || field.valueAsNumber !== entry[prop === "before" ? "after" : "before"]) {
      note.textContent = "Return to the previous method to replay this change."; return;
    }
    field.value = entry[prop];
    if (!field.checkValidity()) { field.value = entry[prop === "before" ? "after" : "before"]; return; }
    to.push(from.pop());
    field.dispatchEvent(new Event("change",{bubbles:true}));
    render();
  }
  main.addEventListener("lab-edit",e=>{
    edits.push({...e.detail,method:method()});
    if (edits.length > 100) edits.shift();
    future.length = 0;
  });
  const shortcuts = {k:open, z:()=>replay(edits,future,"before"), y:()=>replay(future,edits,"after")};
  function render() {
    const term = query.value.trim().toLowerCase();
    if (term === "compare saved") {
      actions.replaceChildren();
      listTabs(term);
      if (!actions.children.length) actions.append("Save a run from this simulation first.");
      return;
    }
    actions.replaceChildren();
    function add(label,fn,extra="") {
      if (!(label+" "+extra).toLowerCase().includes(term)) return;
      actions.append(button(label,fn));
    }
    add("Save experiment tab",remember);
    add("Keyboard shortcuts",()=>{
      const select = el("select",{"aria-label":"Tools shortcut"});
      for (const letter of ["k","j","l","m"]) {
        select.append(el("option",{value:letter},"Ctrl / ⌘ + Shift + "+letter.toUpperCase()));
      }
      select.value = layout.extra ?? "k";
      note.replaceChildren("Additional Tools shortcut ",select,button("Apply",()=>{
        layout.extra = select.value;
        apply();
        note.textContent = "Saved. Ctrl / ⌘ + K also opens Tools.";
      }));
    });
    listTabs(term);
    add("Full screen",()=>focus("full"));
    add("Presentation mode",()=>focus("present"));
    if (desktop.matches) {
      for (const [side,label] of [["left","settings"],["right","measurements"]]) {
        if (side === "right" && !facts) continue;
        const flag = side+"Off";
        add((layout[flag] ? "Show " : "Hide ")+label,()=>{layout[flag]=!layout[flag];apply();close();});
      }
    }
    add(layout.roomy ? "Compact controls" : "Comfortable controls",()=>{layout.roomy=!layout.roomy; apply();close();});
    add("Reset layout",()=>{for (const k of Object.keys(layout)) delete layout[k]; apply();close();});
    for (const svg of main.querySelectorAll("#record svg, #facts svg, #stage svg")) {
      if (svg.closest("button") || svg.getBoundingClientRect().width < 90) continue;
      add("Pin and compare · "+(svg.getAttribute("aria-label") || svg.id || "Graph"),()=>pin(svg));
    }
    if (edits.length) add("Undo · ⌘/Ctrl Z",shortcuts.z);
    if (future.length) add("Redo · ⌘/Ctrl Y",shortcuts.y);
    for (const e of edits.slice().reverse()) {
      const text = e.label+"   "+e.before+" → "+e.after;
      if (text.toLowerCase().includes(term)) actions.append(el("code",{},text));
    }
    for (const page of pages) {
      const [url,name] = page;
      if (matchesExperiment(term,page)) actions.append(button(name,()=>location.assign(url)));
    }
    if (!actions.children.length) actions.append("No matching commands or experiments.");
  }
  function open() {
    if (!exit.hidden && document.body.dataset.viewMode !== "split") return;
    query.value="";
    comparison.replaceChildren();
    note.textContent="⌘ / Ctrl K · Drag a number to adjust it. Double-click to type.";
    render(); panel.showModal(); query.focus();
  }
  query.oninput=()=>{comparison.replaceChildren();render();};
  panel.addEventListener("click",e=>{
    const {top,bottom,left,right}=panel.getBoundingClientRect();
    if (e.target===panel && (e.clientX<left || e.clientX>right || e.clientY<top || e.clientY>bottom)) close();
  });
  panel.onkeydown=e=>{
    e.stopPropagation();
    if (e.target === query && e.key === "Enter" && query.value.trim()) actions.querySelector("button")?.click();
    if (["ArrowDown","ArrowUp"].includes(e.key) && (query === e.target || actions.contains(e.target))) {
      const options = [query,...actions.querySelectorAll("button")];
      const next = options.indexOf(e.target) + (e.key === "ArrowDown" ? 1 : -1);
      options[(next+options.length)%options.length].focus();
      e.preventDefault();
    }
  };
  window.addEventListener("keydown",e=>{
    if (panel.open || e.isComposing || document.querySelector("#card")) return;
    if (e.key === "Escape" && !exit.hidden) { normal(); e.stopImmediatePropagation(); return; }
    if (!(e.metaKey || e.ctrlKey) || e.altKey) return;
    const key = e.key.toLowerCase();
    if (e.shiftKey && key === layout.extra) { e.preventDefault(); e.stopImmediatePropagation(); open(); return; }
    if (key !== "k" && e.target.closest?.("input,textarea,select,[contenteditable]")) return;
    if (!Object.hasOwn(shortcuts,key)) return;
    const command = shortcuts[e.shiftKey && key === "z" ? "y" : key];
    if (command && (key === "k" || (key === "y" || e.shiftKey ? future.length : edits.length)) && (!e.shiftKey || key === "z")) {
      e.preventDefault(); e.stopImmediatePropagation(); command();
    }
  },true);
}
