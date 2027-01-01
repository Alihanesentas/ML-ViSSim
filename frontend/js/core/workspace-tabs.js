import { element as el } from "./format.js";
import { button, read, save } from "./workspace-controls.js";
import { parameters, readings, differences, namesForTabs, samePage } from "./experiments.js";

export function installTabs({header,main,title,query,actions,note,comparison,render,open}) {
  const stored = read("sessionStorage","vissim.tabs",[]);
  const tabs = Array.isArray(stored) ? stored.filter(entry => {
    if (!Array.isArray(entry) || typeof entry[0] !== "string" || typeof entry[1] !== "string") return false;
    try {
      const url = new URL(entry[1],location.href);
      return url.origin === location.origin && url.protocol === location.protocol &&
        url.pathname.startsWith(new URL(".",location.href).pathname) && url.hash.length > 1;
    } catch { return false; }
  }) : [];
  const strip = el("nav",{class:"saved-tabs","aria-label":"Saved experiments"});
  const saveButton = button("Save run",()=>{ open(); remember(); });
  saveButton.title = "Keep these settings and readings in this tab";
  const compareButton = button("Compare",()=>{
    open();
    query.value="compare saved";
    render();
    const current = tabs.findLast(([,url,snapshot]) =>
      snapshot && samePage(new URL(url,location.href),new URL(location.href)));
    if (current) compare(current[0],current[2],current[3]);
  });
  const quick = el("div",{class:"run-actions"},saveButton,compareButton);
  if (main.querySelector("#method") && main.querySelector("#scores")) {
    main.querySelector(".pages").after(quick,strip);
  } else header.after(strip);
  function restoreTabs() {
    strip.replaceChildren();
    compareButton.disabled = !tabs.some(([,url,snapshot]) =>
      snapshot && samePage(new URL(url,location.href),new URL(location.href)));
    for (const [name,url] of tabs) {
      const target = new URL(url,location.href);
      if (target.origin !== location.origin || target.protocol !== location.protocol) continue;
      const tab = button(name,()=>{
        if (target.pathname === location.pathname && target.search === location.search) {
          location.hash = target.hash;
          location.reload();
        } else location.assign(target.href);
      });
      tab.title = name;
      strip.append(tab);
    }
  }
  restoreTabs();
  function remember() {
    comparison.replaceChildren();
    if (!location.hash) { note.textContent = "No shareable settings yet. Local tables cannot be saved."; return; }
    const label = el("input",{type:"text",value:namesForTabs(tabs,title),"aria-label":"Experiment name",maxlength:60});
    note.replaceChildren(label,button("Save tab",()=>{
      if (!location.hash || document.body.getAttribute("aria-busy") === "true") {
        note.textContent = "Wait for a shareable result before saving.";
        return;
      }
      const url = new URL(location.href);
      tabs.push([label.value.trim() || title,url.pathname+url.search+url.hash,parameters(header.parentElement),readings(main)]);
      const saved = save("sessionStorage","vissim.tabs",tabs);
      restoreTabs();
      note.textContent = saved ? "Settings saved for this session. Uploaded files are excluded." : "Storage unavailable. This tab lasts until you leave the page.";
      render();
    }));
    label.onkeydown = event => {
      if (event.key === "Enter" && !event.isComposing) {
        event.preventDefault();
        label.nextElementSibling.click();
      }
    };
    label.focus();
    label.select();
  }
  function compare(name,snapshot,metrics) {
    if (document.body.getAttribute("aria-busy")==="true") {
      note.textContent="Wait for the current run to finish.";
      return;
    }
    const changed = differences(snapshot, parameters(header.parentElement));
    const current = readings(main);
    const rows = metrics ? Object.keys(metrics).filter(k=>Object.hasOwn(current,k))
      .map(k=>[k,metrics[k],current[k]]) : [];
    comparison.replaceChildren();
    note.textContent = "Compared with "+name;
    function tableFor(label, entries) {
      const columns = [label,"Saved","Current"].map(text=>el("th",{scope:"col"},text));
      const table = el("table",{},el("thead",{},el("tr",{},...columns)));
      const body = el("tbody");
      for (const [key, saved, now] of entries) {
        body.append(el("tr",{},el("th",{scope:"row"},key),el("td",{},String(saved)),el("td",{},String(now))));
      }
      table.append(body);
      comparison.append(table);
    }
    if (metrics?.Position && current.Position && current.Position !== metrics.Position) {
      comparison.append(el("p",{class:"step-warning"},"Different steps selected. Match the timeline positions for a like-for-like comparison."));
    }
    if (rows.length) tableFor("Reading",rows);
    if (changed.length) tableFor("Changed controls",changed);
    else comparison.append(el("p",{},"Method and numeric controls match."));
    comparison.scrollIntoView({block:"nearest"});
  }

  function listTabs(term) {
    tabs.forEach(([name,url,snapshot,metrics],i)=>{
      if (!(name+" compare saved").toLowerCase().includes(term)) return;
      if (term === "compare saved" && !samePage(new URL(url,location.href),new URL(location.href))) return;
      actions.append(el("div",{class:"exp-tab"},button(name,()=>strip.children[i]?.click()),
        ...(snapshot && samePage(new URL(url,location.href),new URL(location.href))
          ? [button("Compare",()=>compare(name,snapshot,metrics))] : []),
        button("Remove",()=>{
          comparison.replaceChildren();
          tabs.splice(i,1);
          save("sessionStorage","vissim.tabs",tabs);
          restoreTabs();
          render();
        })));
    });
  }
  return {remember,listTabs};
}
