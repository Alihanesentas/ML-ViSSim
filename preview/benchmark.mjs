// Measure computation only. The browser may spend additional time painting a frame.
import { performance } from "node:perf_hooks";
import { simulate } from "./regression.js";
import { seriesFor } from "../frontend/js/lab/series.js";
import { samples } from "../frontend/js/core/samples.js";
import { matchesExperiment } from "../frontend/js/core/search.js";
import { readFileSync } from "node:fs";
import { deepStrictEqual, equal } from "node:assert";

const code=readFileSync(new URL("../frontend/js/core/pages.js",import.meta.url),"utf8");
const pages=[...code.matchAll(/^    (\[".*"\]),$/gm)].map(m=>JSON.parse(m[1]));
equal(pages.length,58);
let sink=0;
function bench(label,fn,count=1){
  const measure=()=>{
    const start=performance.now();
    for(let k=0;k<count;k++) sink+=fn(k);
    return (performance.now()-start)*1000/count;
  };
  for(let i=0;i<10;i++) measure();
  const sorted=Array.from({length:51},measure).sort((a,b)=>a-b);
  console.log(label,sorted[25].toFixed(2),sorted[48].toFixed(2));
}
const config={method:"adam",steps:200,rows:90,noise:0.4,rate:0.055,seed:7};
const {frames}=simulate(config);
const series=seriesFor(frames);
const before=()=>[...new Set(frames.flatMap(f=>Object.keys(f.marks)))].map(title=>{
  const kept=frames.filter(f=>f.marks[title]!=null);
  const several=typeof kept[0].marks[title]==="object";
  const keys=several?Object.keys(kept[0].marks[title]):[title];
  return {title,several,lines:keys.map(name=>({name,points:kept.map(f=>[f.step,several?f.marks[title][name]:f.marks[title]]).filter(([,y])=>y!==null)}))};
});
deepStrictEqual(before(),series);
const lookup=samples(series[1].lines);
console.log("Microseconds per operation: median p95");
bench("Legacy chart preparation",()=>before().length,25);
bench("Cold chart preparation",()=>seriesFor(frames.slice()).length,25);
bench("Cached chart preparation",()=>seriesFor(frames).length,1000);
bench("Nearest sample",i=>lookup(i%200+0.1).rows.length,1000);
bench("Search 58 simulations",()=>pages.filter(p=>matchesExperiment("adam",p)).length,25);
bench("Train Adam, 90 samples and 200 updates",()=>simulate(config).frames.length,4);
if (!sink) throw Error("missing results");
