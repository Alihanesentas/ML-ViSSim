// Keep a readable first frame even in attachment viewers without script support.
import {lab, simulate} from "./regression.js";
const options = Object.fromEntries(lab.settings.map(s=>[s.name,s.value]));
const run=simulate({...options,method:"gd"});
const frame=run.frames.at(-1);
const x=u=>350+145*u, y=v=>230-77*v;
const dots=run.layers[0].at.map(([u,v])=>`<circle cx="${x(u)}" cy="${y(v)}" r="4.5"/>`).join("");
const path=run.layers.at(-1).paths[0].map(([u,v])=>[x(u),y(v)].join(",")).join(" ");
const loss=run.frames.map(f=>[60+f.step*7.25,566-95*f.marks["Mean squared error"]/run.frames[0].marks["Mean squared error"]].join(",")).join(" ");
console.log(`<section id="first-frame" style="position:fixed;inset:0;z-index:1000;overflow:auto;background:#101012;color:#eee;font:16px Barlow,system-ui;padding:clamp(12px,4vw,48px)">
<div style="max-width:920px;margin:auto">
<div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap">
<strong>ML-ViSSim &nbsp; / &nbsp; Linear regression</strong><span>Step 80 of 80 &nbsp;·&nbsp; MSE ${frame.scores[0][0]}</span></div>
<p style="background:#29292c;padding:14px;line-height:1.5">Bu önizleme son adımı gösteriyor. Deneyi çalıştırmak için HTML dosyasını indirip Safari veya Chrome’da aç.</p>
<svg viewBox="0 0 700 600" style="width:100%;max-height:72vh" role="img" aria-label="Fitted line and mean squared error">
<g stroke="#323235">${Array.from({length:9},(_,i)=>`<path d="M60 ${50+i*45}h580 M${60+i*72.5} 50v360"/>`).join("")}</g>
<g fill="#ddd" font-size="16"><text x="60" y="26">Gradient descent · ${frame.say}</text><text x="60" y="450">Mean squared error</text><text x="60" y="590">0</text><text x="620" y="590">80</text></g>
<polyline points="${path}" stroke="#569beb" stroke-width="3" fill="none"/><g fill="#ff903e">${dots}</g>
<polyline points="${loss}" stroke="#569beb" stroke-width="3" fill="none"/></svg></div></section>`);
