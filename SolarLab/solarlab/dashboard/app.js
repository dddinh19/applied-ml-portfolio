"use strict";
const $ = id => document.getElementById(id);
const {summary:s, rows, pairs, rejected, maps, demo} = JSON.parse($("data").textContent);
const colors = ["#007a72", "#cc692e", "#5459bb", "#a53a72", "#246496", "#8c7324"];
const unique = a => [...new Set(a)].sort();
const fmt = (n,d=2) => Number.isFinite(n) ? n.toFixed(d) : "—";
const pct = (n,d=2) => Number.isFinite(n) ? fmt(n,d)+"%" : "—";
const esc = x => String(x).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
const badge = d => `<span class="tag ${d}">${d}</span>`;
const cells = unique(rows.map(r=>r.cell_id)), dates = unique(rows.map(r=>r.meas_time));
const reasons = rows.flatMap(r => r.decision === "REVIEW" ? r.reasons.split(" | ") : []);
const freq = unique(reasons).map(k=>[k,reasons.filter(x=>x===k).length]).sort((a,b)=>b[1]-a[1]);
const metricOptions = {
 Pmax_mW_cm2:["Peak power","mW/cm²",1], FF:["Fill factor","%",100],
 Voc_V:["Open-circuit voltage","V",1], Jsc_mA_cm2:["Short-circuit current","mA/cm²",1],
 PCE_pct:["Efficiency","%",1], rs_ohm_cm2:["Fitted series resistance","Ω·cm²",1],
 rsh_ohm_cm2:["Fitted shunt resistance","Ω·cm²",1], pmax_change_pct:["Change from baseline","%",1]
};
function options(id, entries, chosen) {
 const target=$(id);
 target.replaceChildren(...entries.map(x=>Array.isArray(x)?new Option(x[1],x[0]):new Option(x,x)));
 if(chosen!==undefined) target.value=chosen;
}
function legend(id, series) {
 $(id).innerHTML=series.map(l=>`<span><i style="--color:${l.color};border-top-style:${l.dash?'dashed':'solid'}"></i>${esc(l.name)}</span>`).join("");
}
const summaryCards=[
 ["Measurements", s.n_scans, `${s.n_points.toLocaleString("en-US")} paired V and J samples`],
 ["FOR / REV comparisons", `${s.n_compared_pairs} / ${s.n_pairs}`, `${s.n_pairs-s.n_complete_pairs} missing a direction`],
 ["Fits with status OK", `${s.n_fits} / ${s.n_scans}`,"Single-diode model"],
 ["Flagged for review",s.decisions.REVIEW,`${s.decisions.PASS} pass · ${s.decisions.FAIL} fail · ${s.n_rejected} rejected`]
];
$("stats").innerHTML=summaryCards.map(([k,v,n])=>`<div><label>${k}</label><strong>${v}</strong><small>${n}</small></div>`).join("");
$("tag").textContent=s.hzb_dataset ? "HZB   /   Outdoor aging study" : "J–V   /   Measurement batch";
$("scope").textContent=`${s.n_cells} cells  ·  ${s.n_dates} measurement dates  ·  ${dates[0]} to ${dates.at(-1)}  ·  `+
  (s.irradiance_mW_cm2==null?"Irradiance unknown":`${s.irradiance_mW_cm2} mW/cm² (${s.irradiance_source})`);
$("reviewCount").textContent=`${s.decisions.REVIEW} scans`;
$("flags").innerHTML=freq.map(([r,n],i)=>`<button data-filter="${i}" class="trigger"><span class="row"><span>${esc(r.replaceAll("_"," "))}</span><b>${n}</b></span><span class="track"><i style="width:${100*n/s.n_scans}%"></i></span></button>`).join("")||"No review rules triggered.";
$("flags").onclick=e=>{
 const b=e.target.closest("button"); if(!b) return;
 $("reason").value=freq[b.dataset.filter][0]; $("decision").value="REVIEW"; $("device").value="";
 register(); $("register").scrollIntoView();
};
function chart(id, lines, unit, trend=false, marks=[]) {
 const w=$(id).clientWidth<480?440:700, h=w===440?300:268;
 const x0=58,x1=w-17,y0=21,y1=h-39;
 const points=lines.flatMap(l=>l.points).filter(p=>Number.isFinite(p[1]));
 if(!points.length){ $(id).textContent="No usable data for this selection."; return; }
 let loX=Infinity,hiX=-Infinity,lo=Infinity,hi=-Infinity;
 for(const [x,y] of points){loX=Math.min(loX,x); hiX=Math.max(hiX,x); lo=Math.min(lo,y); hi=Math.max(hi,y);}
 if(loX===hiX){loX-=1;hiX+=1;}
 if(!trend){lo=Math.min(lo,0);hi=Math.max(hi,0);}
 const span=hi-lo||Math.max(.01,Math.abs(hi)*.1);
 lo-=.08*span;hi+=.08*span;
 const x=t=>x0+(t-loX)/(hiX-loX)*(x1-x0),y=t=>y1-(t-lo)/(hi-lo)*(y1-y0);
 const text=(a,b,t,anchor="middle")=>`<text text-anchor="${anchor}" x="${a}" y="${b}">${esc(t)}</text>`;
 let svg=`<svg viewBox="0 0 ${w} ${h}" class="plot" role="img" aria-label="${esc(unit)}">`;
 for(let k=0;k<=4;k++){
   const v=lo+(hi-lo)*k/4;
   svg+=`<path d="M${x0},${y(v)}H${x1}" stroke="#dfe7e8"/>`+text(x0-9,y(v)+4,fmt(v,span>=100?0:span>=5?1:span>=.1?2:3),"end");
 }
 if(lo<0 && hi>0)svg+=`<path d="M${x0},${y(0)}H${x1}" stroke="#8aa3ad"/>`;
 if(trend) {
   const times=unique(points.map(p=>new Date(p[0]).toISOString().slice(0,10)));
   const stride=Math.ceil(times.length/(w===440?3:6));
   times.forEach((d,i)=>{
     if(i%stride===0)svg+=text(x(Date.parse(d)),y1+24,d.slice(0,7),i===times.length-1&&times.length>1?"end":"middle");
   });
 } else {
   for(let k=0;k<=4;k++){
     const t=loX+(hiX-loX)*k/4;
     svg+=text(x(t),y1+23,fmt(t,2),k===4?"end":"middle");
   }
 }
 for(const l of lines){
   const valid=l.points.filter(p=>Number.isFinite(p[1]));
   const path=valid.map(([a,b],i)=>(i?"L":"M")+x(a).toFixed(2)+","+y(b).toFixed(2)).join("");
   svg+=`<path d="${path}" fill="none" stroke="${l.color}" stroke-width="${l.dash?2:2.7}" stroke-linejoin="round" stroke-linecap="round" ${l.dash?'stroke-dasharray="6 5"':''}/>`;
   if(trend)for(const [a,b,i] of valid){
     const label=esc(`${l.name} · ${rows[i].meas_time} · ${fmt(b,3)} ${unit}`);
     svg+=`<circle class="dot" tabindex="0" role="button" aria-label="${label}" data-key="${i}" cx="${x(a)}" cy="${y(b)}" r="5.2" fill="${l.color}"><title>${label}</title></circle>`;
   }
 }
 for(const [a,b,label] of marks)if(Number.isFinite(a)&&Number.isFinite(b)){
   svg+=`<circle cx="${x(a)}" cy="${y(b)}" r="5" fill="white" stroke="#006b61" stroke-width="2.8"/>`;
   svg+=text(x(a)-10,y(b)<y0+25?y(b)+20:y(b)-10,label,"end");
 }
 $(id).innerHTML=svg+"</svg>";
}
function trend(){
 const key=$("metric").value, [title,unit,scale]=metricOptions[key];
 const dir=$("direction").value;
 const lines=cells.map((cell,i)=>({name:cell,color:colors[i%colors.length],
   points:rows.flatMap((r,k)=>r.scan===dir&&r.cell_id===cell&&Number.isFinite(r[key])?
        [[Date.parse(r.meas_time),r[key]*scale,k]]:[]).sort((a,b)=>a[0]-b[0])})).filter(l=>l.points.length);
 legend("trendLegend",lines);chart("trend",lines,unit,true);
 $("trendNote").textContent=`${title} (${unit}) · ${dir}. Select a point to inspect the scan. Lines connect available dates only.`;
}
options("metric",Object.entries(metricOptions).map(([key,[label,unit]])=>[key,label+" · "+unit]));
options("direction",unique(rows.map(r=>r.scan)));
$("metric").onchange=$("direction").onchange=trend;
function pick(e) {
 if(e.target.dataset.key===undefined)return;
 select(+e.target.dataset.key); $("explore").scrollIntoView();
}
$("trend").onclick=pick;
$("trend").onkeydown=e=>{if(e.key==="Enter")pick(e);};
let index=0,mode="j";
function select(i){
 index=i;
 const r=rows[i], subset=rows.filter(q=>q.cell_id===r.cell_id);
 options("cell",cells,r.cell_id);options("date",unique(subset.map(q=>q.meas_time)),r.meas_time);
 options("scan",unique(subset.filter(q=>q.meas_time===r.meas_time).map(q=>q.scan)),r.scan);
 explorer();register();
}
function change(){
 const subset=rows.filter(r=>r.cell_id===$("cell").value);
 const sameDay=subset.filter(r=>r.meas_time===$("date").value);
 const choices=sameDay.length?sameDay:subset;
 select(rows.indexOf(choices.find(r=>r.scan===$("scan").value)||choices[0]));
}
$("cell").onchange=$("date").onchange=$("scan").onchange=change;
$("modes").onclick=e=>{if(e.target.dataset.mode){mode=e.target.dataset.mode;explorer();}};
const facts=items=>items.map(([key,value])=>`<div><small>${esc(key)}</small><b>${esc(value??"—")}</b></div>`).join("");
const percentFF=n=>Number.isFinite(n)?pct(n*100):"—";
function explorer(){
 const r=rows[index], matches=q=>q.cell_id===r.cell_id&&q.meas_time===r.meas_time;
 const peer=rows.find(q=>matches(q)&&q.scan!==r.scan), pair=pairs.find(matches);
 const power=mode==="p", residual=mode==="r", unit=power?"mW/cm²":"mA/cm²";
 const series=(row,model=false)=>row.trace.map(([v,j,f])=>[v,residual?(f===null?null:j-f):power?v*j:model?f:j]);
 const lines=[{name:residual?"Measured − model":r.scan+" measured",color:colors[0],points:series(r)}];
 if(!residual&&peer)lines.push({name:peer.scan+" measured",color:colors[1],points:series(peer)});
 if(mode==="j"&&r.rs_ohm_cm2!=null)lines.push({name:r.scan+" model",color:"#36425a",points:series(r,true),dash:true});
 for(const b of $("modes").children)b.classList.toggle("active",mode===b.dataset.mode);
 $("graphTitle").textContent=(residual?"Fit residual":power?"Power density":"Current density")+" · "+unit;
 legend("curveLegend",lines);chart("curve",lines,unit,false,residual?[]:[[r.Vmp_V,power?r.Pmax_mW_cm2:r.Jmp_mA_cm2,"MPP"]]);
 $("curveNote").textContent=`Voltage (V) · ${r.n_points} points · ${r.stored_order} storage order. `+
  (residual?"Residuals compare the selected sweep with its fit at the same voltage.":peer?"MPP marks the selected sweep’s highest sampled power.":"The opposite scan direction is missing.");
 $("identity").textContent=r.cell_id+" / "+r.scan; $("status").innerHTML=badge(r.decision);
 $("facts").innerHTML=facts([["Peak · mW/cm²",fmt(r.Pmax_mW_cm2,3)],["vs. first usable scan",pct(r.pmax_change_pct)],
  ["Voc · V",fmt(r.Voc_V,4)],["Jsc · mA/cm²",fmt(r.Jsc_mA_cm2,3)],["Fill factor",percentFF(r.FF)],["Efficiency",pct(r.PCE_pct)]]);
 $("reasons").textContent=r.reasons.replaceAll("_"," ").replaceAll(" | "," · ");
 $("recommend").textContent=r.next_action;
 $("evidence").innerHTML=facts([["Vmp · V",fmt(r.Vmp_V,3)],["Jmp · mA/cm²",fmt(r.Jmp_mA_cm2,3)],
   ["Interpolated peak · mW/cm²",fmt(r.Pmax_interp_mW_cm2,5)],["Fit RMSE · mA/cm²",fmt(r.fit_rmse_mA_cm2,4)],
   ["Fitted rs · Ω·cm²",fmt(r.rs_ohm_cm2,3)],["Fitted rsh · Ω·cm²",fmt(r.rsh_ohm_cm2,1)],
   ["Apparent at Voc · Ω·cm²",fmt(r.r_app_oc_ohm_cm2,3)],["Apparent at Jsc · Ω·cm²",fmt(r.r_app_sc_ohm_cm2,1)],
   ["Hysteresis vs. FOR",pct(pair.HI_vs_FOR_percent)],["ΔJ at max |ΔJ| · mA/cm²",fmt(pair.dj_at_max_abs_mA_cm2,3)],
   ["S-kink windows",r.s_kink_tested? r.s_kink_windows+" / "+r.s_kink_tested:"—"],["Neighbor distance",fmt(r.anomaly_score,3)]]);
 $("details").textContent=`Fit status · ${r.fit_status}   /   Pair · ${pair.pair_status}   /   Unique voltages · ${r.n_voltages}   /   Baseline · ${r.baseline_meas_time||"—"}   /   Images · ${r.image_status}`;
 $("optics").hidden=r.image_status==="unavailable";
 $("photo").innerHTML=`<p>${esc(r.image_reason||r.image_status)}</p>`+(maps[r.image_map]?`<img src="${maps[r.image_map]}" alt="Matched device maps">`:"");
}
const cols=[["cell_id","Device"],["meas_time","Date"],["scan","Sweep"],["Pmax_mW_cm2","Pmax"],["pmax_change_pct","ΔP"],["Voc_V","Voc"],["Jsc_mA_cm2","Jsc"],["FF","FF"],["PCE_pct","PCE"],["rs_ohm_cm2","rs"],["rsh_ohm_cm2","rsh"],["HI_vs_FOR_percent","HI"],["anomaly_score","Distance"],["decision","Status"]];
options("device",[["","All devices"],...cells]);
options("decision",[["","All statuses"],"PASS","REVIEW","FAIL"]);
options("reason",[["","All review triggers"],...freq.map(([a])=>a)]);
let sortKey="meas_time", order=-1;
function register(){
 const filtered=rows.map((r,i)=>[r,i]).filter(([r])=>
   (!$("device").value||r.cell_id===$("device").value)&&
   (!$("decision").value||r.decision===$("decision").value)&&
   (!$("reason").value||r.reasons.split(" | ").includes($("reason").value)));
 filtered.sort(([a],[b])=>{
    const x=a[sortKey],y=b[sortKey];
    if(x==null||y==null)return (x==null)-(y==null);
    return order*(x<y?-1:x>y?1:0);
 });
 $("count").textContent=`${filtered.length} of ${s.n_scans} scans. Select a device to inspect it. Pmax in mW/cm², Voc in V, Jsc in mA/cm², fitted resistances in Ω·cm².`;
 $("thead").innerHTML="<tr>"+cols.map(([key,name])=>`<th><button data-sort="${key}">${name}${sortKey===key?(order>0?" ↑":" ↓"):""}</button></th>`).join("")+"</tr>";
 $("tbody").innerHTML=filtered.map(([r,i])=>`<tr class="${i===index?'selected':''}"><td><button data-key="${i}">${esc(r.cell_id)}</button></td>
 <td>${esc(r.meas_time)}</td><td>${r.scan}</td><td>${fmt(r.Pmax_mW_cm2)}</td><td>${pct(r.pmax_change_pct,1)}</td>
 <td>${fmt(r.Voc_V,3)}</td><td>${fmt(r.Jsc_mA_cm2)}</td><td>${percentFF(r.FF)}</td><td>${pct(r.PCE_pct)}</td><td>${fmt(r.rs_ohm_cm2)}</td>
 <td>${fmt(r.rsh_ohm_cm2,0)}</td><td>${pct(r.HI_vs_FOR_percent)}</td><td>${fmt(r.anomaly_score)}</td><td>${badge(r.decision)}</td></tr>`).join("");
}
$("thead").onclick=e=>{const k=e.target.dataset.sort;if(k){order=sortKey===k?-order:1;sortKey=k;register();}};
$("tbody").onclick=pick;
for(const id of ["decision","device","reason"]) $(id).onchange=register;
$("reset").onclick=()=>{for(const id of ["decision","device","reason"]) $(id).value="";sortKey="meas_time";order=-1;register();};
if(rejected.length){$("rejects").hidden=false;$("audit").textContent=rejected.map(r=>`Record ${r.record} · ${r.cell_id} / ${r.meas_time} / ${r.scan} · ${r.reason}`).join("\n");}
if(demo){$("sim").hidden=false;$("simImg").src=demo;}
const limits=s.thresholds;
const methods=[
 "PASS means no review condition was met. REVIEW requests inspection. FAIL marks an unusable electrical scan. Records excluded during input parsing are counted separately.",
 "Short-circuit current density (Jsc) and open-circuit voltage (Voc) use unique zero crossings with linear interpolation. Peak power is the highest measured V × J in the generating quadrant. Fill factor is peak power divided by Voc × Jsc. Efficiency uses incident power per area when supplied.",
 "Power change compares each scan with the earliest usable scan of the same cell and direction. Hysteresis (HI) is 100 × (reverse peak / forward peak − 1). Comparisons of current use the shared output range. No missing sweep is imputed.",
 "The diode fit uses all points at equal weight. Its estimated resistances differ from the local inverse slopes measured in ±50 mV windows. Residuals are in current density units.",
 `Illustrative review limits include FF below ${pct(limits.min_ff*100,1)}, apparent resistance near short circuit below ${limits.min_r_sc} Ω·cm², absolute HI over ${limits.max_abs_hi_pct}%, power loss over ${limits.max_power_loss_pct}% or fit RMSE above ${limits.max_rmse} mA/cm². These rules require independent calibration.`,
 "Other checks cover point count, storage order, direction pairs, diode fitting, insufficient slope data, slope recovery in two or more windows and image quality. A low apparent resistance suggests checking for leakage. A slope recovery suggests inspecting the knee. Neither establishes a cause.",
 "Distance is the mean distance to three nearest scans of the same direction after robust scaling of Voc, Jsc, FF and Vmp. The score depends on batch composition and has no effect on screening decisions.",
 `Matched optical sets · ${s.n_matched_images} of ${s.n_image_sets}. Missing maps remain unavailable. An em dash marks an unavailable result.`,
 s.evaluation?`Independent labels · ${s.evaluation.n_evaluated} evaluated. False alarms · ${s.evaluation.fp}. Missed reviews · ${s.evaluation.fn}. Total cost · ${fmt(s.evaluation.total_cost)}.`:"No independent labels supplied. Accuracy and error costs remain unmeasured."
];
$("methodText").innerHTML=methods.map(x=>"<p>"+esc(x)+"</p>").join("");
$("source").innerHTML=`SolarLab ${esc(s.version)} &nbsp; / &nbsp; ${esc(s.input)} &nbsp; `+
 (s.hzb_dataset?'<a href="https://doi.org/10.5442/ND000013">Chakar et al. · HZB Data Service · CC0</a>':"")+
 "<br>SHA-256 &nbsp; "+esc(s.sha256);
const worst=rows.reduce((a,r,i)=>(r.FF??Infinity)<(rows[a].FF??Infinity)?i:a,0);
trend(); select(worst);
window.addEventListener("resize",()=>{trend();explorer();});
