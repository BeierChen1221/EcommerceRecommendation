"use strict";
const byId = id => document.getElementById(id);
const fmt = n => Number(n).toLocaleString("en-US");
const decimal = (n,d=6) => Number(n).toFixed(d);
const escapeHtml = value => String(value ?? "—").replace(/[&<>"']/g, ch => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[ch]));
let activity = [];
let modelMetrics = [];
let overviewLoaded = false;
let metricsLoaded = false;
let busyOverview = false;
let activePage = "overview";
const pageNames = {overview:"Overview",recommend:"Recommendations",metrics:"Model evaluation",history:"User activity"};

async function api(path) {
  const response = await fetch(path);
  let data;
  try { data = await response.json(); }
  catch { throw new Error("Server did not return JSON."); }
  if (!response.ok) {
    throw new Error(typeof data.detail === "string" ? data.detail : "Request failed (" + response.status + ")");
  }
  return data;
}
function showError(error) {
  const box = byId("global-error");
  box.textContent = error.message || String(error);
  box.hidden = false;
}
function clearError(){ byId("global-error").hidden = true; }
function stat(label, value, detail=""){
  return '<div class="stat"><span>'+escapeHtml(label)+'</span><strong>'+escapeHtml(fmt(value))+'</strong>'+(detail?'<small>'+escapeHtml(detail)+'</small>':"")+'</div>';
}
function table(headers, rows) {
  if (!rows.length) return '<p class="empty">No records found.</p>';
  return '<table><thead><tr>'+headers.map(h=>'<th>'+escapeHtml(h)+'</th>').join("")+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(cell=>'<td>'+escapeHtml(cell)+'</td>').join("")+'</tr>').join("")+'</tbody></table>';
}
function bars(element, data, formatter) {
  if (!data.length) {element.innerHTML='<p class="empty">No data available.</p>';return;}
  const max = Math.max(...data.map(x=>Number(x.value)), 1e-12);
  element.innerHTML = data.map(x=>'<div class="bar-row"><span>'+escapeHtml(x.label)+'</span><div class="track"><div class="fill" style="width:'+Math.max(0,Math.min(100,100*x.value/max))+'%"></div></div><strong>'+escapeHtml(formatter(x.value))+'</strong></div>').join("");
}
function renderMix(d) {
  byId("mix").innerHTML = [
    ["Views",d.views,"#416ddd"],["Add to cart",d.carts,"#d79c42"],["Transactions",d.transactions,"#118778"]
  ].map(([label,n,color])=>{
    const share = d.events ? 100*n/d.events : 0;
    return '<div class="mix-item"><div><span>'+label+'</span><strong>'+share.toFixed(2)+'%</strong></div><div class="track"><div class="fill" style="background:'+color+';width:'+share+'%"></div></div><small>'+fmt(n)+' events</small></div>';
  }).join("");
}
function drawActivity(){
  const canvas=byId("activity-chart");
  if (!activity.length || canvas.clientWidth===0) return;
  const ratio=window.devicePixelRatio||1;
  const w=canvas.clientWidth, h=canvas.clientHeight || 238;
  canvas.width=Math.floor(w*ratio); canvas.height=Math.floor(h*ratio);
  const ctx=canvas.getContext("2d");ctx.scale(ratio,ratio);
  const key=byId("activity-metric").value;
  const values=activity.map(row=>Number(row[key]));
  const max=Math.max(...values,1);
  const pad={l:57,r:15,t:12,b:28};
  const cw=w-pad.l-pad.r,ch=h-pad.t-pad.b;
  const gx=i=>pad.l+i*cw/Math.max(1,values.length-1);
  const gy=v=>pad.t+ch*(1-v/max);
  ctx.font="11px system-ui";ctx.strokeStyle="#e1e7ef";ctx.fillStyle="#637187";
  ctx.textAlign="right";ctx.textBaseline="middle";
  for(let i=0;i<=4;i++){
    const value=max*i/4,y=gy(value);
    ctx.beginPath();ctx.moveTo(pad.l,y);ctx.lineTo(w-pad.r,y);ctx.stroke();
    ctx.fillText(value>=1000?(value/1000).toFixed(1)+"k":Math.round(value),pad.l-8,y);
  }
  const grad=ctx.createLinearGradient(0,pad.t,0,pad.t+ch);grad.addColorStop(0,"#2458cb30");grad.addColorStop(1,"#2458cb03");
  ctx.beginPath();ctx.moveTo(gx(0),gy(0));values.forEach((v,i)=>ctx.lineTo(gx(i),gy(v)));ctx.lineTo(gx(values.length-1),gy(0));ctx.closePath();ctx.fillStyle=grad;ctx.fill();
  ctx.beginPath();values.forEach((v,i)=>i===0?ctx.moveTo(gx(i),gy(v)):ctx.lineTo(gx(i),gy(v)));ctx.lineWidth=2;ctx.strokeStyle="#2458cb";ctx.stroke();
  ctx.fillStyle="#637187";ctx.textAlign="center";ctx.textBaseline="top";
  const ticks=w<400?3:5;
  for(let t=0;t<ticks;t++){
    const i=Math.round(t*(values.length-1)/(ticks-1));
    ctx.fillText(activity[i].event_date.slice(5),gx(i),h-pad.b+8);
  }
}
async function loadOverview(){
  if(overviewLoaded||busyOverview) {drawActivity();return;}
  busyOverview=true;
  try{
    const d=await api("/api/overview");
    byId("overview-stats").innerHTML=stat("Users",d.users)+stat("Products",d.items)+stat("Events",d.events)+stat("Categories",d.categories);
    renderMix(d);
    activity=await api("/api/activity");
    byId("activity-loading").hidden=true;drawActivity();
    const cats=await api("/api/categories");
    bars(byId("categories"),cats.map(c=>({label:"Category "+c.category_id,value:c.interactions})),fmt);
    overviewLoaded=true;
  }catch(error){showError(error);}
  finally{busyOverview=false;}
}
function renderMetrics(){
  bars(byId("metric-bars"),modelMetrics.map(m=>({label:m.model_name,value:m[byId("metric-select").value]})),n=>decimal(n,6));
  byId("metrics-table").innerHTML=table(["Model","Precision@10","Recall@10","NDCG@10","Hit Rate@10","Sample"],
    modelMetrics.map(m=>[m.model_name,decimal(m.precision),decimal(m.recall),decimal(m.ndcg),decimal(m.hit_rate),fmt(m.sample_size)]));
}
async function loadMetrics(){
  if(metricsLoaded){renderMetrics();return;}
  try{modelMetrics=await api("/api/metrics");metricsLoaded=true;renderMetrics();}
  catch(e){showError(e);}
}
function showPage(page){
  activePage=page;clearError();
  document.querySelectorAll(".page").forEach(el=>el.hidden=el.id!==page);
  document.querySelectorAll(".nav").forEach(button=>{
    button.classList.toggle("active",button.dataset.page===page);
    button.setAttribute("aria-current",button.dataset.page===page?"page":"false");
  });
  byId("page-title").textContent=pageNames[page];
  if(page==="overview") loadOverview();
  if(page==="metrics") loadMetrics();
  window.scrollTo(0,0);
}
async function submitRecommendation(event){
  event.preventDefault();clearError();
  const button=event.currentTarget.querySelector("button[type=submit]");
  button.disabled=true;byId("rec-result").innerHTML='<p class="loading">Generating recommendations…</p>';
  try{
    const id=byId("rec-user").value;
    const params=new URLSearchParams({model:byId("model").value,alpha:byId("alpha").value});
    const d=await api("/api/recommend/"+encodeURIComponent(id)+"?"+params);
    byId("rec-detail").textContent="User "+d.user_id+" · "+d.model+" · "+d.score_type+(d.cold_start?" · Cold start: popularity fallback":"")+(d.alpha!==null?" · α = "+d.alpha:"");
    byId("rec-result").innerHTML=table(["Rank","Product ID","Category ID","Score","Source","Available at cutoff"],
      d.recommendations.map(r=>[r.rank,r.item_id,r.category_id??"Unknown",decimal(r.score,4),r.source,r.available_at_cutoff===true?"Yes":r.available_at_cutoff===false?"No":"Unknown"]));
  }catch(e){showError(e);byId("rec-result").innerHTML='<p class="empty">Recommendation request failed.</p>';}
  finally{button.disabled=false;}
}
async function submitHistory(event){
  event.preventDefault();clearError();
  const button=event.currentTarget.querySelector("button[type=submit]");
  button.disabled=true;byId("history-result").innerHTML='<p class="loading">Loading user history…</p>';
  try{
    const d=await api("/api/history/"+encodeURIComponent(byId("history-user").value));
    const s=d.summary;
    byId("history-stats").innerHTML=stat("Events",s.events)+stat("Unique products",s.unique_items)+stat("Add to cart",s.carts)+stat("Transactions",s.transactions);
    byId("history-result").innerHTML=table(["Time (UTC)","Product ID","Category ID","Event","Period"],
      d.history.map(r=>[new Date(r.event_time).toISOString().replace("T"," ").slice(0,23),r.item_id,r.category_id??"Unknown",r.event_type,r.training_event?"Training":"After cutoff"]));
  }catch(e){showError(e);byId("history-result").innerHTML='<p class="empty">History request failed.</p>';}
  finally{button.disabled=false;}
}
async function start(){
  document.querySelectorAll(".nav").forEach(button=>button.addEventListener("click",()=>showPage(button.dataset.page)));
  byId("activity-metric").addEventListener("change",drawActivity);
  byId("metric-select").addEventListener("change",renderMetrics);
  byId("alpha").addEventListener("input",()=>byId("alpha-value").textContent=Number(byId("alpha").value).toFixed(2));
  byId("model").addEventListener("change",()=>byId("alpha-wrap").hidden=byId("model").value!=="Hybrid");
  byId("recommend-form").addEventListener("submit",submitRecommendation);
  byId("history-form").addEventListener("submit",submitHistory);
  window.addEventListener("resize",()=>{if(activePage==="overview")drawActivity();});
  try{
    const status=await api("/api/health");
    byId("status-text").textContent="PostgreSQL connected";
    byId("status-dot").parentElement.classList.add("online");
    byId("ncf-option").disabled=!status.ncf_available;
    if(!status.ncf_available) byId("ncf-option").textContent="NeuralCF (not trained)";
  }catch(e){
    byId("status-text").textContent="Database unavailable";
    byId("status-dot").parentElement.classList.add("offline");
    showError(e);return;
  }
  loadOverview();
}
start();
