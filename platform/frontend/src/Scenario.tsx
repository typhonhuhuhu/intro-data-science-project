import React,{useState,useEffect,useRef} from "react";
import maplibregl from "maplibre-gl";
import {Download,Play,Copy,MapPin,RotateCcw} from "lucide-react";
type Obj=Record<string,any>;
const facilityNames:Obj={amenity:"服务设施",bump:"减速丘",crossing:"人行横道",give_way:"让行标志",junction:"道路交汇",no_exit:"无出口",railway:"铁路",roundabout:"环岛",station:"车站",stop:"停车标志",traffic_calming:"交通缓行",traffic_signal:"交通信号灯"};
const bands:Obj={short:"短时",middle:"中时",long:"长时"};
async function call(path:string,body?:Obj,signal?:AbortSignal){
 const r=await fetch("/api/scenario/v1/"+path,{method:body?"POST":"GET",signal,headers:{"Content-Type":"application/json"},body:body?JSON.stringify(body):undefined});
 const j=await r.json();if(!r.ok)throw Error(typeof j.detail==="string"?j.detail:Array.isArray(j.detail)?j.detail.map((e:Obj)=>e.loc.slice(1).join(".")+" "+e.msg).join("；"):j.detail?.duration?.message||"模型服务暂不可用");return j;
}
function save(data:any,csv=false){
 const headers=["情景","输入JSON","UTC","时长分类","加权分数JSON","等级条件研究","时长模型版本","等级模型版本","请求标识"];
 const quote=(v:any)=>'"'+String(v??"").replaceAll('"','""')+'"';
 const text=csv?headers.join(",")+"\n"+data.map((r:Obj,i:number)=>[i?"B":"A",JSON.stringify(r.input),r.result.normalized_input.start_utc,r.result.duration.band_label,JSON.stringify(r.result.duration.decision_scores),r.result.severity.decision,r.result.duration.model_version,r.result.severity.model_version,r.result.request_id].map(quote).join(",")).join("\n"):JSON.stringify(data,null,2);
 const url=URL.createObjectURL(new Blob(["\ufeff"+text],{type:csv?"text/csv;charset=utf-8":"application/json"}));
 const a=document.createElement("a");a.href=url;a.download="事故情景预测"+(csv?".csv":".json");a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
function PickMap({input,update}:{input:Obj,update:(p:Obj)=>void}){
 const el=useRef<HTMLDivElement>(null),map=useRef<maplibregl.Map|null>(null),marker=useRef<maplibregl.Marker|null>(null),select=useRef(update);
 select.current=update;
 const [error,E]=useState("");
 useEffect(()=>{
  if(!el.current)return;
  const m=new maplibregl.Map({container:el.current,style:{version:8,sources:{},layers:[{id:"background",type:"background",paint:{"background-color":"#09172a"}}]},center:[-98,38],zoom:2.5,attributionControl:false});
  map.current=m;m.addControl(new maplibregl.NavigationControl(),"top-right");
  m.on("error",()=>E("地图显示失败，仍可手填坐标。"));
  m.on("load",async()=>{try {const r=await fetch("/api/spatial/states");if(!r.ok)throw Error();const geo=await r.json();if(!map.current)return;
    m.addSource("states",{type:"geojson",data:geo});m.addLayer({id:"states",type:"fill",source:"states",paint:{"fill-color":"#18384a","fill-opacity":.75}});m.addLayer({id:"borders",type:"line",source:"states",paint:{"line-color":"#527c90","line-width":.8}});
   }catch {E("州界加载失败，可重试刷新或手填坐标。");}});
  m.on("click",e=>{select.current({latitude:e.lngLat.lat.toFixed(6),longitude:e.lngLat.lng.toFixed(6),state:""});});
  marker.current=new maplibregl.Marker({color:"#38bdf8",draggable:true}).setLngLat([Number(input.longitude),Number(input.latitude)]).addTo(m);
  marker.current.on("dragend",()=>{const p=marker.current!.getLngLat();select.current({latitude:p.lat.toFixed(6),longitude:p.lng.toFixed(6),state:""});});
  return()=>{marker.current?.remove();map.current=null;m.remove();};
 },[]);
 useEffect(()=>{const lat=Number(input.latitude),lng=Number(input.longitude);if(Number.isFinite(lat)&&Number.isFinite(lng)&&Math.abs(lat)<=90&&Math.abs(lng)<=180)marker.current?.setLngLat([lng,lat]);},[input.latitude,input.longitude]);
 return <><div ref={el} className="scenario-map" aria-label="点击美国地图选取事故坐标"/><p className="note">{error||"点击或拖动标记选点。坐标与时区请核对，州由后端州界复核。"}</p></>;
}
export default function Scenario(){
 const [meta,M]=useState<Obj|null>(null),[input,I]=useState<Obj|null>(null),[result,R]=useState<Obj|null>(null),[a,A]=useState<Obj|null>(null),[error,E]=useState(""),[busy,B]=useState(false),[dirty,D]=useState(false);
 const pending=useRef<AbortController|null>(null),generation=useRef(0),resultRef=useRef<HTMLCanvasElement>(null);
 useEffect(()=>{const c=new AbortController();call("metadata",undefined,c.signal).then(m=>{M(m);I({...m.sample,start_local:m.sample.start_local.slice(0,19),compare_2_4:false});}).catch(e=>{if(e.name!=="AbortError")E(e.message);});return()=>{c.abort();pending.current?.abort();};},[]);
 function update(p:Obj){generation.current++;pending.current?.abort();B(false);I(v=>({...v,...p}));D(true);E("");}
 function reset(){generation.current++;pending.current?.abort();I({...meta!.sample,compare_2_4:false});R(null);A(null);B(false);D(false);E("");}
 function payload(){
  const p=JSON.parse(JSON.stringify(input));["latitude","longitude"].forEach(k=>{if(p[k]==="")throw Error("经纬度不能为空");p[k]=Number(p[k]);});
  if(!p.state)delete p.state;
  ["county","city","zipcode","utc_offset"].forEach(k=>{if(!p[k])delete p[k];});
  if(p.weather){["temperature_c","humidity_pct","pressure_hpa","visibility_km","wind_speed_kmh"].forEach(k=>p.weather[k]=p.weather[k]===""||p.weather[k]==null?null:Number(p.weather[k]));}
  return p;
 }
 async function predict(){
  const g=++generation.current;pending.current?.abort();const c=new AbortController();pending.current=c;
  try {const p=payload();B(true);E("");const r=await call("predict",p,c.signal);if(g!==generation.current)return;R({input:p,result:r});D(false);}
  catch(e:any){if(e.name!=="AbortError"&&g===generation.current)E(e.message);}
  finally{if(g===generation.current)B(false);}
 }
 function clone(){if(!result||dirty)return;A(result);I(JSON.parse(JSON.stringify(result.input)));R(null);D(false);}
 useEffect(()=>{
  const canvas=resultRef.current;if(!canvas||!result)return;
  const ctx=canvas.getContext("2d")!;ctx.fillStyle="#101e32";ctx.fillRect(0,0,900,330);ctx.font="28px Microsoft YaHei";ctx.fillStyle="#edf5ff";ctx.fillText("事故情景研究 · 时长三分类",32,52);
  ctx.font="21px Microsoft YaHei";ctx.fillStyle="#38bdf8";ctx.fillText(result.result.duration.band_label||"不可用",32,100);
  result.result.duration.decision_scores?.forEach((v:number,i:number)=>{ctx.fillStyle="#7293ae";ctx.fillText(["短时","中时","长时"][i],32,152+i*48);ctx.fillStyle="#38bdf8";ctx.fillRect(110,133+i*48,v*440,24);ctx.fillStyle="#edf5ff";ctx.fillText(v.toFixed(6),620,153+i*48);});
  ctx.font="15px Microsoft YaHei";ctx.fillStyle="#abbdd1";ctx.fillText("加权决策分数 · "+(result.result.duration.model_version||"")+" · 记录间隔不是实际恢复时间",32,310);
 },[result]);
 if(!input||!meta)return <div className="panel controls">{error?<p role="alert">{error}<button onClick={()=>location.reload()}>重试</button></p>:"加载模型输入字典…"}</div>;
 function field(k:string,label:string,type="text",step?:string){return <label key={k}>{label}<input type={type} step={step} value={input![k]??""} onChange={e=>update({[k]:e.target.value,...(["latitude","longitude"].includes(k)?{state:""}:{})})}/></label>;}
 function card(r:Obj,title:string){
  const d=r.result.duration,s=r.result.severity;
  return <section className="panel scenario-result"><span className="eyebrow">{title} · MODEL OUTPUT</span><h2>预计记录起止间隔</h2>
   <strong className="scenario-band">{d.band_label||"暂不可用"}</strong><p>{d.message||"CatBoost · 77列冻结特征 · 历史研究"}</p>
   {d.decision_scores&&<><h3>加权决策分数</h3>{d.class_order.map((c:string,i:number)=><div className="scenario-bar" key={c}><span>{bands[c]}</span><progress max={Math.max(...d.decision_scores,1)} value={d.decision_scores[i]}/><b>{d.decision_scores[i].toFixed(4)}</b></div>)}<p className="note">按原模型权重判别，分数不是校准概率，也不表示本次预测正确率。</p>
   <details><summary>原始分数与判别规则</summary><pre>{JSON.stringify({raw_scores:d.raw_scores,weights:d.decision_weights,version:d.model_version},null,2)}</pre></details></>}
   <hr/><h3>二级与四级条件研究</h3>{s.status==="available"?<><h2>模型倾向 {s.decision} 级</h2><p>四级研究分数 {s.grade4_score.toFixed(4)}，阈值 {s.threshold.toFixed(4)}</p><p>{s.message}</p><p className="note">{s.scope}。四级精确率10.69% / 13.67%，未达到单起等级判定门槛。</p></>:<p>{s.message}</p>}
   <details><summary>本次输入与适用性</summary><pre>{JSON.stringify(r.input,null,2)}</pre>{r.result.warnings.map((w:string)=><p key={w}>{w}</p>)}<p>UTC {r.result.normalized_input.start_utc} · 州 {r.result.normalized_input.state}</p></details>
  </section>;
 }
 const same=a&&result&&a.result.duration.model_version===result.result.duration.model_version;
 return <>
 <div className="page-heading"><div><span className="eyebrow">SCENARIO PREDICTION / 07</span><h1>输入事故情景，探索模型输出</h1></div><div className="scenario-actions"><button className="primary" disabled={busy} onClick={predict}>运行预测</button><button onClick={reset}><RotateCcw size={14}/>重置情景</button></div></div>
 <div className="notice">复用已有模型 · 时长仅分短、中、长 · 等级仅限二级与四级条件研究 · 历史快照支持至2023年3月。选择的条件不代表真实交通运行状态。</div>
 <div className="scenario-layout"><section className="panel scenario-form">
 <h2><MapPin size={18}/>事故位置与时间</h2><PickMap input={input} update={update}/>
 <div className="scenario-fields">{field("latitude","纬度","number","any")}{field("longitude","经度","number","any")}{field("start_local","当地开始时刻","datetime-local","1")}
 <label>时区<select value={input.timezone} onChange={e=>update({timezone:e.target.value})}>{["America/Los_Angeles","America/Denver","America/Phoenix","America/Chicago","America/New_York","America/Detroit","America/Indiana/Indianapolis","America/Boise","America/Anchorage","Pacific/Honolulu"].map(z=><option key={z}>{z}</option>)}</select></label></div>
 <details><summary>道路、地理补充与设施</summary><div className="scenario-fields">
 {field("state","州代码（可自动核验）")}{field("county","县（可留空）")}{field("city","城市（可留空）")}{field("zipcode","邮编（可留空）")}{field("utc_offset","重复时刻偏移 如 -07:00")}
 <label>道路类别<select value={input.road_class||""} onChange={e=>update({road_class:e.target.value||null})}>{[["","未知"],["interstate","州际公路"],["us_route","美国国道"],["state_route","州道"],["avenue","大道"],["local_or_unclassified","普通道路"]].map(([v,l])=><option value={v} key={v}>{l}</option>)}</select></label>
 <label>昼夜<select value={input.daylight||""} onChange={e=>update({daylight:e.target.value||null})}><option value="">未知</option><option>Day</option><option>Night</option></select></label>
 {Object.entries(facilityNames).map(([k,l])=><label key={k}>{l}<select value={input.facilities[k]==null?"":String(input.facilities[k])} onChange={e=>update({facilities:{...input.facilities,[k]:e.target.value===""?null:e.target.value==="true"}})}><option value="">未知</option><option value="true">有</option><option value="false">无</option></select></label>)}</div></details>
 <details open><summary>气象观测</summary><label className="scenario-check"><input type="checkbox" checked={!!input.weather} onChange={e=>update({weather:e.target.checked?meta.sample.weather:null})}/>使用气象观测</label>
 {input.weather&&<div className="scenario-fields">{[["observed_at","观测时刻 含UTC偏移","text"],["temperature_c","气温 °C","number"],["humidity_pct","湿度 %","number"],["pressure_hpa","气压 hPa","number"],["visibility_km","能见度 km","number"],["wind_speed_kmh","风速 km/h","number"],["wind_direction","风向 如 VAR / N / CALM","text"],["weather_condition","天气 如 Fair","text"]].map(([k,l,t])=><label key={k}>{l}<input type={t} step={t==="number"?"any":undefined} value={input.weather[k]??""} onChange={e=>update({weather:{...input.weather,[k]:e.target.value}})}/></label>)}</div>}
 <p className="note">天气需在开始前30分钟内。未知值留空，未来或过旧观测请修正或移除。</p></details>
 <label className="scenario-check"><input type="checkbox" checked={input.compare_2_4} onChange={e=>update({compare_2_4:e.target.checked})}/>仅研究Source1且事故属于二级或四级的情景</label>
 <p className="note">现有等级模型不覆盖一级、三级。该选项是研究假设，不是事故真实标签。</p>
 <div className="scenario-actions"><button className="primary" disabled={busy} onClick={predict}><Play size={15}/>{busy?"正在加载模型并推理…":"预测等级和时长类别"}</button>{busy&&<button onClick={()=>{generation.current++;pending.current?.abort();B(false);}}>取消等待</button>}</div>
 </section><div className="scenario-output">
 {error&&<div className="notice" role="alert">{error}<button onClick={predict}>重试</button></div>}
 {dirty&&result&&<div className="notice">输入已修改。下面保留上次结果，重新预测后更新。</div>}
 {a&&card(a,"情景 A")}
 {result?card(result,a?"情景 B":"当前情景"):<section className="panel scenario-result"><span className="eyebrow">READY WHEN YOU ARE</span><h2>从一条事故报告情景开始</h2><p>左侧已填入真实历史输入样例，可自由修改位置、时间和天气。提交后通过现有权重推理。</p><p>短时 ≤60分钟，中时超过60至120分钟，长时超过120至1440分钟。</p><p className="note">原时长模型历史测试准确率约41.45%。缺失输入和其他条件的泛化能力仍有限。</p></section>}
 {result&&!dirty&&<div className="scenario-actions"><button onClick={clone}><Copy size={14}/>复制为情景 B</button><button onClick={()=>save([...(a?[a]:[]),result])}><Download size={14}/>导出 JSON</button><button onClick={()=>save([...(a?[a]:[]),result],true)}>导出 CSV</button><button onClick={()=>{const c=resultRef.current;if(!c)return;c.toBlob(blob=>{if(!blob)return;const link=document.createElement("a"),url=URL.createObjectURL(blob);link.href=url;link.download="时长分类.png";link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);},"image/png");}}>导出图表 PNG</button></div>}
 {same&&!dirty&&<section className="panel scenario-result"><h3>A → B 的模型变化</h3><p>{a!.result.duration.band_label} → {result!.result.duration.band_label}</p><p>类别变化不能换算为分钟变化。输入差异如下。</p><pre>{JSON.stringify(Object.fromEntries(Object.keys(result!.input).filter(k=>JSON.stringify(a!.input[k])!==JSON.stringify(result!.input[k])).map(k=>[k,{A:a!.input[k],B:result!.input[k]}])),null,2)}</pre></section>}
 <canvas ref={resultRef} width={900} height={330} hidden/>
 </div></div></>;
}
