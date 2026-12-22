import {rank,describe} from "./match.js";

const $=id=>document.getElementById(id), stage=$("stage"), video=$("video"), photo=$("photo");
const calm=matchMedia("(prefers-reduced-motion: reduce)").matches;
let people=null, stream=null, face=null, ranking=[], busy=false, run=0;

/* The bulbs round each mirror: spaced evenly along its edges, numbered so they can light up in turn. */
for(const m of document.querySelectorAll(".mirror")){
  const spots=[]; const edge="calc(var(--b)/2)", far="calc(100% - var(--b)/2)";
  for(let i=0;i<5;i++) spots.push([`calc(var(--b)/2 + (100% - var(--b))*${i/5})`,edge]);
  for(let i=0;i<6;i++) spots.push([far,`calc(var(--b)/2 + (100% - var(--b))*${i/6})`]);
  for(let i=5;i>0;i--) spots.push([`calc(var(--b)/2 + (100% - var(--b))*${i/5})`,far]);
  for(let i=6;i>0;i--) spots.push([edge,`calc(var(--b)/2 + (100% - var(--b))*${i/6})`]);
  spots.forEach(([x,y],i)=>{const b=document.createElement("i");b.className="bulb";b.style.cssText=`left:${x};top:${y};--i:${i}`;m.append(b)});
}
const light=share=>document.querySelectorAll(".mirror").forEach(m=>{const b=m.querySelectorAll(".bulb");b.forEach((x,i)=>x.classList.toggle("on",i<share*b.length))});

const say=(text,bad)=>{$("status").textContent=text;$("status").classList.toggle("bad",!!bad)};
const wait=ms=>new Promise(r=>setTimeout(r,ms));

/* The face model is about 8 MB, so it loads once, when it's first needed. */
let loading;
const load=()=>loading??=(async()=>{
  const script=new Promise((ok,no)=>{if(window.faceapi)return ok();const s=document.createElement("script");s.src="vendor/face-api.js";s.onload=ok;s.onerror=()=>{s.remove();no(new Error("load"))};document.head.append(s)});
  const list=fetch("people.json").then(r=>{if(!r.ok)throw new Error("load");return r.json()});
  await script; const f=window.faceapi;
  if(!await f.tf.setBackend("webgl").catch(()=>false)) await f.tf.setBackend("cpu");
  await f.tf.ready();
  await Promise.all([f.nets.tinyFaceDetector,f.nets.faceLandmark68Net,f.nets.faceRecognitionNet].map(n=>n.loadFromUri("vendor/model")));
  people=await list;
})().catch(e=>{loading=null;console.warn(e);throw new Error("load")});

async function findFaces(source,w,h){
  const f=window.faceapi, k=Math.min(1,900/Math.max(w,h)), pad=Math.round(Math.max(w,h)*k*.12);
  const c=document.createElement("canvas"); c.width=Math.round(w*k)+pad*2; c.height=Math.round(h*k)+pad*2;
  const g=c.getContext("2d"); g.fillStyle="#777"; g.fillRect(0,0,c.width,c.height); g.drawImage(source,pad,pad,w*k,h*k);
  for(const size of [416,224,608]){
    const found=await f.detectAllFaces(c,new f.TinyFaceDetectorOptions({inputSize:size,scoreThreshold:.35})).withFaceLandmarks().withFaceDescriptors();
    if(found.length) return found.map(x=>{const b=x.detection.box;return{x:(b.x-pad)/k,y:(b.y-pad)/k,w:b.width/k,h:b.height/k,numbers:[...x.descriptor]}}).sort((a,b)=>b.w*b.h-a.w*a.h);
  }
  return [];
}

/* Show the photo in the mirror, centred on the face when we know where it is. */
function show(source,w,h,box){
  const W=photo.width,H=photo.height; let ch=box?Math.min(h,box.h*2.3):h, cw=ch*W/H; if(cw>w){cw=w;ch=cw*H/W}
  const cx=box?box.x+box.w/2:w/2, cy=box?box.y+box.h*.45:h/2;
  const sx=Math.max(0,Math.min(w-cw,cx-cw/2)), sy=Math.max(0,Math.min(h-ch,cy-ch/2));
  photo.getContext("2d").drawImage(source,sx,sy,cw,ch,0,0,W,H);
  photo.hidden=false; video.hidden=true; $("empty").hidden=true;
}

function reset(){
  run++; face=null; busy=false; stage.dataset.state="ready"; light(0); $("star").hidden=true; $("result").hidden=true; $("you").querySelector("figcaption").hidden=true;
  $("controls").hidden=false; $("private").hidden=false; photo.hidden=true; $("empty").hidden=false; $("count").hidden=true; buttons(); say("");
}
function buttons(){const on=!!stream; $("camera").hidden=on; $("snap").hidden=!on; $("stop").hidden=!on; $("snap").disabled=$("camera").disabled=busy; $("file").disabled=busy; $("pick").style.opacity=busy?.55:1}
function stopCamera(){stream?.getTracks().forEach(t=>t.stop()); stream=null; video.srcObject=null; video.hidden=true}

async function openCamera(){
  reset(); if(!navigator.mediaDevices?.getUserMedia) return say("This browser can't use the camera here. You can choose a photo instead.",true);
  const mine=run; say("Your browser may ask to use the camera.");
  try{const s=await navigator.mediaDevices.getUserMedia({video:{facingMode:"user",width:{ideal:1280},height:{ideal:960}},audio:false});
    if(mine!==run) return s.getTracks().forEach(t=>t.stop());
    stream=s; video.srcObject=s; await video.play(); video.hidden=false; $("empty").hidden=true; light(1); buttons(); say("Face the mirror and look straight ahead."); load().catch(()=>{}); $("snap").focus();
  }catch(e){if(mine!==run)return; stopCamera(); buttons(); light(0); $("empty").hidden=false;
    say(e.name==="NotAllowedError"?"The camera is blocked. Allow it in your browser's settings, or choose a photo instead.":e.name==="NotFoundError"?"No camera found. You can choose a photo instead.":"The camera wouldn't start. Another app may be using it. You can choose a photo instead.",true)}
}

async function snap(){
  if(busy||!stream) return; busy=true; buttons(); const mine=run;
  $("count").hidden=false; for(const n of [3,2,1]){$("count").textContent=n; say(`${n}…`); light(1-(n-1)/3); await wait(700); if(mine!==run) return}
  $("count").hidden=true;
  const c=document.createElement("canvas"); c.width=video.videoWidth; c.height=video.videoHeight; const g=c.getContext("2d"); g.translate(c.width,0); g.scale(-1,1); g.drawImage(video,0,0);
  stopCamera(); await match(c,c.width,c.height);
}

async function useFile(file){
  if(!file) return; stopCamera(); reset(); busy=true; buttons(); const mine=run;
  try{const b=await createImageBitmap(file,{imageOrientation:"from-image"}); if(mine===run) await match(b,b.width,b.height)}
  catch(e){if(mine!==run)return; reset(); say("That file couldn't be opened as a photo. Try a JPG or PNG.",true)}
}

async function match(source,w,h){
  const mine=run; busy=true; buttons(); show(source,w,h); stage.dataset.state="thinking"; say("Looking in the mirror…");
  await wait(60);
  try{
    const slow=setTimeout(()=>mine===run&&say("Getting the face model ready. The first time can take a little while."),1800);
    try{await load()}finally{clearTimeout(slow)}
    const [found]=await Promise.all([findFaces(source,w,h),wait(calm?0:900)]);
    if(mine!==run) return;
    if(!found.length){reset(); return say("I couldn't find a face in that photo. Try better light, and face the camera.",true)}
    face=found[0]; show(source,w,h,face); busy=false; stage.dataset.state="done"; light(1); $("you").querySelector("figcaption").hidden=false; $("controls").hidden=true; $("private").hidden=true;
    document.querySelector("[name=group][value=all]").checked=true; results(); say(found.length>1?`I found ${found.length} faces and used the biggest one.`:"");
    if(innerWidth>620||$("stage").getBoundingClientRect().top<0) $("stage").scrollIntoView({behavior:calm?"auto":"smooth",block:"center"});
  }catch(e){if(mine!==run)return; console.warn(e); reset(); say(e.message==="load"?"The face model didn't load. Check your connection and try again.":"Something went wrong while reading that photo. Try another one.",true)}
}

function credit(el,p){el.replaceChildren(); const a=document.createElement("a"); a.href=p.page; a.textContent=`${p.name} by ${p.by||"unknown"}`; el.append("Photo: ",a,", "); const l=document.createElement(p.licurl?"a":"span"); if(p.licurl) l.href=p.licurl; l.textContent=p.lic; el.append(l,", cropped")}

function results(){
  ranking=rank(face.numbers,people,document.querySelector("[name=group]:checked").value).slice(0,5);
  const [{person:p,distance:d},...rest]=ranking;
  $("starPhoto").src=`people/${p.id}.webp`; $("starPhoto").alt=p.name; $("starName").textContent=p.name; $("star").hidden=false; $("verdict").textContent=describe(d,p.name); credit($("starCredit"),p);
  $("others").replaceChildren(...rest.map(({person:q,distance:e},i)=>{const li=document.createElement("li"),im=new Image(),b=document.createElement("b"),s=document.createElement("span"); im.src=`people/${q.id}.webp`; im.alt=""; im.width=360; im.height=450; b.textContent=`${["🥈","🥉"][i]??""} ${q.name}`.trim(); s.textContent=describe(e); li.append(im,b,s); return li}));
  $("result").hidden=false; $("save").textContent="Save as a picture";
}

/* A picture to share: both mirrors side by side, with the photographer credited. */
async function save(){
  const p=ranking[0].person, im=$("starPhoto"); await im.decode(); await document.fonts.ready;
  const c=document.createElement("canvas"); c.width=1200; c.height=1000; const g=c.getContext("2d");
  const bg=g.createRadialGradient(600,380,60,600,380,820); bg.addColorStop(0,"#3a2630"); bg.addColorStop(1,"#0c0c10"); g.fillStyle=bg; g.fillRect(0,0,1200,1000);
  const text=(t,x,y,size,color,weight=600,max=1100)=>{g.font=`${weight} ${size}px Poppins, sans-serif`; while(size>14&&g.measureText(t).width>max) g.font=`${weight} ${--size}px Poppins, sans-serif`; g.fillStyle=color; g.textAlign="center"; g.fillText(t,x,y)};
  [[photo,60,"You","#f1eeea"],[im,620,p.name,"#ffb347"]].forEach(([src,x,name,color])=>{
    g.fillStyle="#2a1f23"; g.beginPath(); g.roundRect(x,50,520,640,30); g.fill(); g.save(); g.beginPath(); g.roundRect(x+36,86,448,560,12); g.clip(); g.drawImage(src,x+36,86,448,560); g.restore();
    g.fillStyle="#fff1cf"; g.shadowColor="#ffb347"; g.shadowBlur=16; const dot=(a,b)=>{g.beginPath();g.arc(a,b,8,0,7);g.fill()}; for(let i=0;i<=5;i++){dot(x+18+i*96.8,68);dot(x+18+i*96.8,668)} for(let i=1;i<6;i++){dot(x+18,68+i*100);dot(x+502,68+i*100)} g.shadowBlur=0;
    text(name,x+260,745,38,color,700,500)});
  text($("verdict").textContent,600,825,34,"#f1eeea"); text("Celebrity Lookalike Finder",600,890,28,"#ff7f50"); text(`Photo of ${p.name}: ${p.by||"unknown"}, ${p.lic}, via Wikimedia Commons, cropped. Just for fun.`,600,955,19,"#bdb8c4",400);
  const blob=await new Promise(r=>c.toBlob(r,"image/png")); const a=document.createElement("a"); a.href=URL.createObjectURL(blob); a.download="my-celebrity-lookalike.png"; a.click(); setTimeout(()=>URL.revokeObjectURL(a.href),5000); $("save").textContent="Saved";
}

$("camera").onclick=openCamera; $("snap").onclick=snap; $("stop").onclick=()=>{stopCamera();reset()};
$("file").onchange=e=>{const f=e.target.files[0]; e.target.value=""; useFile(f)};
$("again").onclick=()=>{reset(); $("camera").focus({preventScroll:true}); document.querySelector("header").scrollIntoView({behavior:calm?"auto":"smooth"})};
$("save").onclick=()=>save().catch(e=>{console.warn(e);say("The picture couldn't be saved.",true)});
document.querySelectorAll("[name=group]").forEach(r=>r.onchange=()=>face&&results());
addEventListener("dragover",e=>e.preventDefault()); addEventListener("drop",e=>{e.preventDefault(); if(!busy) useFile(e.dataTransfer.files[0])});
addEventListener("pagehide",stopCamera);
$("credits").addEventListener("toggle",async()=>{const l=$("creditList"); if(!$("credits").open||l.children.length) return; try{const all=people??await fetch("people.json").then(r=>r.json()); l.replaceChildren(...all.map(p=>{const li=document.createElement("li"); credit(li,p); return li}))}catch{l.textContent="The credits didn't load. Check your connection and try again."}});
