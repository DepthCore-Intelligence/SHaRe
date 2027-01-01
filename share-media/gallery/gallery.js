/* All gallery media are packed as [rectified left image | stereo prediction]. */
(() => {
  "use strict";
  const panel=document.getElementById("et-explore");
  const one=s=>panel.querySelector(s),stage=one(".rg-stage"),modal=document.querySelector("dialog.gx-inspect");
  const clips=window.SHARE_GALLERY, reduced=matchMedia("(prefers-reduced-motion: reduce)");
  const {abs,min,max,cos,sin,round,exp}=Math;
  const clamp=t=>min(1,max(0,t)),mix=(a,b,t)=>a+(b-a)*t, mod=(i,n)=>(i%n+n)%n;
  const smooth=t=>{t=clamp(t);return t*t*(3-2*t)};
  const icon=d=>'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+d+'"/></svg>';
  const play=one(".rg-play"),current=one(".rg-current");
  one(".rg-back").innerHTML=icon("M15 5l-7 7 7 7");
  one(".rg-fwd").innerHTML=icon("M9 5l7 7-7 7");
  const activeTile=r=>r.cards[mod(round(r.target),r.cards.length)];
  let active=1,visible=false,playing=!reduced.matches,ready=false;
  let hover=null,keyboard=null,drag=null,suppressClick=0,returnTo=null;
  let W,H,cold,hot,rise,gap,req=0,last=0;
  const aspect=.675;

  function card(r,clip,i) {
    const el=document.createElement("button");
    el.type="button";
    el.className="rg-screen";
    el.dataset.clip=clip.id;
    el.setAttribute("aria-label",clip.title+". Open comparison");
    el.setAttribute("aria-haspopup","dialog");
    el.innerHTML='<span class="rg-glass"><canvas width="400" height="270"></canvas><span class="rg-label" aria-hidden="true"><em></em><b>↗</b></span></span>';
    el.querySelector("em").textContent=clip.group;
    r.el.append(el);
    const ctx=el.querySelector("canvas").getContext("2d",{alpha:false});
    const poster=new Image();
    const t={r,clip,i,el,ctx,poster,label:el.querySelector(".rg-label"),video:null,drawn:null};
    ctx.canvas.style.visibility="hidden";
    poster.onload=()=>{
      if(t.drawn)return;
      const w=poster.naturalWidth/2,h=poster.naturalHeight;
      const {cw,ch,x,y}=crop(clip,w,h);
      ctx.drawImage(poster,w+x,y,cw,ch,0,0,ctx.canvas.width,ctx.canvas.height);
      ctx.canvas.style.visibility="visible";
      t.drawn=poster;
    };
    poster.onerror=()=>{
      if(!t.retried){t.retried=true;poster.src=clip.poster;return}
      if(!t.video&&visible)prepare(t);
    };
    el.onclick=e=>{
      if(e.detail&&performance.now()<suppressClick)return;
      open(t,el);
    };
    return t;
  }
  const rings=[0,1,2].map(n=>{
    const el=document.createElement("div");
    el.className="rg-ring";
    el.setAttribute("role","group");
    const rows=clips.slice(6*n,6*n+6);
    el.setAttribute("aria-label",rows[0].label);
    stage.append(el);
    const r={n,el,pos:0,target:0,direction:n===1?-1:1,focus:Number(n===active),hold:0};
    r.cards=rows.map((clip,i)=>card(r,clip,i));
    return r;
  });
  const tiles=rings.flatMap(r=>r.cards);
  const fromEvent=e=>tiles.find(t=>t.el===e.target.closest?.(".rg-screen"));

  // Cards, including stills, use only the right (stereo overlay) half.
  // The inspector alone reveals the original left half of the packed source.
  // Frame the hands in the small cards only. The inspector keeps the full view.
  const framing={
    "08":[.50,.57,1], "15":[.50,.63,1.06],
    "17":[.61,.56,1.14], "38":[.50,.65,1.18]
  };
  function crop(clip,w,h) {
    const [cx,cy,zoom]=framing[clip.id]??[.5,.53,1];
    const cw=min(w,h/aspect)/zoom,ch=min(h,w*aspect)/zoom;
    const x=max(0,min(w-cw,cx*w-cw*.5));
    const y=max(0,min(h-ch,cy*h-ch*.5));
    return {cw,ch,x,y};
  }
  function frameIndex(t){
    return min(t.clip.count-1,Math.floor(t.video.currentTime*t.clip.fps+.001));
  }
  function prepare(t){
    const v=t.video=document.createElement("video");
    v.style.opacity="0";
    v.defaultMuted=v.muted=v.playsInline=v.loop=true;
    v.preload="auto";
    v.setAttribute("aria-hidden","true");
    v.onloadedmetadata=()=>{
      const w=v.videoWidth/2,h=v.videoHeight;
      const {cw,ch,x,y}=crop(t.clip,w,h);
      v.style.width=200*w/cw+"%";
      v.style.height=100*h/ch+"%";
      v.style.left=-100*(w+x)/cw+"%";
      v.style.top=-100*y/ch+"%";
      // Open each ring on its selected cover frame. Stagger the other loops at 1×.
      const phase=mod(9+3*t.i+2*(t.r.n-1),tiles.length)/tiles.length;
      const start=t.i===0||t.clip.id==="12" ? t.clip.cue-t.clip.begin : Math.floor(phase*t.clip.count);
      v.currentTime=(start+.2)/t.clip.fps;
    };
    v.onloadeddata=v.onseeked=v.onplaying=()=>{
      if(v.readyState<2||v.seeking||t.drawn===v)return;
      v.style.opacity="1";
      t.ctx.canvas.style.visibility="hidden";
      t.drawn=v;
    };
    t.ctx.canvas.before(v);
    v.src=t.clip.loop;
    return v;
  }
  function run(t,on) {
    if(!on){
      if(t.video&&!t.video.paused)t.video.pause();
      return;
    }
    const v=t.video||prepare(t);
    if(!v.error&&v.paused&&!t.blocked&&!t.starting){
      t.starting=true;
      v.play().catch(e=>{if(e.name==="NotAllowedError")t.blocked=true})
        .finally(()=>{t.starting=false});
    }
  }
  function stopAll(){tiles.forEach(t=>run(t,false))}
  function measure(){
    W=stage.clientWidth;
    if(!W)return;
    const compact=clamp((870-W)/530);
    cold=W*mix(.218,.425,compact);
    hot=W*mix(.32,.618,compact);
    gap=max(7,W*.011);
    rise=W*.061+compact*2;
    H=rise+max(12,.016*W)+(hot+2*cold)*aspect+gap*2+max(29,W*.046);
    stage.style.height=Math.ceil(H)+"px";
    arrange();
    queue();
  }
  // Project both vertical edges of a screen onto the same curved surface.
  function arrange(){
    if(!W)return;
    const animate=playing&&visible&&!document.hidden&&!modal.open;
    let top=rise+max(12,.016*W);
    const R=W*.483,depth=clamp(1.05-W/1700)*.025+.031;
    function edge(a,base) {
      const u=abs(a),k=1.16,v=min(u,k),remain=1-sin(k);
      const x=W*.5+Math.sign(a)*R*(u<=k?sin(u):1-remain*exp(-(u-k)*cos(k)/remain));
      const bend=1-cos(v)*(u<=k?1:exp(-(u-k)*3.1));
      return {x,y:base-(rise+depth*(H*.48-base))*bend,scale:1+depth*bend};
    }
    for(const r of rings){
      const w=mix(cold,hot,r.focus),h=w*aspect;
      const step=2*Math.asin((w+gap)/(2*R)),half=Math.asin(w/(2*R));
      r.pitch=w+gap;
      r.el.style.setProperty("--rg-name",max(15,min(39,w*.102))+"px");
      r.el.style.setProperty("--rg-arrow",max(11,min(16,w*.045))+"px");
      const central=mod(round(r.pos),6);
      for(const t of r.cards){
        const {el}=t,d=mod(t.i-r.pos+3,6)-3,a=d*step;
        const l=edge(a-half,top),b=edge(a+half,top);
        const here=t.i===central,chosen=t===activeTile(r),ratio=l.scale/b.scale;
        const show=(b.x-l.x)>max(2,W*.003)&&abs(a)<2.45;
        if(el.tabIndex!==(chosen?0:-1))el.tabIndex=chosen?0:-1;
        if(!show){el.hidden=true;run(t,false);continue}
        el.hidden=false;
        el.style.width=w+"px";el.style.height=h+"px";
        const matrix=[(b.x*ratio-l.x)/w,(b.y*ratio-l.y)/w,0,(ratio-1)/w,0,l.scale,0,0,0,0,1,0,l.x,l.y,0,1];
        el.style.transform="matrix3d("+matrix.join(",")+")";
        el.style.opacity=(.95+.05*r.focus)*(1-.18*clamp(abs(a)/1.73))*smooth((3-abs(d))/.32);
        el.style.zIndex=String(100-Math.floor(10*abs(d)));
        if(t.here!==here){t.label.style.opacity=here?"1":"0";t.here=here}
        const selected=chosen&&r.n===active;
        if(selected!==t.selected){el.setAttribute("aria-current",String(selected));t.selected=selected}
        // Hover affects only ring rotation. All visible actions play at 1×.
        run(t,animate);
      }
      top+=h+gap;
    }
    const t=activeTile(rings[active]);
    if(current.dataset.clip!==t.clip.id){
      current.dataset.clip=t.clip.id;
      current.querySelector("strong").textContent=t.clip.title;
      current.querySelector(".rg-counter").textContent="0"+(t.i+1)+" / 06";
      current.setAttribute("aria-label",t.clip.title+". Open comparison");
    }
  }
  function queue(){
    if(visible&&!document.hidden&&!modal.open&&!req)req=requestAnimationFrame(tick);
  }
  function tick(now){
    req=0;
    if(!visible||document.hidden||modal.open)return;
    // Show posters during the skip, then start the visible clips together.
    if(panel.hasAttribute('data-skipping')){queue();return}
    const dt=min(60,now-last);last=now;
    let settling=false;
    for(const r of rings){
      if(r.pos!==r.target){
        if(!drag?.moved||r!==drag.r){
          r.pos=mix(r.pos,r.target,1-exp(-dt/106));
          if(abs(r.pos-r.target)<.001||reduced.matches)r.pos=r.target;
          settling=true;
        }
      }else if(playing&&hover?.r!==r&&drag?.r!==r&&keyboard!==r&&now>r.hold){
        r.target=r.pos=mod(r.pos+dt*r.direction/9000,6);
      }
      const dest=Number(r.n===active);
      if(r.focus!==dest){
        r.focus=mix(r.focus,dest,1-exp(-dt/128));
        if(abs(r.focus-dest)<.001||reduced.matches)r.focus=dest;
        settling=true;
      }
    }
    arrange();
    if(playing||settling)queue();
  }
  function choose(r,target) {
    active=r.n;r.target=round(target);r.hold=performance.now()+2600;
    if(reduced.matches)r.pos=r.target;
    arrange();queue();
  }
  function toggle(on) {
    playing=on;
    play.innerHTML=icon(on?"M8 5v14M16 5v14":"M6 4v16l13-8z");
    play.title=on?"Pause gallery":"Play gallery";
    play.setAttribute("aria-label",play.title);
    play.setAttribute("aria-pressed",String(!on));
    if(on){
      tiles.forEach(t=>t.blocked=false);
      if(visible)arrange();
    }
    else stopAll();
    queue();
  }
  const inspector=window.createGalleryInspector(modal,()=>{
    last=performance.now();
    rings[active].hold=last+2600;
    returnTo?.focus({preventScroll:true});
    queue();
  });
  function open(t,source){
    if(modal.open)return;
    returnTo=source;
    active=t.r.n;
    hover=null;
    stopAll();
    const index=t.drawn===t.video&&t.video?t.clip.begin+frameIndex(t):t.clip.cue;
    inspector.open(t.clip,(index+.2)/t.clip.frames,t.drawn);
    // Bring the inspected clip under the title without moving the background mid-dialog.
    t.r.pos=t.r.target=t.i;
    for(const r of rings)r.focus=Number(r===t.r);
    arrange();
  }
  stage.addEventListener("pointerover",e=>{
    if(e.pointerType==="mouse"&&!drag&&!modal.open)hover=fromEvent(e)??hover;
  });
  stage.addEventListener("pointerleave",()=>hover=null);
  stage.addEventListener("pointerdown",e=>{
    const t=fromEvent(e);
    if(!t||!e.isPrimary||e.button!==0||modal.open)return;
    suppressClick=0;
    drag={r:t.r,id:e.pointerId,x:e.clientX,y:e.clientY,prev:e.clientX,time:e.timeStamp,
          start:t.r.pos,pitch:t.r.pitch,v:0,moved:false};
  });
  stage.addEventListener("pointermove",e=>{
    if(!drag||drag.id!==e.pointerId)return;
    const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
    if(!drag.moved){
      if(abs(dx)<6||abs(dx)<abs(dy))return;
      drag.moved=true;hover=null;active=drag.r.n;
      stage.setPointerCapture(e.pointerId);stage.classList.add("grabbing");
    }
    drag.v=.63*drag.v+.37*(e.clientX-drag.prev)/max(8,e.timeStamp-drag.time);
    drag.prev=e.clientX;drag.time=e.timeStamp;
    drag.r.pos=drag.start-dx/drag.pitch;
    drag.r.target=round(drag.r.pos);
    queue();
  });
  function release(e){
    if(!drag||drag.id!==e.pointerId)return;
    const d=drag;drag=null;
    if(!d.moved)return;
    stage.classList.remove("grabbing");
    suppressClick=performance.now()+240;
    const inertia=e.type==="pointerup"&&e.timeStamp-d.time<100&&!reduced.matches?
      min(1.25,max(-1.25,d.v*120/d.pitch)):0;
    choose(d.r,d.r.pos-inertia);
  }
  for(const type of ["pointerup","pointercancel","lostpointercapture"])window.addEventListener(type,release);
  stage.addEventListener("dragstart",e=>e.preventDefault());
  stage.addEventListener("focusin",e=>{
    const t=fromEvent(e);
    if(t&&e.target.matches(":focus-visible")){keyboard=t.r;choose(t.r,t.i+6*round((t.r.pos-t.i)/6))}
  });
  stage.addEventListener("focusout",()=>keyboard=null);
  panel.addEventListener("keydown",e=>{
    if(e.ctrlKey||e.metaKey||e.altKey||!["ArrowLeft","ArrowRight","ArrowDown","ArrowUp"].includes(e.key))return;
    e.preventDefault();
    const base=fromEvent(e)?.r??rings[active];
    const r=rings[mod(base.n+Number(e.key==="ArrowDown")-Number(e.key==="ArrowUp"),3)];
    choose(r,round(r.target)+Number(e.key==="ArrowRight")-Number(e.key==="ArrowLeft"));
    if(fromEvent(e))activeTile(r).el.focus({preventScroll:true});
  });
  function step(n){const r=rings[active];choose(r,round(r.target)+n)}
  one(".rg-back").onclick=()=>step(-1);
  one(".rg-fwd").onclick=()=>step(1);
  current.onclick=()=>open(activeTile(rings[active]),current);
  play.onclick=()=>toggle(!playing);
  reduced.addEventListener("change",()=>toggle(!reduced.matches));
  function visibility(){
    if(!visible||document.hidden){hover=null;stopAll();return}
    last=performance.now();
    queue();
  }
  document.addEventListener("visibilitychange",visibility);
  function prime(){
    if(ready)return;
    ready=true;
    for(const t of tiles)t.poster.src=t.clip.poster;
  }
  if(location.hash==="#et-explore")prime();
  for(const link of document.querySelectorAll('a[href="#et-explore"]')){
    link.addEventListener("pointerenter",prime,{once:true});
    link.addEventListener("click",prime,{once:true});
  }
  new IntersectionObserver(([entry],watch)=>{
    if(entry.isIntersecting){prime();watch.disconnect()}
  },{rootMargin:"600px 0px"}).observe(stage);
  new IntersectionObserver(([entry])=>{
    visible=entry.isIntersecting;
    visibility();
  }).observe(stage);
  new ResizeObserver(measure).observe(panel);
  toggle(playing);
  measure();
})();
