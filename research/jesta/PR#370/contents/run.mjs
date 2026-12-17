function run(){
  const D=4,Z=8,L=32,Q=8,N=384,M=64,ROOTS=64,SEED=26121200;
  const add=(a,b)=>a.map((x,i)=>x+b[i]),sub=(a,b)=>a.map((x,i)=>x-b[i]),mul=(a,c)=>a.map(x=>x*c),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),sq=a=>dot(a,a),mse=a=>sq(a)/a.length,avg=a=>a.reduce((s,x)=>s+x,0)/a.length;
  function rng(seed){let s=seed>>>0;return ()=>{s=(s+0x6D2B79F5)>>>0;let t=Math.imul(s^(s>>>15),1|s);t^=t+Math.imul(t^(t>>>7),61|t);return ((t^(t>>>14))>>>0)/4294967296;}}
  const vec=(n,r,scale=1)=>Array.from({length:n},()=>scale*(2*r()-1));
  const mat=(n,m,r,scale=1)=>Array.from({length:n},()=>vec(m,r,scale));
  const enc=x=>x.concat([x[2],-x[0],x[3],-x[1]]).map(v=>v/Math.SQRT2);
  const zeros=(n,m)=>Array.from({length:n},()=>Array(m).fill(0));
  function checksum(data){let h=2166136261;for(const c of JSON.stringify(data)){h=Math.imul(h^c.charCodeAt(0),16777619)>>>0;}return h.toString(16).padStart(8,"0");}
  function make(seed){
    const r=rng(seed), A=mat(D,D,r,.18),B=mat(D,2,r,.8),S=mat(D,D,r,.25),T=mat(D,2,r,1.05);
    for(let i=0;i<D;i++)A[i][i]+=.28;
    function trajectory(n,shift){
      let x=vec(D,r,.4),mode=0;const rows=[];
      for(let t=0;t<n;t++){
        let cue=0;if(shift&&t%L===0){mode=r()<.5?-1:1;cue=mode;}
        const u=vec(2,r),y=A.map((a,i)=>Math.tanh(dot(a,x)+dot(B[i],u)+mode*(dot(S[i],x)+dot(T[i],u))+.025*(2*r()-1)));
        rows.push({x,u,cue,y});x=y;
      }return rows;
    }
    return {source:trajectory(384,false),dev:trajectory(N,true)};
  }
  function ridge(rows){
    const n=7,H=zeros(n,n),Y=zeros(n,Z);
    for(const row of rows){const f=[1,...row.x,...row.u],z=enc(row.y);for(let i=0;i<n;i++){for(let j=0;j<n;j++)H[i][j]+=f[i]*f[j];for(let k=0;k<Z;k++)Y[i][k]+=f[i]*z[k];}}
    for(let i=0;i<n;i++)H[i][i]+=.1;
    const aug=H.map((a,i)=>a.concat(Y[i]));
    for(let i=0;i<n;i++){let p=i;for(let j=i+1;j<n;j++)if(Math.abs(aug[j][i])>Math.abs(aug[p][i]))p=j;[aug[i],aug[p]]=[aug[p],aug[i]];const v=aug[i][i];aug[i]=mul(aug[i],1/v);for(let j=0;j<n;j++)if(j!==i)aug[j]=sub(aug[j],mul(aug[i],aug[j][i]));}
    return aug.map(a=>a.slice(n));
  }
  function pred(W,f){return Array.from({length:Z},(_,j)=>W.reduce((s,a,i)=>s+a[j]*f[i],0));}
  function features(row,h,ssm){
    const c=row.cue;
    const next=ssm?(c?[c,c]:[.97*h[0],.88*h[1]]):[c,c];
    const b=[...row.x,...row.u],f=[1,...b,...next,...b.map(x=>x*next[0]),...b.map(x=>x*next[1])];
    let k=[...mul(row.x,.65),...mul(row.u,.8),...mul(next,1.8)];k=mul(k,1/Math.sqrt(sq(k)+1e-12));
    return {next,f,k};
  }
  function schedule(n,seed){
    const r=rng(seed),g=Array(n).fill(false);
    for(let t=0;t<n;t+=L){const a=Array.from({length:L},(_,i)=>i);for(let i=L-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]];}for(const j of a.slice(0,Q))g[t+j]=true;}
    return g;
  }
  function evaluate(data,base,arm,seed,trace=false){
    const adapt=!["frozen","attention_only"].includes(arm),ssm=arm!=="no_ssm",W=zeros(21,Z);
    let h=[0,0],surprise=0,left=Q,mem=[],calls=0,updates=0,loss=0,raw=0,maxStep=0,first=[],blockCalls=0;
    const rand=arm.startsWith("random")?schedule(data.dev.length,seed+(arm==="random1"?900011:190001)):null;
    for(const row of data.source.slice(-M)){
      const f=features(row,h,ssm);mem.push({k:f.k,v:sub(enc(row.y),pred(base,[1,...row.x,...row.u]))});
    }
    for(let t=0;t<data.dev.length;t++){
      if(t%L===0){left=Q;blockCalls=0;}
      const row=data.dev[t],a=features(row,h,ssm);h=a.next;
      const b=pred(base,[1,...row.x,...row.u]),fast=pred(W,a.f),p=add(b,fast);
      const routed=arm==="always"||arm==="attention_only"||(rand?rand[t]:["adaptive","no_ssm"].includes(arm)&&left>0&&(surprise>.012||left===L-t%L));
      let output=p;
      if(routed){
        calls++;blockCalls++;left--;
        const w=mem.map(m=>Math.exp(7*dot(a.k,m.k))),den=w.reduce((s,x)=>s+x,0),retr=Array.from({length:Z},(_,j)=>mem.reduce((s,m,i)=>s+w[i]*m.v[j],0)/den);
        output=add(b,add(mul(fast,.5),mul(retr,.5)));
      }
      if(trace)first.push({routed,output:output.slice(),surprise});
      // Target first enters computation below this line.
      const z=enc(row.y),err=mse(sub(z,output)),r=sub(z,p),e=mse(r);
      raw+=err;loss+=err/(err+.05);surprise=.75*surprise+.25*e;
      if(adapt){
        let scale=.35/(.1+sq(a.f));const deltaNorm=scale*Math.sqrt(sq(a.f)*sq(r));if(deltaNorm>.1)scale*=.1/deltaNorm;
        maxStep=Math.max(maxStep,scale*Math.sqrt(sq(a.f)*sq(r)));
        for(let i=0;i<W.length;i++)for(let j=0;j<Z;j++)W[i][j]+=scale*a.f[i]*r[j];
        const wn=Math.sqrt(W.reduce((s,v)=>s+sq(v),0));if(wn>4)for(let i=0;i<W.length;i++)W[i]=mul(W[i],4/wn);
        updates++;
      }
      mem.push({k:a.k,v:sub(z,b)});if(mem.length>M)mem.shift();
      if(t%L===L-1&&["adaptive","random0","random1","no_ssm"].includes(arm)&&blockCalls!==Q)throw Error("quota");
    }
    if(!Number.isFinite(raw)||maxStep>.10000000001)throw Error("stability");
    return {loss:loss/data.dev.length,mse:raw/data.dev.length,calls,updates,maxStep,...(trace?{trace:first}:{})};
  }
  const arms=["frozen","ttt","adaptive","random0","random1","always","attention_only","no_ssm"],rows=[];
  const d0=make(SEED),b0=ridge(d0.source);let checks=0;
  if(Math.abs(sq(enc([.2,-.3,.7,.1]))-sq([.2,-.3,.7,.1]))>1e-12)throw Error("encoder isometry");checks++;
  for(const arm of arms){
    const a=evaluate(d0,b0,arm,SEED,true),b=evaluate(d0,b0,arm,SEED,true);
    if(JSON.stringify(a)!==JSON.stringify(b))throw Error("determinism "+arm);checks++;
    const future=JSON.parse(JSON.stringify(d0));future.dev[64].y=[99,99,99,99];
    const c=evaluate(future,b0,arm,SEED,true);
    if(JSON.stringify(a.trace.slice(0,65))!==JSON.stringify(c.trace.slice(0,65)))throw Error("future leakage "+arm);checks++;
  }
  for(let i=0;i<ROOTS;i++){
    const seed=SEED+i,data=make(seed),base=ridge(data.source),out={};
    for(const arm of arms)out[arm]=evaluate(data,base,arm,seed);
    rows.push({seed,sourceChecksum:checksum(data.source),devChecksum:checksum(data.dev),out});
  }
  const aggregate=Object.fromEntries(arms.map(a=>[a,{loss:avg(rows.map(r=>r.out[a].loss)),mse:avg(rows.map(r=>r.out[a].mse)),calls:avg(rows.map(r=>r.out[a].calls)),updates:avg(rows.map(r=>r.out[a].updates))}]));
  const effects=rows.map(r=>(r.out.random0.loss+r.out.random1.loss)/2-r.out.adaptive.loss),shams=rows.map(r=>r.out.random0.loss-r.out.random1.loss);
  const rr=rng(1726261),bs=Array.from({length:2000},()=>avg(Array.from({length:ROOTS},()=>effects[Math.floor(rr()*ROOTS)]))).sort((a,b)=>a-b);
  const pilot={schema_version:1,experiment_id:"JESTA-01",independent_unit:"independent synthetic dynamics/source-fit root",alpha:"0.05",scientific_min_effect:"0.02",target_effect:"0.05",measurement_resolution:"0.000001",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:6,confirm_units_planned:128,pilot_from_development_only:true,heldout_sealed:false,units_independent:true,pilot:rows.map((r,i)=>({unit_id:String(r.seed),paired_effect:effects[i].toFixed(10),sham_effects:[shams[i].toFixed(10)]}))};
  return {protocol:"JESTA-01 v1",engine:"ECMAScript V8 Number; deterministic Mulberry32",checks,roots:ROOTS,steps:N,arms,aggregate,primary:{mean:avg(effects),wins:effects.filter(x=>x>0).length,losses:effects.filter(x=>x<0).length,bootstrap95:[bs[50],bs[1949]],maxAbsSham:Math.max(...shams.map(Math.abs))},rows,pilot};
}
console.log(JSON.stringify(run(), null, 2));
