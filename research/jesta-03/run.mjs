function run(){
  const D=4,Z=8,L=32,Q=8,N=384,M=64;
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


  const FIT=26121400,CAL=26121500,DEV=26121600;
  const fitN=32,calN=16,devN=64, gain=.5, clip=x=>Math.max(-6,Math.min(6,x));
  const bounded=e=>e/(e+.05);
  function trace(seed,mutate=-1){
    const data=make(seed),sourceChecksum=checksum(data.source),devChecksum=checksum(data.dev);
    if(mutate>=0)data.dev[mutate].y=[99,99,99,99];
    const base=ridge(data.source), W=zeros(21,Z),mem=[];
    const basepred=row=>pred(base,[1,...row.x,...row.u]);
    for(const row of data.source.slice(-M)){const a=features(row,[0,0],true);mem.push({k:a.k,f:a.f,r:sub(enc(row.y),basepred(row))});}
    let h=[0,0],surprise=0,prev=Array(Z).fill(0),prevBenefit=0,maxStep=0,identityError=0;
    const rows=[];
    function retrieval(q,items){
      const a=items.map(m=>Math.exp(7*dot(q,m.k))),den=a.reduce((s,x)=>s+x,0);
      const pool=(key,n)=>Array.from({length:n},(_,j)=>items.reduce((s,m,i)=>s+a[i]*m[key][j],0)/den);
      const rbar=pool("r",Z),fbar=pool("f",21);
      return {d:sub(rbar,pred(W,fbar)),peak:Math.max(...a)/den,entropy:-a.reduce((s,x)=>s+(x/den)*Math.log(x/den),0)};
    }
    for(let t=0;t<N;t++){
      const row=data.dev[t],a=features(row,h,true);h=a.next;
      const b=basepred(row),fast=pred(W,a.f),p=add(b,fast);
      // Eight fixed-stride cache entries, no full-head value or current target in features.
      const sketch=retrieval(a.k,mem.filter((_,i)=>i%8===7));
      const off=t%L,wn=Math.sqrt(W.reduce((s,v)=>s+sq(v),0));
      const x=[off/(L-1),Math.abs(h[0]),Math.abs(h[1]),Math.abs(row.cue),sq(row.x),sq(row.u),sq(p),sq(fast),wn,surprise,sq(prev),dot(prev,p),dot(prev,fast)];
      const extra=[sq(sketch.d),dot(prev,sketch.d),dot(fast,sketch.d),dot(p,sketch.d),sketch.peak,sketch.entropy];
      // Full head evaluated in the shadow harness for all outcomes only.
      const d=retrieval(a.k,mem).d,yhat=add(p,mul(d,gain));
      const z=enc(row.y),e=sub(z,p),raw0=mse(e),raw1=mse(sub(z,yhat)),delta=raw0-raw1;
      const identity=(2*gain*dot(e,d)-gain*gain*sq(d))/Z;
      identityError=Math.max(identityError,Math.abs(delta-identity));
      if(identityError>1e-9)throw Error("utility identity");
      const benefit=bounded(raw0)-bounded(raw1);
      rows.push({x,extra,raw0,raw1,loss0:bounded(raw0),loss1:bounded(raw1),benefit,surprise});
      surprise=.75*surprise+.25*raw0;prev=e;prevBenefit=benefit;
      let scale=.35/(.1+sq(a.f));const n=scale*Math.sqrt(sq(a.f)*sq(e));if(n>.1)scale*=.1/n;
      maxStep=Math.max(maxStep,scale*Math.sqrt(sq(a.f)*sq(e)));
      for(let i=0;i<W.length;i++)for(let j=0;j<Z;j++)W[i][j]+=scale*a.f[i]*e[j];
      const norm=Math.sqrt(W.reduce((s,v)=>s+sq(v),0));if(norm>4)for(let i=0;i<W.length;i++)W[i]=mul(W[i],4/norm);
      mem.push({k:a.k,f:a.f,r:sub(z,b)});if(mem.length>M)mem.shift();
    }
    if(maxStep>.10000000001)throw Error("update dose");
    return {seed,sourceChecksum,devChecksum,identityError,maxStep,rows};
  }
  const expand=(v,mu,sd)=>{const z=v.map((x,i)=>clip((x-mu[i])/sd[i]));return [1,...z,...z.map(x=>x*x)];};
  function solve(A,b){
    let H=A.map((v,i)=>v.concat(b[i])),n=A.length;
    for(let i=0;i<n;i++){let j=i;for(let k=i+1;k<n;k++)if(Math.abs(H[k][i])>Math.abs(H[j][i]))j=k;[H[i],H[j]]=[H[j],H[i]];if(Math.abs(H[i][i])<1e-12)throw Error("singular");H[i]=mul(H[i],1/H[i][i]);for(let k=0;k<n;k++)if(k!==i)H[k]=sub(H[k],mul(H[i],H[k][i]));}
    return H.map(v=>v[n]);
  }
  function fit(roots,sketch,shuffle=false){
    const data=roots.flatMap(r=>r.rows), X=data.map(r=>sketch?r.x.concat(r.extra):r.x),Y=data.map(r=>r.benefit);
    if(shuffle){const r=rng(99173);for(let i=Y.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[Y[i],Y[j]]=[Y[j],Y[i]];}}
    const mu=X[0].map((_,i)=>avg(X.map(x=>x[i]))),sd=mu.map((m,i)=>Math.max(1e-8,Math.sqrt(avg(X.map(x=>(x[i]-m)**2)))));
    const d=1+2*mu.length,H=zeros(d,d),Y1=Array(d).fill(0);
    for(let t=0;t<X.length;t++){const a=expand(X[t],mu,sd);for(let i=0;i<d;i++){Y1[i]+=a[i]*Y[t];for(let j=0;j<d;j++)H[i][j]+=a[i]*a[j];}}
    for(let i=1;i<d;i++)H[i][i]+=10;H[0][0]+=1e-6;
    return {mu,sd,w:solve(H,Y1),sketch};
  }
  const predict=(model,r)=>dot(model.w,expand(model.sketch?r.x.concat(r.extra):r.x,model.mu,model.sd));
  // Empirical independent-score finite horizon DP on calibration-only data.
  // Threshold at offset t, quota k is V(t+1,k)-V(t+1,k-1).
  function thresholds(roots,score){
    const V=zeros(L+1,Q+1),T=zeros(L,Q+1);
    for(let t=L-1;t>=0;t--){
      const samples=roots.flatMap(r=>r.rows.filter((_,i)=>i%L===t).map(score)),n=L-t;
      for(let k=1;k<=Math.min(Q,n);k++){
        if(k===n){V[t][k]=avg(samples)+V[t+1][k-1];continue;}
        const a=V[t+1][k],b=V[t+1][k-1];T[t][k]=a-b;
        V[t][k]=avg(samples.map(s=>Math.max(a,s+b)));
      }
    }return T;
  }
  function route(rows,score,T){
    let left=Q;return rows.map((r,t)=>{const off=t%L;if(!off)left=Q;const go=left>0&&(left===L-off||score(r)>=T[off][left]);if(go)left--;if(off===L-1&&left!==0)throw Error("quota");return go;});
  }
  const fitRoots=Array.from({length:fitN},(_,i)=>trace(FIT+i)),calRoots=Array.from({length:calN},(_,i)=>trace(CAL+i));
  const models={cheap:fit(fitRoots,false),sketch:fit(fitRoots,true),shuffled:fit(fitRoots,true,true)};
  const scorers={cheap:r=>predict(models.cheap,r),sketch:r=>predict(models.sketch,r),shuffled:r=>predict(models.shuffled,r),magnitude:r=>r.extra[0]};
  const T=Object.fromEntries(Object.entries(scorers).map(([k,s])=>[k,thresholds(calRoots,s)]));
  function gates(root){
    const rows=root.rows,out={ttt:rows.map(()=>false),always:rows.map(()=>true),random0:schedule(N,root.seed+900011),random1:schedule(N,root.seed+190001),periodic:rows.map((_,t)=>t%4===0),periodic1:rows.map((_,t)=>t%4===1)};
    let left=Q;
    out.surprise=rows.map((r,t)=>{const off=t%L;if(!off)left=Q;const go=left>0&&(r.surprise>.012||left===L-off);if(go)left--;return go;});
    for(const k of Object.keys(scorers))out[k]=route(rows,scorers[k],T[k]);
    out.oracle=rows.map(()=>false);
    for(let t=0;t<N;t+=L){const ids=Array.from({length:L},(_,i)=>t+i).sort((a,b)=>rows[b].benefit-rows[a].benefit||a-b);for(const i of ids.slice(0,Q))out.oracle[i]=true;}
    return out;
  }
  const arms=["ttt","always","random0","random1","periodic","periodic1","surprise","cheap","sketch","magnitude","shuffled","oracle"];
  function evaluate(root){
    const g=gates(root),out={};
    for(const a of arms){
      const m=g[a],calls=m.filter(Boolean).length;
      if(!["ttt","always"].includes(a))for(let t=0;t<N;t+=L)if(m.slice(t,t+L).filter(Boolean).length!==Q)throw Error("arm quota "+a);
      const loss=avg(root.rows.map((r,i)=>m[i]?r.loss1:r.loss0)),mse1=avg(root.rows.map((r,i)=>m[i]?r.raw1:r.raw0));
      out[a]={loss,mse:mse1,calls,routeBits:m.map(Number).join("")};
    }
    return out;
  }
  let checks=0;
  const a=trace(DEV),b=trace(DEV),c=trace(DEV,64);
  if(JSON.stringify(a)!==JSON.stringify(b))throw Error("replay");checks++;
  const ga=gates(a),gc=gates(c);
  if(JSON.stringify(a.rows.slice(0,65).map(r=>[r.x,r.extra,r.surprise]))!==JSON.stringify(c.rows.slice(0,65).map(r=>[r.x,r.extra,r.surprise])))throw Error("feature leak");checks++;
  for(const k of arms.filter(x=>x!=="oracle")){if(JSON.stringify(ga[k].slice(0,65))!==JSON.stringify(gc[k].slice(0,65)))throw Error("route leak "+k);checks++;}
  const rows=Array.from({length:devN},(_,i)=>{const root=trace(DEV+i),out=evaluate(root);return {seed:root.seed,sourceChecksum:root.sourceChecksum,devChecksum:root.devChecksum,identityError:root.identityError,maxStep:root.maxStep,out};});
  const agg=Object.fromEntries(arms.map(a=>[a,{loss:avg(rows.map(r=>r.out[a].loss)),mse:avg(rows.map(r=>r.out[a].mse)),calls:avg(rows.map(r=>r.out[a].calls))}]));
  const dif=(a,b)=>rows.map(r=>r.out[a].loss-r.out[b].loss);
  const effects={primary_periodic_vs_sketch:dif("periodic","sketch"),random_vs_sketch:rows.map(r=>(r.out.random0.loss+r.out.random1.loss)/2-r.out.sketch.loss),surprise_vs_sketch:dif("surprise","sketch"),cheap_vs_sketch:dif("cheap","sketch"),magnitude_vs_sketch:dif("magnitude","sketch"),shuffled_vs_sketch:dif("shuffled","sketch"),ttt_vs_sketch:dif("ttt","sketch"),sketch_vs_oracle:dif("sketch","oracle"),always_vs_sketch:dif("always","sketch")};
  const contrasts=Object.fromEntries(Object.entries(effects).map(([k,e])=>{const r=rng(317272),bs=Array.from({length:2000},()=>avg(Array.from({length:devN},()=>e[Math.floor(r()*devN)]))).sort((a,b)=>a-b);return [k,{mean:avg(e),wins:e.filter(x=>x>0).length,losses:e.filter(x=>x<0).length,bootstrap95:[bs[50],bs[1949]]}];}));
  const sh0=dif("random0","random1"),sh1=dif("periodic","periodic1");
  const pilot={schema_version:1,experiment_id:"JESTA-03",independent_unit:"independent development dynamics and nominal fit, conditional on shared frozen controller",alpha:"0.05",scientific_min_effect:"0.02",target_effect:"0.05",measurement_resolution:"0.000001",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:9,confirm_units_planned:128,pilot_from_development_only:true,heldout_sealed:false,units_independent:true,pilot:rows.map((r,i)=>({unit_id:String(r.seed),paired_effect:effects.primary_periodic_vs_sketch[i].toFixed(10),sham_effects:[sh0[i].toFixed(10),sh1[i].toFixed(10)]}))};
  return {protocol:"JESTA-03 v1",engine:"V8 Number",checks,utilityIdentityChecks:(fitN+calN+devN)*N,maxUtilityIdentityError:Math.max(...fitRoots.map(r=>r.identityError),...calRoots.map(r=>r.identityError),...rows.map(r=>r.identityError)),models,thresholds:T,fitRoots:fitRoots.map(({seed,sourceChecksum,devChecksum})=>({seed,sourceChecksum,devChecksum})),calRoots:calRoots.map(({seed,sourceChecksum,devChecksum})=>({seed,sourceChecksum,devChecksum})),roots:devN,steps:N,aggregate:agg,contrasts,rows,pilot};

}
console.log(JSON.stringify(run(),null,2));
