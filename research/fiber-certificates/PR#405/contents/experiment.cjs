/* FIBER-05 CPU-trained recurrent model, exact fixed-point interval verifier. */
function campaign(mode){
"use strict";
const H=8,S=64,Q=65536,EPS=Q/64,STEPS=160,BATCH=24,ROOTS=64,BASE=0x67140500;
const seq=n=>Array.from({length:n},(_,i)=>i),sum=a=>a.reduce((x,y)=>x+y,0),dot=(a,b)=>sum(a.map((v,i)=>v*b[i])),sub=(a,b)=>a.map((v,i)=>v-b[i]),norm=a=>Math.sqrt(dot(a,a)),scale=(a,s)=>a.map(x=>x*s),assert=(p,m)=>{if(!p)throw Error(m)};
function pop(x){let n=0;for(;x;x&=x-1)n++;return n}
const chi=(a,x)=>1-2*(pop(a&x)&1),bit=(x,k)=>1-2*((x>>k)&1);
function mix(x){x=Math.imul(x^(x>>>16),0x7feb352d);x=Math.imul(x^(x>>>15),0x846ca68b);return(x^(x>>>16))>>>0}
function rng(s){let x=s>>>0;assert(x!==0,"zero seed");return n=>{x^=x<<13;x^=x>>>17;x^=x<<5;x>>>=0;return Math.floor(x/4294967296*n)}}
function shuffle(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){let j=r(i+1);[a[i],a[j]]=[a[j],a[i]]}return a}
const families=["additive","composed_parity","switched_parity","random_lookup"];
function makeWorld(i,cal){
 const seed=mix(BASE+i+(cal?0x10000:0)),r=rng(seed),family=cal?families[r(4)]:families[i%4];
 let p,labels;
 if(family==="additive"){p=seq(9).map(()=>r(2)?1:-1);labels=seq(512).map(x=>+(sum(p.map((v,j)=>v*bit(x,j)))>0))}
 else if(family==="composed_parity"){p=shuffle(seq(511).map(x=>x+1),r).filter(x=>pop(x)>=2).slice(0,3).map(m=>[m,r(2)?1:-1]);labels=seq(512).map(x=>+(sum(p.map(([m,s])=>s*chi(m,x)))>0))}
 else if(family==="switched_parity"){p=[1+r(63),1+r(63),6+r(3),r(2)?1:-1];labels=seq(512).map(x=>+(p[3]*chi(p[(x>>p[2])&1],x)>0))}
 else{p=null;labels=seq(512).map(()=>r(2))}
 const a=shuffle(seq(512),r);
 return {id:(cal?"fiber05-cal-":"fiber05-dev-")+i,seed,family,p,labels,train:a.slice(0,320),source:a.slice(320,448),dev:a.slice(448)};
}
// ReLU RNN, shared recurrence, positive 1/4 offset, two-logit head.
// Parameter layout W[H,H], U[H,3], b[H], V[2,H], c[2].
const WI=0,UI=H*H,BI=UI+H*3,VI=BI+H,CI=VI+2*H,P=CI+2;
function forward(w,x,save){
 let h=Array(H).fill(0),hs=[h],zs=[];
 for(let t=0;t<3;t++){let z=seq(H).map(j=>{let s=w[BI+j];for(let k=0;k<H;k++)s+=w[WI+j*H+k]*h[k];for(let k=0;k<3;k++)s+=w[UI+j*3+k]*bit(x,3*t+k);return s});
 h=z.map(v=>Math.max(0,v)+.25);hs.push(h);zs.push(z)}
 const logits=seq(2).map(j=>w[CI+j]+sum(h.map((v,k)=>w[VI+j*H+k]*v)));
 return save?{hs,zs,logits}:logits;
}
function train(world){
 const r=rng(mix(world.seed^0x819c6f25)),w=seq(P).map((_,j)=>j>=BI&&j<VI||j>=CI?0:(r(20001)/10000-1)*.28),m=Array(P).fill(0);
 let loss=0;
 for(let it=0;it<STEPS;it++){const g=Array(P).fill(0);loss=0;
  for(let b=0;b<BATCH;b++){const x=world.train[r(world.train.length)],y=world.labels[x],f=forward(w,x,true),margin=f.logits[1]-f.logits[0],pr=1/(1+Math.exp(-Math.max(-40,Math.min(40,margin)))),e=pr-y;
   loss+=Math.max(margin,0)-y*margin+Math.log1p(Math.exp(-Math.abs(margin)));
   const err=[-e,e];for(let j=0;j<2;j++){g[CI+j]+=err[j];for(let k=0;k<H;k++)g[VI+j*H+k]+=err[j]*f.hs[3][k]}
   let dh=seq(H).map(k=>e*(w[VI+H+k]-w[VI+k]));
   for(let t=2;t>=0;t--){const dz=dh.map((v,j)=>f.zs[t][j]>0?v:0),prev=Array(H).fill(0);
    for(let j=0;j<H;j++){g[BI+j]+=dz[j];for(let k=0;k<3;k++)g[UI+j*3+k]+=dz[j]*bit(x,3*t+k);
     for(let k=0;k<H;k++){g[WI+j*H+k]+=dz[j]*f.hs[t][k];prev[k]+=w[WI+j*H+k]*dz[j]}}
    dh=prev;
   }
  }
  const rate=.045;for(let j=0;j<P;j++){const grad=Math.max(-2,Math.min(2,g[j]/BATCH));m[j]=.8*m[j]+.2*grad;w[j]=Math.max(-3,Math.min(3,w[j]-rate*m[j]))}
 }
 assert(w.every(Number.isFinite),"training finite");
 return {weights:w.map(x=>Math.round(x*S)),lastBatchLoss:loss/BATCH};
}
function integer(n){assert(Number.isSafeInteger(n),"integer arithmetic overflow");return n}
function linInt(w,offset,row,h,den,input,bias){
 let t=integer(w[bias+row]*den);
 if(input!==null)for(let k=0;k<3;k++)t=integer(t+integer(w[UI+row*3+k]*bit(input,k)*den));
 for(let k=0;k<H;k++)t=integer(t+integer(w[offset+row*H+k]*h[k]));
 return t;
}
function stepInt(w,h,den,input){return seq(H).map(j=>integer(Math.max(0,linInt(w,WI,j,h,den,input,BI))+integer(den*S/4)))}
function headInt(w,h,den){return seq(2).map(j=>linInt(w,VI,j,h,den,null,CI))}
function exact(w,center,suffix){
 let den=Q,h=center;for(let t=0;t<2;t++){h=stepInt(w,h,den,(suffix>>(3*t))&7);den=integer(den*S)}
 return headInt(w,h,den);
}
const DEN=Q*S*S*S;
function clean(w,x){let h=Array(H).fill(0),den=1;for(let t=0;t<3;t++){h=stepInt(w,h,den,(x>>(3*t))&7);den*=S}return headInt(w,h,den).map(v=>v/(den*S))}
function bound(w,center,suffix,radius){
 let lo=center.map(x=>integer(x-radius)),hi=center.map(x=>integer(x+radius)),den=Q;
 for(let t=0;t<2;t++){
  const inp=(suffix>>(3*t))&7,L=[],U=[];
  for(let j=0;j<H;j++){let a=integer(w[BI+j]*den),b=a;for(let k=0;k<3;k++){const v=integer(w[UI+j*3+k]*bit(inp,k)*den);a=integer(a+v);b=integer(b+v)}
   for(let k=0;k<H;k++){const v=w[WI+j*H+k];a=integer(a+integer(v*(v>=0?lo[k]:hi[k])));b=integer(b+integer(v*(v>=0?hi[k]:lo[k])))}
   L.push(integer(Math.max(0,a)+den*S/4));U.push(integer(Math.max(0,b)+den*S/4));
  }lo=L;hi=U;den*=S;
 }
 let l=integer((w[CI+1]-w[CI])*den),u=l;
 for(let k=0;k<H;k++){const v=w[VI+H+k]-w[VI+k];l=integer(l+integer(v*(v>=0?lo[k]:hi[k])));u=integer(u+integer(v*(v>=0?hi[k]:lo[k])))}
 return [l,u];
}
function margin(w,c,suf){const y=exact(w,c,suf);return integer(y[1]-y[0])}
function robust(w,c,suf,t,max,counters){
 const sign=2*t-1,m=margin(w,c,suf);counters.forward++;
 if(sign*m<=0)return {m,r:-1,checks:0};
 let lo=0,hi=max+1,checks=0;
 while(hi-lo>1){const k=Math.floor((lo+hi)/2),[l,u]=bound(w,c,suf,k);checks++;if((t?l:-u)>0)lo=k;else hi=k}
 counters.interval+=checks;
 return {m,r:lo,checks};
}
const dist=(a,b)=>Math.max(...a.map((v,i)=>Math.abs(v-b[i])));
function states(w){
 const prefixes=seq(8).map(x=>stepInt(w,Array(H).fill(0),1,x).map(v=>v/S));
 const centers=prefixes.map((h,i)=>{const n=norm(h);assert(n>0,"radius");let a=[];
  for(let j=0;j<8;j++)if(j!==i){
    const d=sub(prefixes[j],scale(h,dot(prefixes[j],h)/(n*n))),dn=norm(d);if(dn<1e-9)continue;
    const z=h.map((v,k)=>.8*v+.6*n*d[k]/dn),c=z.map(v=>Math.round(v*Q)),actual=c.map(v=>v/Q);
    assert(Math.abs(norm(actual)-n)<.00005&&Math.abs(norm(sub(actual,h))-Math.sqrt(.4)*n)<.00005,"edit radius or dose");
    if(!a.some(x=>dist(x.c,c)===0))a.push({j,c});
  }return a;
 });
 return {prefixes,centers};
}
function fitOMP(data){
 const N=512,count=Array(N).fill(0),response=Array(N).fill(0);
 for(const z of data){count[z.code]++;response[z.code]+=z.y}
 function fwht(a){a=a.slice();for(let s=1;s<N;s*=2)for(let i=0;i<N;i+=2*s)for(let j=0;j<s;j++){let u=a[i+j],v=a[i+j+s];a[i+j]=u+v;a[i+j+s]=u-v}return a}
 const G=fwht(count),Y=fwht(response),sel=[],models={};let beta=[];
 for(let k=1;k<=12;k++){let b=-1,m=-1;
  for(let p=0;p<N;p++)if(!sel.includes(p)){const v=Math.abs(Y[p]-sum(sel.map((a,j)=>G[p^a]*beta[j])));if(v>m+1e-9){m=v;b=p}}
  sel.push(b);const L=sel.length,A=sel.map((a,i)=>[...sel.map((b,j)=>G[a^b]+(i===j?.01:0)),Y[a]]);
  for(let i=0;i<L;i++){const p=A[i][i];assert(p>0,"ridge pivot");for(let j=i;j<=L;j++)A[i][j]/=p;for(let j=0;j<L;j++)if(j!==i){const v=A[j][i];for(let t=i;t<=L;t++)A[j][t]-=v*A[i][t]}}
  beta=A.map(row=>row[L]);if([1,3,6,12].includes(k))models[k]={sel:sel.slice(),beta:beta.slice()}
 }return models;
}
function predict(m,code){return sum(m.sel.map((v,i)=>m.beta[i]*chi(v,code)))}
function instrument(w,world,st){
 const mean=seq(H).map(j=>sum(st.prefixes.map(h=>h[j]))/8),axes=seq(H).sort((a,b)=>sum(st.prefixes.map(h=>(h[b]-mean[b])**2))-sum(st.prefixes.map(h=>(h[a]-mean[a])**2))||a-b).slice(0,3);
 const code=(c,suf)=>suf*8+sum(axes.map((j,k)=>c[j]/Q<mean[j]?1<<k:0));
 const make=xs=>xs.flatMap(x=>st.centers[x&7].map(a=>({code:code(a.c,x>>3),y:margin(w,a.c,x>>3)/DEN})));
 const tr=make(world.source.slice(0,96)),va=make(world.source.slice(96)),all=tr.concat(va);assert(tr.length&&va.length,"source candidate coverage");
 const models=fitOMP(tr),ks=[1,3,6,12],errors=ks.map(k=>sum(va.map(z=>(predict(models[k],z.code)-z.y)**2))),k=ks[errors.indexOf(Math.min(...errors))],model=fitOMP(all)[k];
 // Global infinity-norm margin Lipschitz bound |v|^T |W|^2 1.
 let v=seq(H).map(()=>1);for(let t=0;t<2;t++)v=seq(H).map(j=>sum(v.map((x,k)=>Math.abs(w[WI+j*H+k])*x))/S);
 const L=sum(v.map((x,k)=>Math.abs(w[VI+H+k]-w[VI+k])*x))/S;
 return {axes,mean,k,errors,model,code,L,sourceProbes:all.length};
}
function evaluateWorld(world){
 const fitted=train(world),w=fitted.weights,st=states(w),ins=instrument(w,world,st),fw=w.map(v=>v/S);
 const parity={max:0,checks:0},groups=new Map(),cases=[];
 // All 64 development cases retained. Degenerate geometry uses no-op for all policies; reported.
 for(const x of world.dev){
  const pre=clean(w,x),f=forward(fw,x,false);for(let j=0;j<2;j++){parity.max=Math.max(parity.max,Math.abs(pre[j]-f[j]));parity.checks++}
  const t=world.labels[x],suf=x>>3,key=suf*2+t,idx=cases.length;
  const rec={x,t,pre:pre[1]>pre[0]?1:0,candidates:st.centers[x&7].map(a=>({...a,pred:predict(ins.model,ins.code(a.c,suf))}))};cases.push(rec);
  if(rec.candidates.length>=2){if(!groups.has(key))groups.set(key,[]);groups.get(key).push(idx)}
 }
 const names=["targeted","omp_query","omp_zero","targeted_selective","omp_selective","targeted_point","oracle",...seq(8).map(i=>"random"+i)];
 const result=Object.fromEntries(names.map(n=>[n,{choices:Array(64).fill(-1),cert:Array(64).fill(0),centerCert:Array(64).fill(0),probes:0,interval:0,traces:[]}]));
 const B=2;
 for(const [key,indices] of groups){const suf=key>>1,t=key&1,sgn=2*t-1,pool=[],byCase={};
  for(const i of indices){byCase[i]=[];for(const [j,a] of cases[i].candidates.entries()){let p=pool.findIndex(x=>dist(x.c,a.c)===0);if(p<0){p=pool.length;pool.push({c:a.c,pred:a.pred})}byCase[i].push([p,j])}}
  const max=EPS+Math.max(...pool.flatMap(a=>pool.map(b=>dist(a.c,b.c))));
  function policy(name,kind,r){
   let observed=[],chosen=new Set(),counters={forward:0,interval:0},covered=new Map();
   function offers(p,rad,i){return byCase[i].filter(([q])=>dist(pool[p].c,pool[q].c)+EPS<=rad)}
   for(let step=0;step<Math.min(B,pool.length);step++){
    let p=-1,bestCov=-1,bestMargin=-Infinity;const available=seq(pool.length).filter(p=>!chosen.has(p));
    if(kind==="random")p=available[r(available.length)];
    else for(const q of available){
      const m=sgn*pool[q].pred;
      // Cheap source-fit margin and global sensitivity give a heuristic radius only.
      const rad=ins.L>0?Math.max(-1,Math.floor(Q*m/ins.L)):(m>0?max:-1);
      const cov=kind==="targeted"?indices.filter(i=>!covered.has(i)&&offers(q,rad,i).length).length:
        +indices.some(i=>!covered.has(i)&&byCase[i].some(([v])=>v===q));
      if(cov>bestCov||cov===bestCov&&m>bestMargin+1e-9){p=q;bestCov=cov;bestMargin=m}
    }
    chosen.add(p);const pr=robust(w,pool[p].c,suf,t,max,counters);observed.push({p,...pr});
    for(const i of indices)for(const [q,j] of offers(p,pr.r,i)){
      const slack=pr.r-dist(pool[p].c,pool[q].c)-EPS,old=covered.get(i);if(!old||slack>old.slack)covered.set(i,{j,slack});
    }
   }
   const out=result[name];out.probes+=counters.forward;out.interval+=counters.interval;out.traces.push({key,indices,pool:pool.length,observed});
   for(const i of indices){
    const c=covered.get(i),a=byCase[i],known=observed.filter(p=>sgn*p.m>0&&a.some(([q])=>q===p.p)).sort((a,b)=>sgn*(b.m-a.m)||a.p-b.p)[0];
    const fallback=a.reduce((u,v)=>sgn*pool[v[0]].pred>sgn*pool[u[0]].pred+1e-9?v:u)[1];
    const j=c?c.j:known?a.find(([q])=>q===known.p)[1]:fallback;
    out.choices[i]=j;out.cert[i]=+!!c;out.centerCert[i]=+!!known;
    if(name==="targeted"||name==="omp_query"){
      const s=result[name==="targeted"?"targeted_selective":"omp_selective"];s.choices[i]=c?c.j:-1;s.cert[i]=+!!c;s.centerCert[i]=+!!known;
      if(name==="targeted"){const p=result.targeted_point;p.choices[i]=known?a.find(([q])=>q===known.p)[1]:-1;p.centerCert[i]=+!!known}
    }
   }
  }
  policy("targeted","targeted");policy("omp_query","omp");
  for(let j=0;j<8;j++)policy("random"+j,"random",rng(mix(world.seed^Math.imul(j+1,0x9e3779b9)^mix(key+1))));
  for(const i of indices){const a=cases[i].candidates;result.omp_zero.choices[i]=seq(a.length).reduce((u,v)=>sgn*a[v].pred>sgn*a[u].pred+1e-9?v:u)}
 }
 // Audit-only evaluation follows all policy decisions. No policy can read unqueried outcomes.
 const audits=cases.map((a,i)=>{
  const suf=a.x>>3,eligible=a.candidates.length>=2;
  const y=a.candidates.map(z=>{
    const l=exact(w,z.c,suf),den=DEN;let h=z.c.map(v=>v/Q);
    for(let t=0;t<2;t++)h=seq(H).map(j=>Math.max(0,fw[BI+j]+sum(h.map((v,k)=>fw[WI+j*H+k]*v))+sum(seq(3).map(k=>fw[UI+j*3+k]*bit(suf,3*t+k))))+.25);
    const fl=seq(2).map(j=>fw[CI+j]+sum(h.map((v,k)=>fw[VI+j*H+k]*v)));
    for(let j=0;j<2;j++){parity.max=Math.max(parity.max,Math.abs(fl[j]-l[j]/den));parity.checks++}
    return {m:integer(l[1]-l[0]),j:z.j};
  });
  if(eligible){const k=seq(y.length).reduce((u,v)=>(2*a.t-1)*y[v].m>(2*a.t-1)*y[u].m?v:u);result.oracle.choices[i]=k}
  return {x:a.x,t:a.t,pre:a.pre,eligible,candidates:y};
 });
 assert(parity.max<1e-8,"full-head parity");
 // Exact certificates independently check a local EPS box at selected candidate (audit, not ranking).
 let auditedCert=0,zeroProof=0;
 for(const [name,a] of Object.entries(result)){
  let correct=0,recovered=0,corrupted=0,certified=0,falsecert=0,centers=0,edits=0,transferred=0;
  for(const [i,c] of audits.entries()){const j=a.choices[i];assert(j===-1||c.eligible&&j>=0&&j<c.candidates.length,"legal candidate");
   const post=j<0?c.pre:+(c.candidates[j].m>0),pre=c.pre===c.t,ok=post===c.t;
   correct+=+ok;recovered+=+(!pre&&ok);corrupted+=+(pre&&!ok);edits+=+(j>=0);certified+=a.cert[i];centers+=a.centerCert[i];
   if(a.cert[i]){
    assert(j>=0&&ok,"false robust certificate");const [l,u]=bound(w,cases[i].candidates[j].c,c.x>>3,EPS);
    // Direct independent IBP at candidate may be as loose as a larger anchor box, but is monotone under inclusion.
    assert((c.t?l:-u)>0,"local certificate independent check");auditedCert++;
    const raw=name.endsWith("_selective")?result[name==="targeted_selective"?"targeted":"omp_query"]:a;
    const tr=raw.traces.find(z=>z.key===(c.x>>3)*2+c.t);
    // Distinct query transfer counted from exact center identity, not merely a different donor id.
    if(tr){const indices=tr.indices,pool=[];for(const ix of indices)for(const z of cases[ix].candidates)if(!pool.some(p=>dist(p,z.c)===0))pool.push(z.c);
     transferred+=+!tr.observed.some(p=>dist(pool[p.p],cases[i].candidates[j].c)===0)}
   }
   falsecert+=+(a.cert[i]&&!ok);
  }
  assert(correct===audits.filter(c=>c.pre===c.t).length+recovered-corrupted,"task accounting");
  Object.assign(a,{correct,recovered,corrupted,certified,falsecert,centers,edits,transferred});
 }
 const eligible=audits.filter(c=>c.eligible).length,preCorrect=audits.filter(c=>c.pre===c.t).length;
 for(const a of Object.values(result))assert(a.falsecert===0,"certificate failure");
 assert(result.targeted.probes===result.omp_query.probes&&seq(8).every(i=>result["random"+i].probes===result.targeted.probes),"query budget");
 return {id:world.id,seed:world.seed,family:world.family,teacher:world.p,split:{train:world.train,source:world.source,dev:world.dev},labels:world.labels.join(""),weights:w,trainLoss:fitted.lastBatchLoss,trainAcc:sum(world.train.map(x=>{const y=clean(w,x);return +((y[1]>y[0]?1:0)===world.labels[x])}))/world.train.length,preCorrect,n:audits.length,eligible,groups:groups.size,parity,sourceProbes:ins.sourceProbes,fit:{axes:ins.axes,mean:ins.mean,k:ins.k,errors:ins.errors,model:ins.model,L:ins.L},prefixCenters:st.centers,audits,stats:result,auditedCert};
}
function selftest(){
 // Exact integer interval bounds for every corner of 8D boxes, 3 fixtures.
 let checks=0;const r=rng(0x51f405),w=seq(P).map(()=>r(33)-16);
 for(let i=0;i<3;i++){const c=seq(H).map(()=>r(Q*2)-Q),suf=r(64),rad=1234+i*1024,[lo,hi]=bound(w,c,suf,rad);
  for(let mask=0;mask<(1<<H);mask++){const v=c.map((x,j)=>x+((mask>>j)&1?rad:-rad)),m=margin(w,v,suf);assert(lo<=m&&m<=hi,"interval corner");checks++}
  const [l,u]=bound(w,c,suf,0);assert(l===u&&l===margin(w,c,suf),"point exact");
 }
 const a=evaluateWorld(makeWorld(4096,false)),b=evaluateWorld(makeWorld(4096,false));assert(JSON.stringify(a)===JSON.stringify(b),"fixture replay");
 return {cornerChecks:checks,zeroRadiusChecks:3,fixtureReplay:true};
}
if(mode==="test")return selftest();
if(!["cal","dev"].includes(mode))throw Error("test, cal, dev");
const cal=mode==="cal",roots=seq(ROOTS).map(i=>evaluateWorld(makeWorld(i,cal)));
const names=Object.keys(roots[0].stats);
function summarize(rs){const metrics={};for(const name of names){const a=rs.map(r=>r.stats[name]);metrics[name]={accuracy:sum(a.map(v=>v.correct))/(64*rs.length),recovery:sum(a.map(v=>v.recovered))/sum(rs.map(r=>r.n-r.preCorrect)),corruption:sum(a.map(v=>v.corrupted))/sum(rs.map(r=>r.preCorrect)),coverage:sum(a.map(v=>v.certified))/(64*rs.length),centerCoverage:sum(a.map(v=>v.centers))/(64*rs.length),edits:sum(a.map(v=>v.edits)),certificates:sum(a.map(v=>v.certified)),falsecert:sum(a.map(v=>v.falsecert)),transferred:sum(a.map(v=>v.transferred)),probes:sum(a.map(v=>v.probes)),interval:sum(a.map(v=>v.interval)),issuingRoots:a.filter(v=>v.certified>0).length,failureRoots:a.filter(v=>v.falsecert>0).length}}
 return {roots:rs.length,cases:rs.length*64,eligible:sum(rs.map(r=>r.eligible)),preAccuracy:sum(rs.map(r=>r.preCorrect))/(64*rs.length),trainAccuracy:sum(rs.map(r=>r.trainAcc))/rs.length,sourceProbes:sum(rs.map(r=>r.sourceProbes)),parityMax:Math.max(...rs.map(r=>r.parity.max)),parityChecks:sum(rs.map(r=>r.parity.checks)),metrics};}
const pilot=cal?null:{schema_version:1,experiment_id:"BPD-FIBER-05",independent_unit:"independently initialized and trained quantized recurrent model/world",alpha:"0.05",scientific_min_effect:"0.08",target_effect:"0.15",measurement_resolution:"0.01",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:1,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:true,pilot:roots.map(r=>({unit_id:r.id,paired_effect:(r.stats.targeted.correct-r.stats.omp_query.correct)+"/64",sham_effects:seq(4).map(j=>(r.stats["random"+(2*j)].correct-r.stats["random"+(2*j+1)].correct)+"/64")}))};
return {schema:"BPD-FIBER-05/v1",mode,summary:summarize(roots),groups:Object.fromEntries(families.filter(f=>roots.some(r=>r.family===f)).map(f=>[f,summarize(roots.filter(r=>r.family===f))])),pilot,roots};
}
if(typeof module!=='undefined')module.exports=campaign;
if(typeof require!=='undefined'&&require.main===module){let m=process.argv[2];process.stdout.write(JSON.stringify(campaign(m))+'\n');}
