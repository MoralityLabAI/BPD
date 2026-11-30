function pilotC(){
 "use strict";
 const T=14,E=40,N=48,B=32,D=24,STEPS=24,ROOTS=8;
 function ok(x,m){if(!x)throw Error(m);}
 function rng(seed){let x=seed>>>0;return ()=>{x=(x+0x6D2B79F5)>>>0;let t=x;t=Math.imul(t^(t>>>15),t|1);t^=t+Math.imul(t^(t>>>7),t|61);return ((t^(t>>>14))>>>0)/4294967296;};}
 function int(r,n){return Math.floor(r()*n);}
 function sign(r){return r()<.5?-1:1;}
 function dot(a,b){return a.reduce((v,x,i)=>v+x*b[i],0);}
 function graph(d,s,p,kind){let edges=[],next=2;
  function path(k,w){let u=0;for(let j=1;j<=k;j++){let v=j===k?1:next++;edges.push([u,v,j===k?w:1]);u=v;}}
  if(kind==="reverse"){path(s,p);path(d,-2*p);}
  else if(kind==="cancel"){path(s,p);path(s,-p);path(d,p);}
  else {path(s,p);path(s,p);path(d,p);}
  while(edges.length<E)edges.push([46,47,1]);ok(next<=46&&edges.length===E,"capacity");return edges;
 }
 function reverse(edges,k){let a=Array(N).fill(0),v=0;a[1]=1;
  for(let t=0;t<k;t++){let b=Array(N).fill(0);for(const [u,w,c] of edges)b[u]+=c*a[w];v+=b[0];b[0]=0;a=b;}return v;
 }
 function forward(edges,z){let h=Array(N).fill(0);h[0]=z;
  for(let t=0;t<T;t++){let b=Array(N).fill(0);for(const [u,v,c] of edges)b[v]+=c*h[u];b[0]=z;h=b;}return h[1];
 }
 function profile(edges){let adj=Array.from({length:N},()=>[]),scans=0;
  for(const [u,v,c] of edges){adj[u].push([v,c]);scans++;}
  let a=new Map([[0,1]]),sum=0,gain=[0];for(let t=1;t<=T;t++){let b=new Map();for(const [u,w] of a)if(w!==0)for(const [v,c] of adj[u]){scans++;b.set(v,(b.get(v)||0)+w*c);}sum+=b.get(1)||0;gain.push(sum);b.delete(1);a=b;}
  return {gain,scans,first:gain.findIndex(z=>z!==0),aligned:gain.findIndex(z=>z*gain[T]>0)};
 }
 let checks=0;
 for(let d=2;d<=T;d++)for(let s=1;s<d;s++)for(const p of [-1,1])for(const kind of ["reverse","cancel","reinforce"]){
  let edges=graph(d,s,p,kind),q=profile(edges);
  for(let k=0;k<=T;k++){ok(reverse(edges,k)===q.gain[k],"parity");checks++;}
  if(kind==="reverse")ok(q.first===s&&q.aligned===d&&q.gain[s]*q.gain[T]<0,"reversal");
 }
 function sample(r,truth,lo,hi,scenario){
  let d=lo+int(r,hi-lo+1),s=1+int(r,d-1),p=sign(r),kind=scenario==="reverse"?"reverse":["reverse","cancel","reinforce"][int(r,3)],e=graph(d,s,p,kind),x=Array.from({length:D},()=>sign(r)),full=kind==="reverse"?-p:kind==="cancel"?p:3*p;
  return {e,x,kind,y:full*dot(x,truth)>=0?1:-1,full,priority:r()};
 }
 function select(rows,mode,r){
  if(mode==="fixed")return {h:rows.map(()=>4),prof:0};
  if(mode==="full")return {h:rows.map(()=>T),prof:0};
  let prof=0;
  let order=rows.map((e,i)=>{if(mode==="random")return {i,cost:6,p:r()};let q=profile(e.e);prof+=q.scans;return {i,cost:mode==="first"?q.first:q.aligned,p:e.priority};}).sort((a,b)=>a.cost-b.cost||a.p-b.p);
  let remaining=Math.floor((B*4*E-prof)/E),h=rows.map(()=>0);ok(remaining>=0,"cap");
  for(const q of order)if(q.cost>0&&q.cost<=remaining){h[q.i]=q.cost;remaining-=q.cost;}
  for(const q of order){let k=Math.min(remaining,T-h[q.i]);h[q.i]+=k;remaining-=k;}
  if(mode==="shuffle")for(let i=h.length-1;i>0;i--){let j=int(r,i+1);[h[i],h[j]]=[h[j],h[i]];}
  ok(remaining===0&&prof+E*h.reduce((a,b)=>a+b,0)<=B*4*E,"cap");return {h,prof};
 }
 function evalAcc(w,rows){let hit=0;for(const e of rows)if((forward(e.e,dot(w,e.x))>=0?1:-1)===e.y)hit++;return hit/rows.length;}
 let results=[],modes=["fixed","random","first","shuffle","aligned","full"];
 for(const scenario of ["reverse","mixed"])for(let root=0;root<ROOTS;root++){
  let r=rng(70109+root),truth=Array.from({length:D},()=>r()*2-1),train=Array.from({length:STEPS},()=>Array.from({length:B},()=>sample(r,truth,2,8,scenario))),iid=Array.from({length:512},()=>sample(r,truth,2,8,scenario)),ood=Array.from({length:512},()=>sample(r,truth,9,14,scenario));
  for(const mode of modes){let w=Array(D).fill(0),rounds=0,prof=0,aligned=0,opposed=0,zero=0,sh=rng(51011+root);
   for(const batch of train){let sel=select(batch,mode,sh),grad=Array(D).fill(0);prof+=sel.prof;
    for(let i=0;i<B;i++){let e=batch[i],k=sel.h[i],z=forward(e.e,dot(w,e.x)),a=reverse(e.e,k);rounds+=k;if(a*e.full>0)aligned++;else if(a*e.full<0)opposed++;else zero++;
     let scalar=-e.y*a/(1+Math.exp(Math.max(-60,Math.min(60,e.y*z))));for(let j=0;j<D;j++)grad[j]+=scalar*e.x[j]/B;
    }for(let j=0;j<D;j++)w[j]-=.35*grad[j];
   }
   results.push({scenario,root,mode,aligned,opposed,zero,rounds,profiler_scans:prof,charged_total:STEPS*B*T*E+rounds*E+prof,iid:evalAcc(w,iid),ood:evalAcc(w,ood)});
  }
 }
 let means={},paired={};for(const scenario of ["reverse","mixed"]){means[scenario]={};paired[scenario]={};for(const mode of modes){let rows=results.filter(x=>x.scenario===scenario&&x.mode===mode);means[scenario][mode]={};for(const k of ["aligned","opposed","zero","rounds","profiler_scans","charged_total","iid","ood"])means[scenario][mode][k]=rows.reduce((a,b)=>a+b[k],0)/ROOTS;
 if(mode!=="aligned"){let ds=results.filter(x=>x.scenario===scenario&&x.mode==="aligned").map(x=>x.ood-results.find(y=>y.scenario===scenario&&y.root===x.root&&y.mode===mode).ood);paired[scenario][mode]={mean:ds.reduce((a,b)=>a+b,0)/ROOTS,wins:ds.filter(d=>d>0).length,ties:ds.filter(d=>d===0).length,root_deltas:ds};}
 }}
 return {schema:"TRMP-GYM-01C/v1",scope:"exploratory constructed signed reversal; alignment-aware exact source derivative; fixed graph operator; learned linear source encoder; no native BPD",config:{T,E,N,B,D,STEPS,ROOTS,train_depth:[2,8],ood_depth:[9,14],eval_per_split:512},checks:{sparse_dense_parity:checks},means,paired,results};
}

console.log(JSON.stringify(pilotC(), null, 2));
