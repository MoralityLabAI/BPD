function scalePilot(){
"use strict";
const T=10,N=30,E=32,D=8,P=D+6,B=16,STEPS=18,ROOTS=8,HS=[0,2,4,6,8,10],CAP=B*4/2;
function check(b,m){if(!b)throw Error(m);}
function rng(s){let x=s>>>0;return()=>{x=(x+0x6D2B79F5)>>>0;let t=x;t=Math.imul(t^(t>>>15),t|1);t^=t+Math.imul(t^(t>>>7),t|61);return ((t^(t>>>14))>>>0)/4294967296;};}
function dot(a,b,n=a.length){let z=0;for(let i=0;i<n;i++)z+=a[i]*b[i];return z;}
function norm(a,n=a.length){return dot(a,a,n);}
function init(){return [0.03,-.04,.02,.01,-.02,.04,.03,-.01, .04,.94,.05,.9,1.1,0];}
function sample(r,teacher,lo,hi){let d=lo+Math.floor(r()*(hi-lo+1)),s=1+Math.floor(r()*(d-1)),p=r()<.5?-1:1,kind=Math.floor(r()*3),edges=[],next=2;
 function path(k,w){let u=0;for(let j=1;j<=k;j++){let v=j===k?1:next++;edges.push([u,v,j===k?w:1]);u=v;}}
 if(kind===0){path(s,p);path(s,-p);path(d,p);}
 if(kind===1){path(s,p);path(d,-2*p);}
 if(kind===2){path(s,p);path(s,p);path(d,p);}
 while(edges.length<E)edges.push([28,29,1]);check(next<=28&&edges.length===E,"capacity");
 let x=Array.from({length:D},()=>r()<.5?-1:1),gain=kind===1?-p:kind===2?3*p:p;
 return {edges,x,y:gain*dot(x,teacher)>=0?1:-1,kind,dist:s,d};
}
function forward(th,e,k=T,base=null){let z=Math.tanh(dot(th,e.x,D)),h=[],a=[],start=T-k;
 if(base){h[start]=base.h[start].slice();a[start]=base.a[start];}else{check(start===0,"missing boundary");h[0]=new Float64Array(N);h[0][0]=z;a[0]=0;}
 for(let t=start+1;t<=T;t++){let prev=h[t-1],sum=new Float64Array(N);for(const [u,v,w] of e.edges)sum[v]+=w*prev[u];let cur=new Float64Array(N);cur[0]=z;for(let v=1;v<N;v++)cur[v]=Math.tanh(th[D]*prev[v]+th[D+1]*sum[v]);h[t]=cur;a[t]=Math.tanh(th[D+2]*a[t-1]+th[D+3]*cur[1]);}
 let logit=th[D+4]*a[T]+th[D+5];let loss=Math.log1p(Math.exp(-e.y*logit));return {h,a,z,logit,loss};
}
function grad(th,e,f,k){let g=new Float64Array(P),start=T-k,dh=new Float64Array(N),dl=-e.y/(1+Math.exp(e.y*f.logit)),da=dl*th[D+4],dz=0;g[D+4]=dl*f.a[T];g[D+5]=dl;
 for(let t=T;t>start;t--){let h=f.h[t],prev=f.h[t-1],av=f.a[t],at=da*(1-av*av);g[D+2]+=at*f.a[t-1];g[D+3]+=at*h[1];dh[1]+=at*th[D+3];da=at*th[D+2];dz+=dh[0];
  let dpre=new Float64Array(N),dp=new Float64Array(N);
  for(let v=1;v<N;v++){dpre[v]=dh[v]*(1-h[v]*h[v]);g[D]+=dpre[v]*prev[v];dp[v]+=th[D]*dpre[v];}
  for(const [u,v,w] of e.edges){if(v===0)continue;g[D+1]+=dpre[v]*w*prev[u];dp[u]+=dpre[v]*w*th[D+1];}dh=dp;
 }
 if(start===0)dz+=dh[0];for(let i=0;i<D;i++)g[i]=dz*(1-f.z*f.z)*e.x[i];
 return g;
}
function update(th,gs,lr=.22){let q=new Float64Array(P);for(const g of gs)for(let j=0;j<P;j++)q[j]+=g[j]/gs.length;let scale=Math.min(1,3/(Math.sqrt(norm(q))+1e-12));for(let j=0;j<P;j++)th[j]-=lr*scale*q[j];for(let j=D;j<D+4;j++)th[j]=Math.max(-1.4,Math.min(1.4,th[j]));}
let fd=0,maxErr=0,forwardParity=0;
{let r=rng(1976),teacher=Array.from({length:D},()=>r()*2-1);for(let i=0;i<9;i++){let e=sample(r,teacher,2,9),th=init().map(x=>x+(r()-.5)*.12),f=forward(th,e);for(let k of HS){let a=grad(th,e,f,k),frozen=k===T?null:f;check(Math.abs(forward(th,e,k,frozen).logit-f.logit)<1e-12,"forward parity");forwardParity++;for(let j=0;j<P;j++){let tp=th.slice(),tm=th.slice();tp[j]+=1e-5;tm[j]-=1e-5;let num=(forward(tp,e,k,frozen).loss-forward(tm,e,k,frozen).loss)/2e-5;let err=Math.abs(num-a[j]);maxErr=Math.max(maxErr,err);check(err<1e-6,"gradient fd "+k+" "+j+" "+err);fd++;}}}}
function evalAcc(th,rows){let n=0,loss=0,by=[{n:0,hit:0},{n:0,hit:0},{n:0,hit:0}];for(let e of rows){let f=forward(th,e),hit=(f.logit>=0?1:-1)===e.y?1:0;n+=hit;loss+=f.loss;by[e.kind].n++;by[e.kind].hit+=hit;}return {acc:n/rows.length,loss:loss/rows.length,by};}

const LRS=[.055,.11,.22,.44,.88],FAMILIES=["fixed","full","full_norm_matched"];
function meanGrad(gs){let a=new Float64Array(P);for(let g of gs)for(let j=0;j<P;j++)a[j]+=g[j]/gs.length;return a;}
function run(seed,phase,family,lr){
 let r=rng(seed),teacher=Array.from({length:D},()=>r()*2-1),train=Array.from({length:STEPS},()=>Array.from({length:B},()=>sample(r,teacher,2,6))),iid=Array.from({length:256},()=>sample(r,teacher,2,6)),ood=Array.from({length:256},()=>sample(r,teacher,7,10)),th=init(),scaleSum=0,normSum=0,clipCount=0,extraFixed=0;
 for(let batch of train){let fs=batch.map(e=>forward(th,e)),gs=batch.map((e,i)=>grad(th,e,fs[i],family==="fixed"?4:T));
  if(family==="full_norm_matched"){let fixed=batch.map((e,i)=>grad(th,e,fs[i],4)),a=meanGrad(gs),b=meanGrad(fixed),scale=Math.sqrt(norm(b,D+4))/(Math.sqrt(norm(a,D+4))+1e-12);extraFixed+=B;scaleSum+=scale;
   // Match only shared recurrent/source block. The readout gradients already agree at a given state.
   for(let g of gs)for(let j=0;j<D+4;j++)g[j]*=scale;
   let matched=meanGrad(gs);check(Math.abs(Math.sqrt(norm(matched,D+4))-Math.sqrt(norm(b,D+4)))<1e-7,"core norm match");
  }
  let q=meanGrad(gs),n=Math.sqrt(norm(q));normSum+=n;if(n>3)clipCount++;update(th,gs,lr);
 }
 return {seed,phase,family,lr,iid:evalAcc(th,iid),ood:evalAcc(th,ood),mean_update_gradient_norm:normSum/STEPS,clipCount,mean_core_rescale:family==="full_norm_matched"?scaleSum/STEPS:null,backward_edge_scans:STEPS*B*E*(family==="fixed"?4:T)+extraFixed*4*E,extraFixedCalls:extraFixed,theta:th};
}
let results=[];
for(let family of FAMILIES)for(let lr of LRS)for(let i=0;i<ROOTS;i++)results.push(run(950000+i,"tune",family,lr));
let tuning=[],chosen={};for(let family of FAMILIES){let options=LRS.map(lr=>{let a=results.filter(x=>x.phase==="tune"&&x.family===family&&x.lr===lr);return {family,lr,iid_loss:a.reduce((s,x)=>s+x.iid.loss,0)/ROOTS,iid_acc:a.reduce((s,x)=>s+x.iid.acc,0)/ROOTS,ood_acc:a.reduce((s,x)=>s+x.ood.acc,0)/ROOTS};});tuning.push(...options);options.sort((a,b)=>a.iid_loss-b.iid_loss||a.lr-b.lr);chosen[family]=options[0].lr;}
// Tuning uses IID loss only; OOD tuning statistics are logged but cannot select hyperparameters.
for(let family of FAMILIES)for(let i=0;i<ROOTS;i++)results.push(run(960000+i,"fresh",family,chosen[family]));
let fresh={},paired={};for(let family of FAMILIES){let a=results.filter(x=>x.phase==="fresh"&&x.family===family),avg=f=>a.reduce((s,x)=>s+f(x),0)/ROOTS;fresh[family]={lr:chosen[family],iid:avg(x=>x.iid.acc),ood:avg(x=>x.ood.acc),ood_loss:avg(x=>x.ood.loss),mean_grad_norm:avg(x=>x.mean_update_gradient_norm),mean_clips:avg(x=>x.clipCount),core_rescale:family==="full_norm_matched"?avg(x=>x.mean_core_rescale):null,backward_edge_scans:avg(x=>x.backward_edge_scans),extraFixedCalls:avg(x=>x.extraFixedCalls)};
 if(family!=="fixed"){let ds=a.map(x=>x.ood.acc-results.find(y=>y.phase==="fresh"&&y.seed===x.seed&&y.family==="fixed").ood.acc);paired[family]={mean:ds.reduce((s,x)=>s+x,0)/ROOTS,wins:ds.filter(x=>x>0).length,ties:ds.filter(x=>x===0).length,root_deltas:ds};}}
return {schema:"TRMP-GYM-02C/v1",scope:"exploratory SGD learning-rate and core-gradient-norm controls; equal updates, unequal compute, no native TRMP/BPD",config:{T,N,E,D,P,B,STEPS,ROOTS,LRS,tune_roots:[950000,950007],fresh_roots:[960000,960007],reserved_confirmation_seeds:[610000,610063],selection:"minimum mean tuning IID loss; ties smaller LR",train_depth:[2,6],ood_depth:[7,10]},checks:{fd,forwardParity,maxErr},tuning,chosen,fresh,paired,results};
}

console.log(JSON.stringify(scalePilot(), null, 2));
