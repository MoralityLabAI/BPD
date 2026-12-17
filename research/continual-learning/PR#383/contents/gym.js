"use strict";
function run(start=0,end=64) {
 const D=24,N=16,C=4,K=4,L=.15,PH=[0,1,0,2],E=48,TRAIN=128,ETA=.35,BETA=.92,SH=4;
 const names=["primal_exact","dual_exact","cg_plain","cg_static","cg_warm_oja","cg_cold_oja","cg_loose_oja","retrieval"];
 let meter=null,checks=0,maxPrimalDual=0,maxDose=0,maxDelivery=0,maxCertifiedResidual=0,maxInverseError=0;
 const blank=()=>({ops:0,sqrt:0}),count=(a,b=0)=>{if(meter){meter.ops+=a;meter.sqrt+=b}},check=(v,m)=>{if(!v)throw Error(m);checks++};
 function measured(m,f){let p=meter;meter=m;let v=f();meter=p;return v}
 function rng(seed){let s=seed>>>0;return ()=>{s^=s<<13;s^=s>>>17;s^=s<<5;return(s>>>0)/4294967296}}
 const zero=n=>Array(n).fill(0),mat=(n,m)=>Array.from({length:n},()=>zero(m)),eye=n=>Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>+(i===j)));
 function dot(x,y){count(2*x.length);let s=0;for(let i=0;i<x.length;i++)s+=x[i]*y[i];return s}
 const mul=(a,s)=>{count(a.length);return a.map(v=>v*s)},add=(a,b)=>{count(a.length);return a.map((v,i)=>v+b[i])},sub=(a,b)=>{count(a.length);return a.map((v,i)=>v-b[i])};
 const norm=a=>{count(0,1);return Math.sqrt(dot(a,a))},unit=a=>{let n=norm(a);check(n>1e-12,"zero vector");count(1);return mul(a,1/n)},rand=(n,r)=>unit(Array.from({length:n},()=>2*r()-1));
 const hot=y=>Array.from({length:C},(_,i)=>+(i===y)),argmax=x=>x.indexOf(Math.max(...x)),logits=(W,x)=>W.map(a=>dot(a,x)),clone=A=>A.map(a=>a.slice());
 function orth(xs){let B=[];for(let x of xs){for(const b of B)x=sub(x,mul(b,dot(b,x)));B.push(unit(x))}return B}
 const project=(B,x)=>B.map(b=>dot(b,x)),lift=(B,y)=>B.reduce((s,b,i)=>add(s,mul(b,y[i])),zero(D));
 function initialize(r){return {B:orth(Array.from({length:K},()=>rand(D,r))),var:Array(K).fill(1/D)}}
 function copy(g){return {B:clone(g.B),var:g.var.slice()}}
 function learn(g,x,adapt){if(adapt){let a=project(g.B,x),r=sub(x,lift(g.B,a));g.B=orth(g.B.map((b,i)=>{count(1);return add(b,mul(r,ETA*a[i]))}))}let a=project(g.B,x);count(4*K);g.var=g.var.map((v,i)=>BETA*v+(1-BETA)*a[i]*a[i])}
 function precondition(g,n,x){if(!g)return x.slice();let a=project(g.B,x),s=g.var.reduce((v,w)=>v+w,0);count(K+5);let alpha=1/(L+n*Math.max(0,1-s)/(D-K));let out=mul(x,alpha);for(let i=0;i<K;i++){count(4);out=add(out,mul(g.B[i],(1/(L+n*g.var[i])-alpha)*a[i]))}return out}
 function normalize(v,x){let a=dot(x,v);check(a>1e-12,"direction");count(1);return mul(v,1/a)}
 function match(x,v,t){let a=sub(v,mul(x,dot(v,x))),b=sub(t,mul(x,dot(t,x)));let n=norm(a);check(n>1e-12,"matched direction");count(1);return add(x,mul(a,norm(b)/n))}
 function Hmul(ring,v){let out=mul(v,L);for(const e of ring)out=add(out,mul(e.x,dot(e.x,v)));return out}
 function dense(ring,x){let A=eye(D).map(a=>mul(a,L));for(const e of ring){count(2*D*D);for(let i=0;i<D;i++)for(let j=0;j<D;j++)A[i][j]+=e.x[i]*e.x[j]}let a=A.map((r,i)=>[...r,x[i]]);for(let i=0;i<D;i++){let j=i;for(let k=i+1;k<D;k++)if(Math.abs(a[k][i])>Math.abs(a[j][i]))j=k;[a[i],a[j]]=[a[j],a[i]];let z=a[i][i];check(Math.abs(z)>1e-12,"dense fallback");count(D+1-i);for(let h=i;h<=D;h++)a[i][h]/=z;for(let k=0;k<D;k++)if(k!==i){let t=a[k][i];count(2*(D+1-i));for(let h=i;h<=D;h++)a[k][h]-=t*a[i][h]}}return a.map(r=>r[D])}
 function pcg(ring,x,g,tol,stats,sign){
  let u=zero(D),r=x.slice(),z=precondition(g,ring.length,r),p=z.slice(),rz=dot(r,z),iter=0;
  for(;iter<2*D;){let h=Hmul(ring,p),den=dot(p,h);if(den<=0)break;count(1);let a=rz/den;u=add(u,mul(p,a));r=sub(r,mul(h,a));iter++;if(norm(r)<=tol)break;
   z=precondition(g,ring.length,r);let next=dot(r,z);count(1);p=add(z,mul(p,next/rz));rz=next;
  }
  let residual=norm(sub(x,Hmul(ring,u)));count(2);let q=1+sign*dot(x,u);
  if(residual>tol||q<=.05){stats.fallback++;u=dense(ring,x);residual=norm(sub(x,Hmul(ring,u)));q=1+sign*dot(x,u)}
  check(residual<=tol+1e-12&&q>1e-10,"solve certificate");stats.iters+=iter;stats.solves++;stats.residual=Math.max(stats.residual,residual);maxCertifiedResidual=Math.max(maxCertifiedResidual,residual);
  return [u,q];
 }
 function headWrite(W,x,y,u,q,sign){count(1);let v=mul(u,sign/q),r=sub(hot(y),logits(W,x));return W.map((a,i)=>add(a,mul(v,r[i])))}
 function primalUpdate(state,x,y,sign){let P=state.P,u=P.map(a=>dot(a,x));count(3);let q=1+sign*dot(x,u),s=sign/q;check(q>1e-10,"primal denominator");state.W=headWrite(state.W,x,y,u,q,sign);count(3*D*D);state.P=P.map((a,i)=>a.map((v,j)=>v-s*u[i]*u[j]))}
 function cgUpdate(state,ring,x,y,sign,tol,stats){let [u,q]=pcg(ring,x,state.g,tol,stats,sign);state.W=headWrite(state.W,x,y,u,q,sign)}
 function dualRemove(s){let Q=s.Q,A=s.A,n=Q.length,d=Q[0][0];check(d>0,"dual remove");count(n-1);let u=Q.slice(1).map(a=>a[0]/d);
  count(2*(n-1)*(n-1));s.Q=Q.slice(1).map((a,i)=>a.slice(1).map((v,j)=>v-u[i]*Q[0][j+1]));s.A=A.slice(1).map((a,i)=>sub(a,mul(A[0],u[i])))}
 function dualAdd(s,ring,x,y){let k=ring.map(e=>dot(e.x,x)),q=s.Q.map(a=>dot(a,k));count(2);let d=L+dot(x,x)-dot(k,q);check(d>1e-10,"dual schur");count(1);let r=mul(sub(hot(y),Array.from({length:C},(_,i)=>dot(k,s.A.map(a=>a[i])))),1/d);
  count(q.length+1);let u=q.map(v=>v/d);count(2*q.length*q.length);s.Q=s.Q.map((a,i)=>[...a.map((v,j)=>v+q[i]*u[j]),-u[i]]);s.Q.push([...u.map(v=>-v),1/d]);s.A=s.A.map((a,i)=>sub(a,mul(r,q[i])));s.A.push(r)}
 function dualLogits(s,ring,x){let k=ring.map(e=>dot(e.x,x));return Array.from({length:C},(_,i)=>dot(k,s.A.map(a=>a[i])))}
 function retrieval(ring,x){let k=argmax(ring.map(e=>dot(e.x,x)));return hot(ring[k].y)}
 const emptyStats=()=>({old:0,old_den:0,new:0,new_den:0,expired:0,expired_den:0,iters:0,solves:0,fallback:0,residual:0});
 function revision(W,x,y,v){let d=sub(hot(y),logits(W,x));return W.map((a,i)=>add(a,mul(v,d[i])))}
 function dose(W,A){return Math.sqrt(W.reduce((s,a,i)=>{let d=sub(a,A[i]);return s+dot(d,d)},0))}
 let rows=[];
 for(let root=start;root<end;root++){
  const seed=(Math.imul(root+1,0x85ebca6b)^0x4b433035)>>>0,gen=rng(seed),tr=rng(seed^0x113cadfe),ev=rng(seed^0x61ac298e),init=rng(seed^0x9ae24711),sham=rng(seed^0x31e426cf);
  let U=orth(Array.from({length:D},()=>rand(D,gen)));
  function entity(phase,r){return unit(U.reduce((a,b,i)=>add(a,mul(b,(2*r()-1)*(i>=phase*K&&i<(phase+1)*K?4:1))),zero(D)))}
  function view(z,r){return unit(add(z,mul(rand(D,r),.35)))}
  function centroid(z,r){return unit(Array.from({length:4},()=>view(z,r)).reduce(add,zero(D)))}
  const costs=Object.fromEntries(names.map(n=>[n,{fit:blank(),update:blank(),query:blank()}]));
  let initial=measured(costs.cg_cold_oja.fit,()=>initialize(init)),warm=copy(initial);
  Object.assign(costs.cg_warm_oja.fit,costs.cg_cold_oja.fit);
  let training=Array.from({length:TRAIN},()=>centroid(entity(0,tr),tr));
  measured(costs.cg_warm_oja.fit,()=>{for(const a of training)learn(warm,a,true)});
  Object.assign(costs.cg_static.fit,costs.cg_warm_oja.fit);Object.assign(costs.cg_loose_oja.fit,costs.cg_warm_oja.fit);
  let states=[{P:eye(D).map(a=>mul(a,1/L)),W:mat(C,D)},{Q:[],A:[]},{g:null,W:mat(C,D)},{g:copy(warm),W:mat(C,D)},{g:copy(warm),W:mat(C,D)},{g:copy(initial),W:mat(C,D)},{g:copy(warm),W:mat(C,D)},{}];
  let randoms=Array.from({length:SH},()=>initialize(sham)),ring=[],expired=null,phases=[];
  let causal={den:0,new_den:0,before:0,correct:Array(SH+1).fill(0),corrupt:Array(SH+1).fill(0),recover:Array(SH+1).fill(0),new:Array(SH+1).fill(0),dose:0};
  let predict=(k,x)=>k===1?dualLogits(states[k],ring,x):k===7?retrieval(ring,x):logits(states[k].W,x);
  for(let phase=0;phase<PH.length;phase++){
   let score=names.map(arm=>({arm,...emptyStats()}));
   for(let t=0;t<E;t++){
    let z=entity(PH[phase],ev),x=centroid(z,ev),q=[view(z,ev),view(z,ev)],y=Math.floor(ev()*C);
    // Diagnostic: equal-dose direction-only intervention on exact accumulated checkpoint.
    // Candidate and sham directions see the same previous stream, current acquisition x, and label y.
    if(phase===1&&t%2===0){
     check(ring.length===N,"causal window");let W=states[0].W,c=normalize(precondition(states[4].g,N,x),x),dirs=[c,...randoms.map(g=>match(x,normalize(precondition(g,N,x),x),c))],models=dirs.map(v=>revision(W,x,y,v)),d=dose(models[0],W);causal.dose+=d;causal.den+=N*2;causal.new_den+=2;
     for(let k=0;k<models.length;k++){let err=norm(sub(logits(models[k],x),hot(y))),dd=Math.abs(dose(models[k],W)-d);maxDose=Math.max(maxDose,dd);maxDelivery=Math.max(maxDelivery,err);check(err<1e-8&&dd<1e-8,"matched delivery");for(const a of q)causal.new[k]+=+(argmax(logits(models[k],a))===y)}
     for(const e of ring)for(const a of e.q){let b=+(argmax(logits(W,a))===e.y);causal.before+=b;for(let k=0;k<models.length;k++){let ok=+(argmax(logits(models[k],a))===e.y);causal.correct[k]+=ok;causal.corrupt[k]+=b&&!ok?1:0;causal.recover[k]+=!b&&ok?1:0}}
    }
    // Cumulative learning. No oracle refit; update from each arm's own last state.
    if(ring.length===N){let old=ring[0];for(let k=0;k<7;k++)measured(costs[names[k]].update,()=>{if(k===0)primalUpdate(states[k],old.x,old.y,-1);else if(k===1)dualRemove(states[k]);else cgUpdate(states[k],ring,old.x,old.y,-1,k===6?.05:1e-8,score[k])});expired=ring.shift()}
    for(let k=0;k<7;k++)measured(costs[names[k]].update,()=>{if(k===0)primalUpdate(states[k],x,y,1);else if(k===1)dualAdd(states[k],ring,x,y);else cgUpdate(states[k],ring,x,y,1,k===6?.05:1e-8,score[k]);if(k>=4)learn(states[k].g,x,true)});
    for(const g of randoms)learn(g,x,false);
    ring.push({x,q,y});
    function test(a,label,key){let exact=null;for(let k=0;k<names.length;k++){let pred=measured(costs[names[k]].query,()=>predict(k,a));if(k===0)exact=pred;if(k===1||k>=2&&k<=5){let err=norm(sub(pred,exact));if(k===1)maxPrimalDual=Math.max(maxPrimalDual,err);else maxInverseError=Math.max(maxInverseError,err);check(err<(k===1?1e-7:1e-4),`cumulative parity root=${root} phase=${phase} t=${t} arm=${names[k]} err=${err}`)}score[k][key]+=+(argmax(pred)===label);score[k][key+"_den"]++}}
    for(const a of q)test(a,y,"new");
    if(t%4===3){for(const e of ring.slice(0,-1))for(const a of e.q)test(a,e.y,"old");if(expired)for(const a of expired.q)test(a,expired.y,"expired")}
   }
   phases.push({phase,regime:PH[phase],score});
  }
  rows.push({root,seed,causal,phases,costs});
 }
 return {schema:"KCCL-05/development-v1",start,end,dimension:D,window:N,rank:K,regimes:PH,arrivals_per_regime:E,training_centroids:TRAIN,checks,maxPrimalDual,maxInverseError,maxDose,maxDelivery,maxCertifiedResidual,rows};
}
if(typeof process!=="undefined")console.log(JSON.stringify(run(Number(process.argv[2]??0),Number(process.argv[3]??64)),null,2));
