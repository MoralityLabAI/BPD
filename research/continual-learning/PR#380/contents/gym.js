"use strict";
function run(){
 const D=32,K=4,R=4,N=24,C=4,ROOTS=64,E=48,PHASES=3,L=.15,BETA=.92,SH=4,TRAIN=256;
 const names=["adaptive_residual","matched_random_0","matched_random_1","matched_random_2","matched_random_3","random_raw_0","static_prior","adaptive_prior_only","exact_rolling","delta"];
 let checks=0, maxDose=0,maxDelivery=0,maxInverse=0, maxBasis=0, meter=null;
 function count(n,s=0){if(meter){meter.arithmetic+=n;meter.special+=s}}
 function check(c,m){if(!c)throw Error(m);checks++}
 function measure(f){let prev=meter, m={arithmetic:0,special:0};meter=m;let out=f();meter=prev;return [out,m]}
 function rng(seed){let s=seed>>>0;return ()=>{s^=s<<13;s^=s>>>17;s^=s<<5;return(s>>>0)/4294967296}}
 const zero=n=>Array(n).fill(0),mat=(n,m)=>Array.from({length:n},()=>zero(m)), eye=n=>Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>+(i===j)));
 function dot(a,b){count(2*a.length);let s=0;for(let i=0;i<a.length;i++)s+=a[i]*b[i];return s}
 function norm(a){count(0,1);return Math.sqrt(dot(a,a))}
 function mul(a,s){count(a.length);return a.map(v=>v*s)}
 function add(a,b){count(a.length);return a.map((v,i)=>v+b[i])}
 function sub(a,b){count(a.length);return a.map((v,i)=>v-b[i])}
 const unit=a=>{count(1);return mul(a,1/norm(a))},rand=(n,r)=>unit(Array.from({length:n},()=>2*r()-1)),mean=xs=>mul(xs.reduce(add,zero(xs[0].length)),1/xs.length),argmax=x=>x.indexOf(Math.max(...x)),hot=y=>Array.from({length:C},(_,i)=>+(i===y)),logits=(w,x)=>w.map(v=>dot(v,x)),pred=(w,x)=>argmax(logits(w,x));
 const proj=(B,x)=>B.map(b=>dot(b,x)),lift=(B,y)=>B.reduce((s,b,i)=>add(s,mul(b,y[i])),zero(D));
 function orth(xs,base=[]){let out=[];for(let v of xs){for(const b of [...base,...out])v=sub(v,mul(b,dot(b,v)));check(norm(v)>1e-11,"rank");out.push(unit(v))}return out}
 function gram(xs,n,l=0){let A=mat(n,n);for(let i=0;i<n;i++)A[i][i]=l;for(const x of xs){count(2*n*n);for(let i=0;i<n;i++)for(let j=0;j<n;j++)A[i][j]+=x[i]*x[j]}return A}
 function solve(A,b){let a=A.map((v,i)=>[...v,b[i]]),n=b.length;for(let i=0;i<n;i++){let j=i;for(let k=i+1;k<n;k++)if(Math.abs(a[k][i])>Math.abs(a[j][i]))j=k;[a[i],a[j]]=[a[j],a[i]];let t=a[i][i];check(Math.abs(t)>1e-12,"singular");count(n+1-i);for(let h=i;h<=n;h++)a[i][h]/=t;for(let k=0;k<n;k++)if(k!==i){t=a[k][i];count(2*(n+1-i));for(let h=i;h<=n;h++)a[k][h]-=t*a[i][h]}}return a.map(v=>v[n])}
 function diag(A,l){return A.map((row,i)=>row.map((v,j)=>v+(i===j?l:0)))}
 const normal=(v,x)=>{count(1);return mul(v,1/dot(v,x))};
 function ema(A,x){let n=x.length;count(5*n*n);for(let i=0;i<n;i++)for(let j=0;j<n;j++)A[i][j]=BETA*A[i][j]+(1-BETA)*N*x[i]*x[j]}
 function jacobi(A){let n=A.length,V=eye(n),a=A.map(v=>v.slice());for(let sweep=0;sweep<6;sweep++)for(let p=0;p<n;p++)for(let q=p+1;q<n;q++){let apq=a[p][q];if(Math.abs(apq)<1e-13)continue;
   count(5,3);let angle=.5*Math.atan2(2*apq,a[q][q]-a[p][p]),c=Math.cos(angle),s=Math.sin(angle);
   let app=a[p][p],aqq=a[q][q];count(15);
   a[p][p]=c*c*app-2*s*c*apq+s*s*aqq;a[q][q]=s*s*app+2*s*c*apq+c*c*aqq;a[p][q]=a[q][p]=0;
   for(let i=0;i<n;i++)if(i!==p&&i!==q){let x=a[i][p],y=a[i][q];count(6);a[i][p]=a[p][i]=c*x-s*y;a[i][q]=a[q][i]=s*x+c*y}
   for(let i=0;i<n;i++){let x=V[i][p],y=V[i][q];count(6);V[i][p]=c*x-s*y;V[i][q]=s*x+c*y}
  }return {val:a.map((v,i)=>v[i]),V}}
 function sketch(S,e){count(1,2);let rows=[...S.map(x=>mul(x,Math.sqrt(BETA))),mul(e,Math.sqrt((1-BETA)*N))];
  let A=rows.map(x=>rows.map(y=>dot(x,y))),{val,V}=jacobi(A),order=val.map((_,i)=>i).sort((a,b)=>val[b]-val[a]).slice(0,R);
  return order.map(j=>rows.reduce((s,row,i)=>add(s,mul(row,V[i][j])),zero(D)));
 }
 function priorInv(B,G,trace,S,x){let a=proj(B,x),e=sub(x,lift(B,a)),v=lift(B,solve(diag(G,L),a));let energy=S.reduce((s,r)=>s+dot(r,r),0);count(4);
  let rho=Math.max(0,trace-energy)/(D-K),alpha=L+rho;
  if(S.length){let Q=S.map(r=>S.map(s=>dot(r,s))),u=solve(diag(Q,alpha),proj(S,e));e=sub(e,lift(S,u))}
  count(1);return normal(add(v,mul(e,1/alpha)),x);
 }
 function randomInv(B,G,trace,F,M,x){let a=proj(B,x),e=sub(x,lift(B,a)),v=lift(B,solve(diag(G,L),a));let b=proj(F,e),tail=sub(e,lift(F,b));let energy=M.reduce((s,r,i)=>s+r[i],0);count(4);
  let rho=Math.max(0,trace-energy)/(D-K),alpha=L+rho;
  count(1);return normal(add(v,add(lift(F,solve(diag(M,alpha),b)),mul(tail,1/alpha))),x);
 }
 function matched(x,v,target){let a=sub(v,mul(x,dot(x,v))),b=sub(target,mul(x,dot(x,target)));check(norm(a)>1e-10,"tangent");count(1);return add(x,mul(a,norm(b)/norm(a)))}
 function rankUpdate(P,z,sign){let u=P.map(a=>dot(a,z)),q=1+sign*dot(z,u);check(q>1e-10,"rank update denominator");count(3*D*D+3);let s=sign/q;return P.map((a,i)=>a.map((v,j)=>v-s*u[i]*u[j]))}
 function edited(W,x,y,v){let delta=sub(hot(y),logits(W,x));return W.map((a,i)=>add(a,mul(v,delta[i])))}
 function dose(W,A){return Math.sqrt(W.reduce((s,row,i)=>{let e=sub(row,A[i]);return s+dot(e,e)},0))}
 function accum(dst,src){dst.arithmetic+=src.arithmetic;dst.special+=src.special}
 const blank=()=>({arithmetic:0,special:0});
 function initialCost(){return Object.fromEntries(names.map(a=>[a,{maintenance:blank(),direction:blank()}]))}
 let rows=[];
 for(let root=0;root<ROOTS;root++){
  let seed=(Math.imul(root+1,0x9e3779b9)^0x4b433034)>>>0,g=rng(seed),tr=rng(seed^0x10938472),ev=rng(seed^0x34fe9123),sr=rng(seed^0x5a720154);
  let U=orth(Array.from({length:D},()=>rand(D,g)));
  function entity(phase,r){return unit(U.reduce((s,u,i)=>add(s,mul(u,(2*r()-1)*(i>=phase*K&&i<(phase+1)*K?4:1))),zero(D)))}
  function view(z,r){return unit(add(z,mul(rand(D,r),.18)))}
  function centroid(z,r){return unit(mean(Array.from({length:4},()=>view(z,r))))}
  let train=Array.from({length:TRAIN},()=>centroid(entity(0,tr),tr));
  let [[B,G0,trace0],fitCost]=measure(()=>{let A=gram(train,D),B=orth(Array.from({length:K},()=>rand(D,tr)));for(let i=0;i<20;i++)B=orth(B.map(b=>A.map(a=>dot(a,b))));let G=gram(train.map(x=>proj(B,x)),K).map(a=>mul(a,N/TRAIN));return [B,G,N-G.reduce((s,a,i)=>s+a[i],0)]});
  let F=Array.from({length:SH},()=>orth(Array.from({length:R},()=>rand(D,sr)),B));
  for(let i=0;i<K;i++)for(let j=0;j<K;j++)maxBasis=Math.max(maxBasis,Math.abs(dot(B[i],B[j])-+(i===j)));
  let G=G0.map(a=>a.slice()),trace=trace0,S=Array.from({length:R},()=>zero(D)),Ms=F.map(()=>mat(R,R)),P=eye(D).map(a=>mul(a,1/L)),ring=[];
  let phases=[],cost=initialCost(),shiftOverlap=[];
  for(let phase=0;phase<PHASES;phase++){
   let stats=names.map(arm=>({arm,old:0,corrupt:0,recover:0,new:0,dose:0,ratio:0})),before=0,den=0,nd=0,trials=0;
   for(let t=0;t<E;t++){
    let z=entity(phase,ev),a=centroid(z,ev),x=view(z,ev),q=[view(z,ev),view(z,ev)],y=Math.floor(ev()*C);
    if(ring.length===N&&t%2===0){
     trials++;den+=N*2;nd+=2;
     // Common fixture: refit all arms' checkpoint using full rolling cache.
     let cross=Array.from({length:C},()=>zero(D));for(const item of ring)cross[item.y]=add(cross[item.y],item.a);
     let W=cross.map(b=>P.map(a=>dot(a,b)));
     let [cand,cc]=measure(()=>priorInv(B,G,trace,S,x));accum(cost[names[0]].direction,cc);
     let raw=[];
     for(let i=0;i<SH;i++){
      let [v,vc]=measure(()=>randomInv(B,G,trace,F[i],Ms[i],x));raw.push(v);
      let [m,mc]=measure(()=>matched(x,v,cand));accum(cost[names[i+1]].direction,vc);accum(cost[names[i+1]].direction,mc);
      if(i===0)accum(cost.random_raw_0.direction,vc);
      raw[i]=[v,m];
     }
     let dirs=[cand,...raw.map(a=>a[1]),raw[0][0]];
     for(let [name,fn] of [["static_prior",()=>priorInv(B,G0,trace0,[],x)],["adaptive_prior_only",()=>priorInv(B,G,trace,[],x)],["exact_rolling",()=>normal(P.map(a=>dot(a,x)),x)],["delta",()=>x]]){
      let [v,c]=measure(fn);dirs.push(v);accum(cost[name].direction,c);
     }
     let models=dirs.map(v=>edited(W,x,y,v)),d0=dose(models[0],W);
     let H=gram(ring.map(i=>i.a),D,L),objective=v=>dot(v,H.map(a=>dot(a,v))),opt=objective(dirs[8]);
     for(let k=0;k<dirs.length;k++){
      let w=models[k],err=norm(sub(logits(w,x),hot(y))),d=dose(w,W);
      maxDelivery=Math.max(maxDelivery,err);check(err<1e-8,"delivery");
      if(k>=1&&k<=SH){maxDose=Math.max(maxDose,Math.abs(d-d0));check(Math.abs(d-d0)<1e-8,"dose")}
      let ratio=objective(dirs[k])/opt;check(ratio>=1-1e-8,"objective optimum");stats[k].ratio+=ratio;stats[k].dose+=d;
      for(const v of q)stats[k].new+=+(pred(w,v)===y);
     }
     for(const item of ring)for(const v of item.q){let old=+(pred(W,v)===item.y);before+=old;for(let k=0;k<models.length;k++){let ok=+(pred(models[k],v)===item.y);stats[k].old+=ok;stats[k].corrupt+=old&&!ok?1:0;stats[k].recover+=!old&&ok?1:0}}
     if(t%12===0){for(let i=0;i<D;i++)for(let j=0;j<D;j++){let e=Math.abs(dot(H[i],P.map(a=>a[j]))-+(i===j));maxInverse=Math.max(maxInverse,e);check(e<1e-7,"rolling inverse residual")}}
    }
    // Update geometry only after evaluating the arrival, from the same acquisition centroid.
    let [[e],bc]=measure(()=>{let b=proj(B,a),e=sub(a,lift(B,b));ema(G,b);count(4);trace=BETA*trace+(1-BETA)*N*dot(e,e);return [e]});
    for(const name of [names[0],...names.slice(1,5),"random_raw_0","adaptive_prior_only"])accum(cost[name].maintenance,bc);
    let [s,sc]=measure(()=>sketch(S,e));S=s;accum(cost.adaptive_residual.maintenance,sc);
    for(let i=0;i<SH;i++){let [,c]=measure(()=>ema(Ms[i],proj(F[i],e)));accum(cost[names[i+1]].maintenance,c);if(i===0)accum(cost.random_raw_0.maintenance,c)}
    let [,pc]=measure(()=>{if(ring.length===N)P=rankUpdate(P,ring.shift().a,-1);P=rankUpdate(P,a,1)});accum(cost.exact_rolling.maintenance,pc);
    ring.push({a,q,y});
   }
   let total=S.reduce((s,v)=>s+dot(v,v),0),hit=S.reduce((s,v)=>s+U.slice(phase*K,(phase+1)*K).reduce((t,u)=>t+dot(v,u)**2,0),0);
   shiftOverlap.push(total?hit/total:0);
   phases.push({phase,trials,den,new_den:nd,before,stats});
  }
  rows.push({root,seed,fitCost,prior_overlap:U.slice(0,K).reduce((s,u)=>s+B.reduce((v,b)=>v+dot(u,b)**2,0),0)/K,residual_energy_in_current_axes:shiftOverlap,phases,cost});
 }
 let phases=Array.from({length:PHASES},(_,i)=>{let sum=f=>rows.reduce((s,r)=>s+f(r.phases[i]),0);return {phase:i,trials:sum(x=>x.trials),den:sum(x=>x.den),new_den:sum(x=>x.new_den),before:sum(x=>x.before),stats:names.map((arm,k)=>({arm,...Object.fromEntries(["old","new","corrupt","recover","dose","ratio"].map(key=>[key,sum(x=>x.stats[k][key])]))}))}});
 let costs=Object.fromEntries(names.map(a=>[a,Object.fromEntries(["maintenance","direction"].map(stage=>[stage,Object.fromEntries(["arithmetic","special"].map(k=>[k,rows.reduce((s,r)=>s+r.cost[a][stage][k],0)]))]))]));
 return {schema:"KCCL-04/development-v1",roots:ROOTS,d:D,k:K,r:R,window:N,arrivals_per_phase:E,phases_count:PHASES,beta:BETA,lambda:L,checks,maxDose,maxDelivery,maxInverse,maxBasis,prior_overlap:rows.reduce((s,r)=>s+r.prior_overlap,0)/ROOTS,residual_energy_in_current_axes:Array.from({length:PHASES},(_,i)=>rows.reduce((s,r)=>s+r.residual_energy_in_current_axes[i],0)/ROOTS),fit_cost:{arithmetic:rows.reduce((s,r)=>s+r.fitCost.arithmetic,0),special:rows.reduce((s,r)=>s+r.fitCost.special,0)},costs,phases,rows};
}
console.log(JSON.stringify(run(),null,2));
