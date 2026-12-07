function outcomePilot(){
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

const F=12,ACTIONS=["strict","broad"],THRESH=[0,.0005,.001,.002,.004,.008,1e6],FIT=16,CAL=12;
function meanLoss(th,rows){return rows.reduce((a,e)=>a+forward(th,e).loss,0)/rows.length;}
function proposals(rows,fs,step){
 // Candidate schedules inspect training traces and labels only. All have exactly 4B backward rounds.
 let rec=[],don=[],ops=0;
 for(let i=0;i<B;i++){
  let a=fs[i].a,v2=a[2],v4=a[4],v6=a[6],end=a[T],eps=1e-7;
  let wrong=v4*end<0,weak=Math.abs(v4)<.25*Math.abs(v6);
  if(v6*end>0&&(wrong||weak)&&Math.abs(end)>eps)rec.push({i,wrong,rank:Math.min(3,Math.abs(v6-v4)/(Math.abs(end)+eps))});
  if(v2*end>0&&v4*end>0&&Math.abs(v2)>=.8*Math.abs(v4))don.push({i,rank:Math.min(3,Math.abs(v2)/(Math.abs(v4)+eps))});
 }
 let cmp=(a,b)=>{ops++;return b.rank-a.rank||a.i-b.i;};rec.sort(cmp);don.sort(cmp);
 let cand=ACTIONS.map(kind=>{
  let h=Array(B).fill(4),pairs=[];
  for(let x of rec){if(pairs.length>=4)break;if(kind==="strict"&&!x.wrong)continue;let y=don.find(q=>q.i!==x.i&&h[q.i]===4);if(!y||h[x.i]!==4)continue;h[x.i]=6;h[y.i]=2;pairs.push([x,y]);}
  check(h.reduce((a,b)=>a+b,0)===4*B,"cap");
  const n=pairs.length,avg=(fn)=>pairs.reduce((s,p)=>s+fn(p),0)/Math.max(1,n),loss=fs.reduce((s,f)=>s+f.loss,0)/B;
  let x=[1,step/STEPS,kind==="strict"?1:0,n/4,loss,rec.length/B,don.length/B,avg(p=>p[0].rank),avg(p=>p[1].rank),avg(p=>p[0].wrong?1:0),avg(p=>fs[p[0].i].loss-fs[p[1].i].loss),avg(p=>Math.abs(fs[p[0].i].a[T]))];
  return {kind,h,n,x};
 });
 return {cand,ops};
}
function fit(rows){let a=Array.from({length:F},()=>new Float64Array(F+1));for(let row of rows)for(let i=0;i<F;i++){for(let j=0;j<F;j++)a[i][j]+=row.x[i]*row.x[j];a[i][F]+=row.x[i]*row.y;}for(let i=0;i<F;i++)a[i][i]+=.8;for(let i=0;i<F;i++){let k=i;for(let j=i+1;j<F;j++)if(Math.abs(a[j][i])>Math.abs(a[k][i]))k=j;[a[i],a[k]]=[a[k],a[i]];let z=a[i][i];check(Math.abs(z)>1e-12,"ridge");for(let j=i;j<=F;j++)a[i][j]/=z;for(let j=0;j<F;j++)if(j!==i){let q=a[j][i];for(let k=i;k<=F;k++)a[j][k]-=q*a[i][k];}}return a.map(x=>x[F]);}
function gset(th,rows,fs,h){return rows.map((e,i)=>grad(th,e,fs[i],h[i]));}
function shifted(th,gs,lr=.22){let b=th.slice();update(b,gs,lr);return b;}
function sham(n,r){let ids=Array.from({length:B},(_,i)=>i);for(let i=B-1;i>0;i--){let j=Math.floor(r()*(i+1));[ids[i],ids[j]]=[ids[j],ids[i]];}let h=Array(B).fill(4);for(let i=0;i<n;i++){h[ids[i]]=2;h[ids[n+i]]=6;}return h;}
let fitRows=[],fitRoots=[],fitCost={trainingForward:0,validationForward:0,backwardRounds:0,proposalSortComparisons:0};
for(let root=0;root<FIT;root++){
 let r=rng(1110000+root),v=rng(1120000+root),mix=rng(1130000+root),teacher=Array.from({length:D},()=>r()*2-1),th=init(),deltas=[];
 for(let t=0;t<STEPS;t++){
  let rows=Array.from({length:B},()=>sample(r,teacher,2,6)),audit=Array.from({length:32},()=>sample(v,teacher,2,6)),fs=rows.map(e=>forward(th,e)),p=proposals(rows,fs,t);
  fitCost.trainingForward+=B;fitCost.proposalSortComparisons+=p.ops;
  let fixed=Array(B).fill(4),gs=gset(th,rows,fs,fixed),base=shifted(th,gs),loss0=meanLoss(base,audit);fitCost.backwardRounds+=4*B;fitCost.validationForward+=audit.length;
  let next=[base];
  for(let a of p.cand){if(!a.n)continue;
   // Reuse all unchanged gradients. Only swapped examples require extra backward calls.
   let alt=gs.slice();for(let i=0;i<B;i++)if(a.h[i]!==4){alt[i]=grad(th,rows[i],fs[i],a.h[i]);fitCost.backwardRounds+=a.h[i];}
   let candidate=shifted(th,alt),loss=meanLoss(candidate,audit),y=loss0-loss;
   fitCost.validationForward+=audit.length;fitRows.push({root,step:t,kind:a.kind,x:a.x,y});deltas.push(y);next.push(candidate);
  }
  // Randomized development trajectories expose the predictor to intervention-induced states.
  th=next[Math.floor(mix()*next.length)];
 }
 fitRoots.push({root,n:deltas.length,mean:deltas.length?deltas.reduce((a,b)=>a+b,0)/deltas.length:0});
}
let w=fit(fitRows);
function select(p,thresh){let best=null;for(let a of p.cand)if(a.n){let score=dot(w,a.x);if(score>thresh&&(!best||score>best.score)){best={...a,score};}}return best;}
function dataset(seed){let r=rng(seed),teacher=Array.from({length:D},()=>r()*2-1),train=Array.from({length:STEPS},()=>Array.from({length:B},()=>sample(r,teacher,2,6))),iid=Array.from({length:256},()=>sample(r,teacher,2,6)),ood=Array.from({length:256},()=>sample(r,teacher,7,10));return {train,iid,ood};}
function run(ds,mode,threshold,seed,dose=null,includeOOD=true){
 let th=init(),r=rng(seed),rounds=0,macs=0,sorts=0,traceReads=0,accepted=0,swaps=0,actions=[],lossTrace=[],shuffles=0,proposalBatches=0;
 for(let t=0;t<STEPS;t++){
  let rows=ds.train[t],fs=rows.map(e=>forward(th,e)),h=Array(B).fill(mode==="full"?T:4),chosen=null;
  if(["learned","strict","broad"].includes(mode)){
   let p=proposals(rows,fs,t);sorts+=p.ops;traceReads+=B*4;proposalBatches++;
   if(mode==="learned"){macs+=p.cand.filter(a=>a.n>0).length*F;chosen=select(p,threshold);}
   else chosen=p.cand.find(a=>a.kind===mode&&a.n>0)||null;
   if(chosen)h=chosen.h;
  }
  if(mode==="sham"){let n=dose[t].n;h=sham(n,r);if(n){chosen={kind:"sham",n};shuffles+=B-1;}}
  let n=chosen?.n||0;actions.push({n,kind:chosen?.kind||"fixed",score:chosen?.score??null});if(n)accepted++;swaps+=n;
  let gs=gset(th,rows,fs,h);rounds+=h.reduce((a,b)=>a+b,0);update(th,gs,mode==="full"?.11:.22);lossTrace.push(fs.reduce((a,b)=>a+b.loss,0)/B);
 }
 check(rounds===STEPS*B*(mode==="full"?T:4),"budget parity");
 return {mode,threshold,rounds,macs,sorts,traceReads,shuffles,proposalBatches,accepted,swaps,actions,lossTrace,iid:evalAcc(th,ds.iid),ood:includeOOD?evalAcc(th,ds.ood):null,theta:th};
}
let calRows=[],calSummary=[];
for(let root=0;root<CAL;root++){let ds=dataset(1140000+root),base=run(ds,"fixed",null,root,null,false);calRows.push({root,...base});
 for(let th of THRESH){let a=run(ds,"learned",th,root,null,false);calRows.push({root,...a,delta:base.iid.loss-a.iid.loss});}}
for(let th of THRESH){let a=calRows.filter(r=>r.mode==="learned"&&r.threshold===th),mean=a.reduce((s,r)=>s+r.delta,0)/CAL,sd=Math.sqrt(a.reduce((s,r)=>s+(r.delta-mean)**2,0)/(CAL-1)),lower=mean-2*sd/Math.sqrt(CAL);
 calSummary.push({threshold:th,mean_loss_gain:mean,sd,heuristic_lower:lower,wins:a.filter(r=>r.delta>0).length,mean_accept:a.reduce((s,r)=>s+r.accepted,0)/CAL});}
// Conservative operational gate: choose the largest positive heuristic lower bound, else abstain.
// This is a tuning heuristic across seven thresholds, not a confidence guarantee.
let chosen=calSummary.filter(r=>r.heuristic_lower>0).sort((a,b)=>b.heuristic_lower-a.heuristic_lower||b.threshold-a.threshold)[0]?.threshold??1e6;
let results=[],modes=["fixed","full","strict","broad","learned","sham","learned_ungated"];
for(let root=0;root<ROOTS;root++){
 let ds=dataset(1150000+root),seed=1160000+root;
 let base=run(ds,"fixed",null,seed);results.push({root,...base});
 for(let mode of ["full","strict","broad"])results.push({root,...run(ds,mode,null,seed)});
 let learned=run(ds,"learned",chosen,seed);results.push({root,...learned});
 results.push({root,...run(ds,"sham",null,seed,learned.actions)});
 let ungated=run(ds,"learned",0,seed);results.push({root,...ungated,mode:"learned_ungated"});
}
let means={},paired={};
for(let mode of modes){let a=results.filter(r=>r.mode===mode),avg=f=>a.reduce((s,r)=>s+f(r),0)/ROOTS;means[mode]={iid:avg(r=>r.iid.acc),ood:avg(r=>r.ood.acc),ood_loss:avg(r=>r.ood.loss),rounds:avg(r=>r.rounds),accepted:avg(r=>r.accepted),swaps:avg(r=>r.swaps),controller_macs:avg(r=>r.macs),sort_comparisons:avg(r=>r.sorts),trace_reads:avg(r=>r.traceReads),shuffles:avg(r=>r.shuffles),proposal_batches:avg(r=>r.proposalBatches)};}
for(let mode of modes.filter(m=>m!=="fixed")){let a=results.filter(r=>r.mode===mode);paired[mode]={};for(let cmp of (mode==="learned"?["fixed","sham"]:["fixed"])){let ds=a.map(r=>r.ood.acc-results.find(q=>q.root===r.root&&q.mode===cmp).ood.acc);paired[mode][cmp]={mean:ds.reduce((s,d)=>s+d,0)/ROOTS,wins:ds.filter(d=>d>0).length,ties:ds.filter(d=>d===0).length,root_deltas:ds};}}
return {schema:"TRMP-GYM-02D/v1",scope:"exploratory downstream-loss regression and conservative action gate; fixed scalar nonlinear graph model, no native TRMP/BPD",config:{T,N,E,D,P,B,STEPS,ROOTS,F,FIT,CAL,THRESH,fit_seeds:[1110000,1110015],audit_seeds:[1120000,1120015],cal_seeds:[1140000,1140011],explore_seeds:[1150000,1150007],reserved_confirmation:[610000,610063],candidate_train_depth:[2,6],audit_depth:[2,6],eval_depth:[7,10],primary:"learned vs fixed and sham"},checks:{fd,forwardParity,maxErr},fit:{weights:w,rows:fitRows.length,fitRoots,fitCost,labels:fitRows},calibration:{chosen,summary:calSummary,rows:calRows},means,paired,results};
}

console.log(JSON.stringify(outcomePilot(), null, 2));
