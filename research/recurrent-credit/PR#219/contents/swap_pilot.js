function swapPilot(){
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
function update(th,gs){let q=new Float64Array(P);for(const g of gs)for(let j=0;j<P;j++)q[j]+=g[j]/gs.length;let scale=Math.min(1,3/(Math.sqrt(norm(q))+1e-12));for(let j=0;j<P;j++)th[j]-=.22*scale*q[j];for(let j=D;j<D+4;j++)th[j]=Math.max(-1.4,Math.min(1.4,th[j]));}
let fd=0,maxErr=0,forwardParity=0;
{let r=rng(1976),teacher=Array.from({length:D},()=>r()*2-1);for(let i=0;i<9;i++){let e=sample(r,teacher,2,9),th=init().map(x=>x+(r()-.5)*.12),f=forward(th,e);for(let k of HS){let a=grad(th,e,f,k),frozen=k===T?null:f;check(Math.abs(forward(th,e,k,frozen).logit-f.logit)<1e-12,"forward parity");forwardParity++;for(let j=0;j<P;j++){let tp=th.slice(),tm=th.slice();tp[j]+=1e-5;tm[j]-=1e-5;let num=(forward(tp,e,k,frozen).loss-forward(tm,e,k,frozen).loss)/2e-5;let err=Math.abs(num-a[j]);maxErr=Math.max(maxErr,err);check(err<1e-6,"gradient fd "+k+" "+j+" "+err);fd++;}}}}
function evalAcc(th,rows){let n=0,loss=0,by=[{n:0,hit:0},{n:0,hit:0},{n:0,hit:0}];for(let e of rows){let f=forward(th,e),hit=(f.logit>=0?1:-1)===e.y?1:0;n+=hit;loss+=f.loss;by[e.kind].n++;by[e.kind].hit+=hit;}return {acc:n/rows.length,loss:loss/rows.length,by};}

const modes=["fixed","cap1","cap2","cap4","broad2","sham1","sham2","sham4","shamBroad2","full"];
function riskSwap(fs,cap,broad){
 let recipients=[],donors=[],comparisons=0;
 for(let i=0;i<B;i++){
  let a=fs[i].a,v2=a[2],v4=a[4],v6=a[6],end=a[T],eps=1e-7;
  if(Math.abs(end)<eps)continue;
  let good6=v6*end>0,wrong4=v4*end<0,weak4=Math.abs(v4)<.25*Math.abs(v6);
  if(good6&&(wrong4||(broad&&weak4)))recipients.push({i,priority:Math.abs(v6-v4)/(Math.abs(end)+eps)});
  if(v2*end>0&&v4*end>0&&Math.abs(v2)>=.8*Math.abs(v4))donors.push({i,priority:Math.abs(v2)/(Math.abs(v4)+eps)});
 }
 function compare(a,b){comparisons++;return b.priority-a.priority||a.i-b.i;}
 recipients.sort(compare);donors.sort(compare);
 let h=Array(B).fill(4),n=0;
 for(let a of recipients){if(n>=cap)break;let j=donors.findIndex(q=>q.i!==a.i&&h[q.i]===4);if(j<0)continue;h[a.i]=6;h[donors[j].i]=2;n++;}
 check(h.reduce((x,y)=>x+y,0)===4*B,"swap cap");return {h,n,comparisons};
}
function sham(n,r){let ids=Array.from({length:B},(_,i)=>i);for(let i=B-1;i>0;i--){let j=Math.floor(r()*(i+1));[ids[i],ids[j]]=[ids[j],ids[i]];}let h=Array(B).fill(4);for(let i=0;i<n;i++){h[ids[i]]=2;h[ids[n+i]]=6;}return h;}
function meanLoss(th,rows){return rows.reduce((a,e)=>a+forward(th,e).loss,0)/rows.length;}
let results=[];
for(let root=0;root<ROOTS;root++){
 let r=rng(720000+root),ar=rng(820000+root),teacher=Array.from({length:D},()=>r()*2-1),train=Array.from({length:STEPS},()=>Array.from({length:B},()=>sample(r,teacher,2,6))),iid=Array.from({length:256},()=>sample(r,teacher,2,6)),ood=Array.from({length:256},()=>sample(r,teacher,7,10));
 let auditRows=Array.from({length:STEPS},()=>Array.from({length:16},()=>sample(ar,teacher,7,10))),schedules={};
 for(let mode of modes){
  let th=init(),pr=rng(920000+root),rounds=0,swaps=0,anti=0,nonzero=0,alignSum=0,fullAuditCalls=0,extraFixedCalls=0,extraAuditForward=0,compareOps=0,traceReads=0,look=[],opposedByH={2:0,4:0,6:0,10:0};
  let isTrace=["cap1","cap2","cap4","broad2"].includes(mode),isSham=mode.startsWith("sham"),traceMode=isSham?({sham1:"cap1",sham2:"cap2",sham4:"cap4",shamBroad2:"broad2"}[mode]):mode;
  if(isTrace)schedules[mode]=[];
  for(let step=0;step<STEPS;step++){
   let rows=train[step],fs=rows.map(e=>forward(th,e)),h=Array(B).fill(mode==="full"?T:4),n=0;
   if(isTrace){let q=riskSwap(fs,mode==="cap1"?1:mode==="cap4"?4:2,mode==="broad2");h=q.h;n=q.n;compareOps+=q.comparisons;traceReads+=B*4;schedules[mode].push(n);}
   if(isSham){n=schedules[traceMode][step];h=sham(n,pr);}
   swaps+=n;let gs=[],fixedGs=[];
   for(let i=0;i<B;i++){let e=rows[i],f=fs[i],k=h[i],g=grad(th,e,f,k);gs.push(g);rounds+=k;
    let ref=k===T?g:grad(th,e,f,T);if(k!==T)fullAuditCalls++;
    let a=dot(g,ref,D+4),ng=norm(g,D+4),nr=norm(ref,D+4);if(ng>1e-10&&nr>1e-10){nonzero++;if(a<0){anti++;opposedByH[k]++;}alignSum+=a/Math.sqrt(ng*nr);}
    if((isTrace||isSham)&&n>0){fixedGs.push(k===4?g:grad(th,e,f,4));if(k!==4)extraFixedCalls++;}
   }
   if((isTrace||isSham)&&n>0){let c=th.slice(),v=th.slice();update(c,gs);update(v,fixedGs);let delta=meanLoss(v,auditRows[step])-meanLoss(c,auditRows[step]);extraAuditForward+=2*auditRows[step].length;look.push(delta);}
   update(th,gs);
  }
  results.push({root,mode,rounds,swaps,anti,nonzero,cosine:alignSum/Math.max(1,nonzero),opposedByH,forward_edge_scans:STEPS*B*T*E,backward_edge_scans:rounds*E,trace_reads:traceReads,sort_comparisons:compareOps,fullAuditCalls,extraFixedCalls,extraAuditForward,lookahead_deltas:look,lookahead_mean:look.length?look.reduce((x,y)=>x+y,0)/look.length:null,iid:evalAcc(th,iid),ood:evalAcc(th,ood),theta:th});
 }
}
let means={},paired={};
for(let m of modes){let rows=results.filter(x=>x.mode===m),avg=f=>rows.reduce((a,b)=>a+f(b),0)/ROOTS;let look=rows.filter(x=>x.lookahead_mean!==null);means[m]={ood:avg(x=>x.ood.acc),iid:avg(x=>x.iid.acc),ood_loss:avg(x=>x.ood.loss),swaps:avg(x=>x.swaps),anti:avg(x=>x.anti),cosine:avg(x=>x.cosine),rounds:avg(x=>x.rounds),trace_reads:avg(x=>x.trace_reads),sort_comparisons:avg(x=>x.sort_comparisons),fullAuditCalls:avg(x=>x.fullAuditCalls),extraFixedCalls:avg(x=>x.extraFixedCalls),extraAuditForward:avg(x=>x.extraAuditForward),lookahead_mean:look.length?look.reduce((a,b)=>a+b.lookahead_mean,0)/look.length:null,lookahead_roots:look.length};}
for(let m of ["cap1","cap2","cap4","broad2"]){paired[m]={};for(let base of ["fixed",({cap1:"sham1",cap2:"sham2",cap4:"sham4",broad2:"shamBroad2"}[m])]){let ds=results.filter(x=>x.mode===m).map(x=>x.ood.acc-results.find(y=>y.mode===base&&y.root===x.root).ood.acc);paired[m][base]={mean:ds.reduce((x,y)=>x+y,0)/ROOTS,wins:ds.filter(x=>x>0).length,ties:ds.filter(x=>x===0).length,root_deltas:ds};}}
return {schema:"TRMP-GYM-02B/v1",scope:"exploratory capped fixed-window exchanges, learned shared nonlinear operator, same round budget and dose-matched random swaps, independent same-state lookahead audit; no native BPD/TRMP",config:{T,N,E,D,P,B,STEPS,ROOTS,root_seeds:[720000,720007],audit_seeds:[820000,820007],reserved_confirmation_seeds:[610000,610063],train_depth:[2,6],ood_depth:[7,10],eval_per_split:256,primary:"cap2 vs fixed and sham2"},checks:{fd,forwardParity,maxErr},means,paired,results};
}

console.log(JSON.stringify(swapPilot(), null, 2));
