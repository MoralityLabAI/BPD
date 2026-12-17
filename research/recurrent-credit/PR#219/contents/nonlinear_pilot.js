function nonlinearPilot(){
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
function features(e,f,k){let v=f.a[k],end=f.a[T],peak=Math.max(...f.a.map(Math.abs)),frac=k/T,agree=v*end>0?1:v*end<0?-1:0;return [1,frac,frac*frac,e.dist/T,k>=e.dist?1:0,Math.abs(v),Math.abs(end),agree,Math.abs(v-end),Math.abs(v)/(peak+1e-5),agree*frac,Math.abs(f.a[Math.max(0,k-2)]-v),Math.abs(f.a[T]-f.a[T-2]),Math.abs(f.z)];}
let F=14;
function utility(g,ref){let n=norm(ref,D+4)+1e-8;return Math.max(-2,Math.min(2,(dot(g,ref,D+4)-.12*norm(g,D+4))/n));}
function fit(rows){let a=Array.from({length:F},()=>new Float64Array(F+1));for(const {x,y} of rows)for(let i=0;i<F;i++){for(let j=0;j<F;j++)a[i][j]+=x[i]*x[j];a[i][F]+=x[i]*y;}for(let i=0;i<F;i++)a[i][i]+=.8;for(let i=0;i<F;i++){let k=i;for(let j=i+1;j<F;j++)if(Math.abs(a[j][i])>Math.abs(a[k][i]))k=j;[a[i],a[k]]=[a[k],a[i]];let z=a[i][i];check(Math.abs(z)>1e-12,"singular");for(let j=i;j<=F;j++)a[i][j]/=z;for(let j=0;j<F;j++)if(j!==i){let q=a[j][i];for(let k=i;k<=F;k++)a[j][k]-=q*a[i][k];}}return a.map(x=>x[F]);}
let dev=[],devCounts={full_training:0,partial_probes:0};
for(let root=0;root<8;root++){let r=rng(310000+root),teacher=Array.from({length:D},()=>r()*2-1),th=init();for(let t=0;t<8;t++){let rows=Array.from({length:B},()=>sample(r,teacher,2,6)),gs=[];for(let e of rows){let f=forward(th,e),ref=grad(th,e,f,T);gs.push(ref);devCounts.full_training++;for(let k of HS.slice(1)){let g=k===T?ref:grad(th,e,f,k);if(k!==T)devCounts.partial_probes++;dev.push({x:features(e,f,k),y:utility(g,ref)});}}update(th,gs);}}
const weights=fit(dev);
function allocate(rows,fs,mode,r){if(mode==="fixed")return {hs:rows.map(()=>4),mac:0,dp:0};if(mode==="full")return {hs:rows.map(()=>T),mac:0,dp:0};
 let mac=0,ops=0;
 let scores=rows.map((e,i)=>HS.map(k=>{if(k===0)return 0;let f=fs[i];
 if(mode==="random")return r();
 if(mode==="topology")return k>=e.dist?1-.001*k:0;
 if(mode==="trace"){let v=f.a[k],end=f.a[T];return v*end>0?Math.min(1,Math.abs(v)/(Math.abs(end)+1e-5))-.001*k:0;}
 mac+=F;return dot(weights,features(e,f,k));}));
 // Exact multiple-choice knapsack over half-round units. Unused budget allowed.
 let values=new Float64Array(CAP+1).fill(-Infinity);values[0]=0;let choices=[];
 for(let i=0;i<B;i++){let next=new Float64Array(CAP+1).fill(-Infinity),pick=new Int8Array(CAP+1).fill(-1);for(let b=0;b<=CAP;b++)if(Number.isFinite(values[b]))for(let j=0;j<HS.length;j++){let nb=b+j;if(nb>CAP)break;ops++;let v=values[b]+scores[i][j];if(v>next[nb]){next[nb]=v;pick[nb]=j;}}values=next;choices.push(pick);}
 let end=0;for(let b=1;b<=CAP;b++)if(values[b]>values[end])end=b;let hs=Array(B);for(let i=B-1;i>=0;i--){let j=choices[i][end];check(j>=0,"dp");hs[i]=HS[j];end-=j;}
 if(mode==="shuffled")for(let i=B-1;i>0;i--){let j=Math.floor(r()*(i+1));[hs[i],hs[j]]=[hs[j],hs[i]];}
 check(hs.reduce((a,b)=>a+b,0)<=2*CAP,"cap");return {hs,mac,dp:ops};
}
function evalAcc(th,rows){let n=0,loss=0,by=[{n:0,hit:0},{n:0,hit:0},{n:0,hit:0}];for(let e of rows){let f=forward(th,e),hit=(f.logit>=0?1:-1)===e.y?1:0;n+=hit;loss+=f.loss;by[e.kind].n++;by[e.kind].hit+=hit;}return {acc:n/rows.length,loss:loss/rows.length,by};}
const modes=["fixed","random","topology","trace","shuffled","learned","full"],results=[];
for(let root=0;root<ROOTS;root++){let r=rng(410000+root),teacher=Array.from({length:D},()=>r()*2-1),train=Array.from({length:STEPS},()=>Array.from({length:B},()=>sample(r,teacher,2,6))),iid=Array.from({length:256},()=>sample(r,teacher,2,6)),ood=Array.from({length:256},()=>sample(r,teacher,7,10));
 for(let mode of modes){let th=init(),pr=rng(510000+root),rounds=0,mac=0,dp=0,anti=0,nonzero=0,alignSum=0,auditCount=0;
  for(let rows of train){let fs=rows.map(e=>forward(th,e)),sel=allocate(rows,fs,mode,pr),gs=[];mac+=sel.mac;dp+=sel.dp;
   for(let i=0;i<B;i++){let e=rows[i],f=fs[i],k=sel.hs[i],g=grad(th,e,f,k);gs.push(g);rounds+=k;
    // Audit-only reference, never enters allocation or model update. Count separately.
    let ref=k===T?g:grad(th,e,f,T),a=dot(g,ref,D+4),ng=norm(g,D+4),nr=norm(ref,D+4);if(ng>1e-10&&nr>1e-10){nonzero++;if(a<0)anti++;alignSum+=a/Math.sqrt(ng*nr);}if(k!==T)auditCount++;
   }update(th,gs);
  }
  results.push({root,mode,rounds,forward_edge_scans:STEPS*B*T*E,backward_edge_scans:rounds*E,controller_macs:mac,allocator_dp_transitions:dp,audit_full_gradient_calls:auditCount,audit_anti:anti,audit_nonzero:nonzero,audit_cosine:alignSum/Math.max(1,nonzero),iid:evalAcc(th,iid),ood:evalAcc(th,ood),theta:th});
 }
}
let means={},paired={};for(let m of modes){let rows=results.filter(x=>x.mode===m),avg=f=>rows.reduce((a,b)=>a+f(b),0)/ROOTS;means[m]={iid:avg(x=>x.iid.acc),ood:avg(x=>x.ood.acc),ood_loss:avg(x=>x.ood.loss),rounds:avg(x=>x.rounds),anti:avg(x=>x.audit_anti),nonzero:avg(x=>x.audit_nonzero),cosine:avg(x=>x.audit_cosine),controller_macs:avg(x=>x.controller_macs),allocator_dp_transitions:avg(x=>x.allocator_dp_transitions),backward_edge_scans:avg(x=>x.backward_edge_scans),forward_edge_scans:avg(x=>x.forward_edge_scans),audit_full_gradient_calls:avg(x=>x.audit_full_gradient_calls)};
 if(m!=="learned"){let ds=results.filter(x=>x.mode==="learned").map(x=>x.ood.acc-results.find(y=>y.mode===m&&y.root===x.root).ood.acc);paired[m]={mean:ds.reduce((a,b)=>a+b,0)/ROOTS,wins:ds.filter(x=>x>0).length,ties:ds.filter(x=>x===0).length,root_deltas:ds};}
}
return {schema:"TRMP-GYM-02A/v1",scope:"independent nonlinear scalar message-passing model, trainable shared recurrence and answer state, manual BPTT; exploratory roots, no native TRMP/BPD",config:{T,N,E,D,P,B,STEPS,ROOTS,HS,dev_root_seeds:[310000,310007],exploratory_root_seeds:[410000,410007],reserved_confirmation_seeds:[610000,610063],train_depth:[2,6],ood_depth:[7,10],eval_per_split:256},checks:{fd,forwardParity,maxErr},controller:{features:F,weights,training_rows:dev.length,devCounts},means,paired,results};
}

console.log(JSON.stringify(nonlinearPilot(), null, 2));
