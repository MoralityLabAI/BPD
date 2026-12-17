"use strict";
function library(){
const assert=(x,m)=>{if(!x)throw Error(m)},mean=x=>x.reduce((a,b)=>a+b,0)/x.length,T=.75,N=16,steps=2,bs=[0,1,2],eps=[0,1/16,1/8],arms=["V","VR","B2","B3","E","VR1","VR2"],sgA=[1,1,-1,-1],sgB=[1,-1,1,-1];
function rng(s){return()=>{s=(s+0x6D2B79F5)|0;let t=Math.imul(s^(s>>>15),1|s);t^=t+Math.imul(t^(t>>>7),61|t);return((t^(t>>>14))>>>0)/4294967296}}
function shuffle(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
const close=(a,b,t=1e-10)=>Math.abs(a-b)<=t;
function bin(m){const p=(1+m)/2,out=[];let c=1;for(let k=0;k<=N;k++){out.push(c*p**k*(1-p)**(N-k));c=c*(N-k)/(k+1)}assert(close(out.reduce((s,x)=>s+x,0),1,1e-12),"binomial");return out}
function entropy(v){let h=0;for(const x of v)if(x>0)h-=x*Math.log(x);return h}
function make(G,K,d,e){
 const cores=[];for(let a=2*G;a<d-2;a++)for(let b=a+1;b<d-2;b++)for(let c=b+1;c<d-2;c++)if(cores.length<K)cores.push([a,b,c]);assert(cores.length===K,"core roster");
 const cells=G*K,H=4*cells,queries=[],mu=[T*T*(1-2*e)**2,T*(1-2*e)**4];
 const qadd=(bits,affected,type,signs)=>{const l=[bin(0),bin(mu[type]),bin(-mu[type])],ent=l.map(entropy);queries.push({bits,affected,type,signs,l,ent})};
 for(let g=0;g<G;g++)qadd([2*g,2*g+1],Array.from({length:K},(_,k)=>g*K+k),0,sgA.map((v,j)=>v*sgB[j]));
 for(let c=0;c<cells;c++){const g=Math.floor(c/K),k=c%K;qadd([...cores[k],2*g],[c],1,sgA);qadd([...cores[k],2*g+1],[c],1,sgB)}
 assert(new Set(queries.map(q=>q.bits.slice().sort((a,b)=>a-b).join(","))).size===queries.length,"unique query roster");
 return{G,K,d,e,cells,H,queries,mu,cores};
}
function prior(m){return new Float64Array(m.H).fill(1/m.H)}
function mass(p,c){const i=4*c;return Math.abs(p[i]+p[i+1]-p[i+2]-p[i+3])+Math.abs(p[i]-p[i+1]+p[i+2]-p[i+3])}
function decision(m,p){let best=-1,c=0;for(let j=0;j<m.cells;j++){const s=mass(p,j);if(s>best+1e-12){best=s;c=j}}const i=4*c;return{cell:c,signs:[p[i]+p[i+1]-p[i+2]-p[i+3]<-1e-12?-1:1,p[i]-p[i+1]+p[i+2]-p[i+3]<-1e-12?-1:1],value:.5+T*best/4}}
function update(m,p,qid,count,work){const q=m.queries[qid],v=new Float64Array(m.H);for(let i=0;i<m.H;i++)v[i]=p[i]*q.l[0][count];for(const c of q.affected)for(let h=0;h<4;h++)v[4*c+h]=p[4*c+h]*q.l[q.signs[h]>0?1:2][count];const z=v.reduce((a,b)=>a+b,0);assert(z>0&&Number.isFinite(z),"normalizer");for(let i=0;i<v.length;i++)v[i]/=z;assert(close(v.reduce((a,b)=>a+b,0),1,1e-12),"posterior normalization");if(work){work.updateHypotheses+=m.H;work.updateAffected+=4*q.affected.length}return{p:v,z}}
function work(){return{queryVisits:0,outcomeTerms:0,affectedHypotheses:0,unaffectedCellTests:0,updateHypotheses:0,updateAffected:0,simulatedOutcomes:0,cdfTerms:0,hypothesisDrawTerms:0,rolloutBranches:0,terminalCellTests:0}}
function scores(m,p,mode,w){const values=[],cm=Array.from({length:m.cells},(_,c)=>mass(p,c));for(const q of m.queries){
 w.queryVisits++;let plus=0,minus=0;
 for(const c of q.affected)for(let h=0;h<4;h++){if(q.signs[h]>0)plus+=p[4*c+h];else minus+=p[4*c+h];w.affectedHypotheses++}
 const other=Math.max(0,1-plus-minus);
 if(mode==="V"){const u=m.mu[q.type];values.push(u*u*(plus+minus-(plus-minus)**2));continue}
 if(mode==="I"){let H=0;for(let k=0;k<=N;k++){const z=other*q.l[0][k]+plus*q.l[1][k]+minus*q.l[2][k];if(z>0)H-=z*Math.log(z);w.outcomeTerms++}values.push(H-other*q.ent[0]-plus*q.ent[1]-minus*q.ent[2]);continue}
 assert(mode==="R","mode");let base=0;for(let c=0;c<m.cells;c++){w.unaffectedCellTests++;if(!q.affected.includes(c))base=Math.max(base,cm[c])}let total=0;
 for(let k=0;k<=N;k++){let best=base*q.l[0][k];for(const c of q.affected){let a=0,b=0;for(let h=0;h<4;h++){const z=p[4*c+h]*q.l[q.signs[h]>0?1:2][k];a+=sgA[h]*z;b+=sgB[h]*z;w.affectedHypotheses++}best=Math.max(best,Math.abs(a)+Math.abs(b))}total+=best;w.outcomeTerms++}
 values.push(.5+T*total/4);
 }return values}
function pick(v,order){let i=order[0];for(const j of order)if(v[j]>v[i]+1e-12)i=j;return i}
function world(m,seed,cell,signs,e,r){const batches=[],A=m.queries[m.G+2*cell].bits,B=m.queries[m.G+2*cell+1].bits;
 const parity=(row,bits)=>bits.reduce((z,i)=>z^row[i],0);
 for(let t=0;t<steps;t++){const batch=[];for(let n=0;n<N;n++){const row=Array.from({length:m.d},()=>r()<.5?0:1);
 const a=r()<(1+T*signs[0])/2?0:1,b=r()<(1+T*signs[1])/2?0:1;
 if(parity(row,A)!==a)row[A[3]]^=1;if(parity(row,B)!==b)row[B[3]]^=1;
 assert(parity(row,A)===a&&parity(row,B)===b,"clean parity generation");
 for(let i=0;i<m.d;i++)if(r()<e)row[i]^=1;batch.push(row)}
 batches.push(batch)}
 const count=(t,q)=>{const bits=q<0?[m.d-2,m.d-1]:m.queries[q].bits;let z=0;for(const row of batches[t])z+=1-parity(row,bits);return z};
 const independent=(t,q)=>{const bits=q<0?[m.d-2,m.d-1]:m.queries[q].bits;let z=0;for(const row of batches[t]){let v=1;for(const i of bits)v*=row[i]?-1:1;if(v===1)z++}return z};
 return {count,independent};
}

function variance(m,p,w){
 const v=new Float64Array(m.queries.length),gMass=new Float64Array(m.G),gSign=new Float64Array(m.G),a=m.mu[0]**2,b=m.mu[1]**2;
 for(let c=0;c<m.cells;c++){const i=4*c,x=p[i],y=p[i+1],z=p[i+2],u=p[i+3],s=x+y+z+u,sa=x+y-z-u,sb=x-y+z-u,g=Math.floor(c/m.K);
  gMass[g]+=s;gSign[g]+=x-y-z+u;v[m.G+2*c]=b*(s-sa*sa);v[m.G+2*c+1]=b*(s-sb*sb);}
 for(let g=0;g<m.G;g++)v[g]=a*(gMass[g]-gSign[g]*gSign[g]);
 w.queryVisits+=m.queries.length;w.affectedHypotheses+=12*m.cells;return v;
}
function sampleHyp(p,u,w){let a=0;for(let i=0;i<p.length;i++){a+=p[i];w.hypothesisDrawTerms++;if(u<a||i===p.length-1)return i}throw Error("draw")}
function sampleCount(m,qid,h,u,w){const q=m.queries[qid],cell=h>>2,sign=h&3,l=q.l[q.affected.includes(cell)?q.signs[sign]>0?1:2:0];let a=0;w.simulatedOutcomes++;for(let k=0;k<=N;k++){a+=l[k];w.cdfTerms++;if(u<a||k===N)return k}throw Error("count")}
function plan(m,p,remaining,seed,t,arm,w){
 const order=m.queries.map((_,i)=>i),v=variance(m,p,w),v0=pick(v,order);
 if(remaining===1)return {q:pick(scores(m,p,"R",w),order),horizon:1,candidates:[],estimates:[]};
 const candidates=[...new Set([v0,pick(v,order.slice(0,m.G)),pick(v,order.slice(m.G)),pick(scores(m,p,"R",w),order)])];
 const h=arm==="L"?Math.min(3,remaining):remaining,offset=arm==="P1"?100000003:arm==="P2"?200000033:0;
 const rr=rng((seed+0x6a09e667+(t+1)*0x9e3779b1+offset)|0);
 const scenarios=Array.from({length:8},()=>({latent:sampleHyp(p,rr(),w),u:Array.from({length:16},()=>rr())}));
 const estimates=candidates.map(first=>{let total=0;for(const s of scenarios){let pp=p,q=first;w.rolloutBranches++;for(let j=0;j<h;j++){if(j)q=pick(variance(m,pp,w),order);const k=sampleCount(m,q,s.latent,s.u[j],w);pp=update(m,pp,q,k,w).p;}total+=decision(m,pp).value;w.terminalCellTests+=m.cells}return total/scenarios.length});
 const best=pick(estimates,candidates.map((_,i)=>i));return{q:estimates[best]>estimates[0]+.01?candidates[best]:v0,horizon:h,candidates,estimates};
}

const order=Array.from({length:10},(_,i)=>i),H=16,C=4;
const W=()=>({nodes:0,h1Calls:0,h1Candidates:0,h1CountTerms:0,branches:0,likelihoodProducts:0});
function plus(a,b){for(const k of Object.keys(a))a[k]+=b[k]}
function setup(e){
 const m=make(2,2,12,e);
 m.L=m.queries.map(q=>Array.from({length:N+1},(_,k)=>Float64Array.from({length:H},(_,h)=>q.l[q.affected.includes(h>>2)?q.signs[h&3]>0?1:2:0][k])));
 return m;
}
function U(p){let best=0;for(let c=0;c<C;c++){const i=4*c,a=p[i],b=p[i+1],z=p[i+2],d=p[i+3];best=Math.max(best,Math.abs(a+b-z-d)+Math.abs(a-b+z-d))}return best}
function one(m,p,w,out=null){
 w.h1Calls++;w.h1Candidates+=10;w.h1CountTerms+=170;
 const a0=mass(p,0),a1=mass(p,1),a2=mass(p,2),a3=mass(p,3),cm=[a0,a1,a2,a3];
 let best=0;
 for(let qid=0;qid<10;qid++){
  const q=m.queries[qid],i=q.affected[0]*4,j=q.affected.length===2?q.affected[1]*4:-1;
  let other=0;for(let c=0;c<C;c++)if(c!==i/4&&c!==j/4)other=Math.max(other,cm[c]);
  const a=p[i],b=p[i+1],c=p[i+2],d=p[i+3];
  let sum=0;for(let k=0;k<=N;k++){
   const l=m.L[qid][k],x=a*l[i],y=b*l[i+1],z=c*l[i+2],v=d*l[i+3];
   let mx=Math.max(other*q.l[0][k],Math.abs(x+y-z-v)+Math.abs(x-y+z-v));
   if(j>=0){const A=p[j]*l[j],B=p[j+1]*l[j+1],D=p[j+2]*l[j+2],E=p[j+3]*l[j+3];mx=Math.max(mx,Math.abs(A+B-D-E)+Math.abs(A-B+D-E))}
   sum+=mx;
  }
  if(out)out[qid]=sum;if(sum>best)best=sum;
 }
 return best;
}
function bell(m,p,h,w,out=null){
 w.nodes++;
 if(h===1)return one(m,p,w,out);
 const pp=new Float64Array(H);let best=0;
 for(let q=0;q<10;q++){
  let v=0;for(let k=0;k<=N;k++){
   const l=m.L[q][k];for(let i=0;i<H;i++)pp[i]=p[i]*l[i];w.branches++;w.likelihoodProducts+=H;
   v+=bell(m,pp,h-1,w);
  }
  if(out)out[q]=v;best=Math.max(best,v);
 }
 return best;
}

const Q=10,M=N+1,A=Q*M,range=n=>Array.from({length:n},(_,i)=>i);
function symmetries(){
 const out=[];
 for(let gs=0;gs<2;gs++)for(let cs=0;cs<4;cs++)for(let ss=0;ss<4;ss++)for(let f=0;f<16;f++){
  const qm=new Int8Array(Q),flip=new Int8Array(Q),hm=new Int8Array(H);
  for(let g=0;g<2;g++){
   const ng=g^gs,cSwap=(cs>>g)&1,sSwap=(ss>>g)&1,fa=(f>>(2*g))&1,fb=(f>>(2*g+1))&1;
   qm[g]=ng;flip[g]=fa^fb;
   for(let k=0;k<2;k++){
    const c=g*2+k,nc=ng*2+(k^cSwap);
    for(let side=0;side<2;side++){
     const q=2+2*c+side;qm[q]=2+2*nc+(side^sSwap);flip[q]=side===0?fa:fb;
    }
    for(let sign=0;sign<4;sign++){
     let a=((sign>>1)&1)^fa,b=(sign&1)^fb;
     if(sSwap)[a,b]=[b,a];hm[c*4+sign]=nc*4+2*a+b;
    }
   }
  }
  assert(new Set(qm).size===Q&&new Set(hm).size===H,"permutation");
  out.push({qm,flip,hm});
 }
 assert(out.length===512,"group size");
 return out;
}
const transforms=symmetries();
function canonical(history){
 let best=null,tr=null;
 for(const s of transforms){
  const v=history.map(([q,k])=>s.qm[q]*M+(s.flip[q]?N-k:k)).sort((a,b)=>a-b);
  if(best===null||v[0]<best[0]||(v[0]===best[0]&&v[1]<best[1])){best=v;tr=s}
 }
 return {key:best.join(","),history:best.map(x=>[Math.floor(x/M),x%M]),tr};
}
function post(m,history){let p=prior(m);for(const [q,c] of history)p=update(m,p,q,c).p;return p}

const total=1+A+A*(A+1)/2;
const idx=h=>h.length===0?0:h.length===1?1+h[0]:1+A+h[0]*A-h[0]*(h[0]-1)/2+h[1]-h[0];
const hists=[[],...range(A).map(a=>[a])];for(let a=0;a<A;a++)for(let b=a;b<A;b++)hists.push([a,b]);
assert(hists.length===total&&hists.every((h,i)=>idx(h)===i),"index bijection");
const decode=h=>h.map(x=>[Math.floor(x/M),x%M]);
const add=(h,q,k)=>h.concat(q*M+k).sort((a,b)=>a-b);
const transform=(h,s)=>h.map(a=>s.qm[Math.floor(a/M)]*M+(s.flip[Math.floor(a/M)]?N-a%M:a%M)).sort((a,b)=>a-b);
const max=v=>Math.max(...v),mask=v=>{const m=max(v);return v.reduce((x,y,q)=>x|(y>=m-1e-12?1<<q:0),0)},choose=bits=>{for(let q=0;q<Q;q++)if(bits&(1<<q))return q;throw Error("empty mask")};
function orbit(){
 const rep=new Int32Array(total).fill(-1),tr=new Int16Array(total).fill(-1),reps=[];let visits=0;
 for(let i=0;i<total;i++)if(rep[i]<0){
  reps.push(i);
  for(let j=0;j<transforms.length;j++){const k=idx(transform(hists[i],transforms[j]));visits++;if(rep[k]<0){rep[k]=i;tr[k]=j}else assert(rep[k]===i,"orbit overlap")}
 }
 assert(rep.every((x,i)=>x>=0&&x<=i)&&tr.every(x=>x>=0),"coverage");
 return{rep,tr,reps,visits,byDepth:[0,1,2].map(d=>reps.filter(i=>hists[i].length===d).length)};
}
const or=orbit();
function remap(v,i){const a=Array(Q),s=transforms[or.tr[i]];for(let q=0;q<Q;q++)a[s.qm[q]]=v[q];return a}
function expected(m,p,h,next,counters){
 const out=[];for(let q=0;q<Q;q++){let v=0;for(let k=0;k<M;k++){const u=update(m,p,q,k);v+=u.z*next(idx(add(h,q,k)));counters.sums++;counters.lookups++}out.push(v)}return out;
}
function compile(){
 const tables=[],summ=[],checks={likelihood:0,utility:0,allQ:0,mask:0,denseAction:0,canonicalAudit:0,prior:0,maxError:0,maxPolicyRegret:0,probability:0};
 for(const e of eps){
  const m=setup(e),map=new Map(),counters={posteriorStates:0,terminalTerms:0,sums:0,lookups:0},denseRef=new Array(total),refCost={posteriorStates:0,terminalTerms:0,sums:0,lookups:0};
  for(const s of transforms)for(let q=0;q<Q;q++)for(let k=0;k<M;k++)for(let j=0;j<H;j++){
   assert(close(m.L[q][k][j],m.L[s.qm[q]][s.flip[q]?N-k:k][s.hm[j]],1e-14),"likelihood equivariance");checks.likelihood++;
  }
  for(const i of or.reps.slice().reverse()){
   const h=hists[i],p=post(m,decode(h));counters.posteriorStates++;let v;
   if(h.length===2){const w=W(),a=new Float64Array(Q);one(m,p,w,a);v=Array.from(a,x=>.5+T*x/4);counters.terminalTerms+=w.h1CountTerms}
   else v=expected(m,p,h,j=>max(map.get(or.rep[j])),counters);
   map.set(i,v);
  }
  const digits=[],refDigits=[];
  for(let i=total-1;i>=0;i--){
   const h=hists[i],p=post(m,decode(h));refCost.posteriorStates++;let v;
   if(h.length===2){const w=W(),a=new Float64Array(Q);one(m,p,w,a);v=Array.from(a,x=>.5+T*x/4);refCost.terminalTerms+=w.h1CountTerms}
   else v=expected(m,p,h,j=>max(denseRef[j]),refCost);
   denseRef[i]=v;
   const cv=remap(map.get(or.rep[i]),i),p0=post(m,decode(hists[or.rep[i]])),s=transforms[or.tr[i]];
   for(let j=0;j<H;j++)assert(close(p[j],p0[s.hm.indexOf(j)],1e-12),"orbit posterior");
   assert(close(U(p),U(p0),1e-12),"orbit utility");checks.utility++;
   for(let q=0;q<Q;q++){const err=Math.abs(v[q]-cv[q]);checks.maxError=Math.max(checks.maxError,err);assert(err<1e-10,"dense Q mismatch");checks.allQ++}
   const ma=mask(cv),mb=mask(v),qa=choose(ma),qb=choose(mb);if(ma===mb)checks.mask++;
   const regret=max(v)-v[qa];checks.maxPolicyRegret=Math.max(checks.maxPolicyRegret,regret);assert(regret<3e-12,"compiled regret");if(qa===qb)checks.denseAction++;
   digits[i]=String(qa);refDigits[i]=String(qb);
  }
  const rows=or.reps.map(i=>[i,mask(map.get(i)),map.get(i)]),table={e,rows,dense:digits.join("")};
  function tableQ(h){return remap(map.get(or.rep[idx(h)]),idx(h))}
  function lookup(h){return +table.dense[idx(h)]}
  function canonicalLookup(h){
   const c=canonical(decode(h)),i=idx(c.history.map(([q,k])=>q*M+k)),v=map.get(i);assert(v,"canonical key");
   const ma=mask(v);for(let q=0;q<Q;q++)if(ma&(1<<c.tr.qm[q]))return q;throw Error("mask")
  }
  function policy(m,p,h,left,arm,ord=order){
   if(left===0)return .5+T*U(p)/4;
   let q;
   if(arm==="T"||(arm==="B2"&&h.length>0))q=lookup(h);
   else if(arm==="R"||(arm==="VR"&&left===1))q=choose(mask(scores(m,p,"R",work())));
   else q=pick(variance(m,p,work()),ord);
   let v=0;for(let k=0;k<M;k++){const u=update(m,p,q,k);v+=u.z*policy(m,u.p,add(h,q,k),left-1,arm,ord)}
   return v;
  }
  const p=prior(m),vals={O:max(map.get(0))};for(const arm of ["T","V","VR","B2","R"])vals[arm]=policy(m,p,[],3,arm);
  assert(Math.abs(vals.O-vals.T)<3e-12,"compiled exact policy");assert(vals.O>=vals.B2-3e-12&&vals.B2>=vals.VR-3e-12&&vals.VR>=vals.V-3e-12,"policy bounds");
  const raw=new Float64Array(Q);bell(m,p,3,W(),raw);for(let q=0;q<Q;q++){assert(close(.5+T*raw[q]/4,map.get(0)[q],1e-10),"prior uncached");checks.prior++}
  const first=pick(variance(m,p,work()),order),dist=[];
  for(let k=0;k<M;k++){const u=update(m,p,first,k),h=[first*M+k],B2=max(tableQ(h)),VR=policy(m,u.p,h,2,"VR"),V=policy(m,u.p,h,2,"V");dist.push({k,prob:u.z,B2,VR,V,gain:B2-VR});assert(lookup(h)===canonicalLookup(h),"canonical lookup");checks.canonicalAudit++}
  assert(close(dist.reduce((s,x)=>s+x.prob,0),1,1e-12),"predictive normalization");checks.probability++;
  const weighted=dist.reduce((s,x)=>s+x.prob*x.gain,0);assert(close(weighted,vals.B2-vals.VR,1e-10),"conditional law");
  for(let j=0;j<8;j++){
   const seed=180001+j,rr=rng(seed),h=[Math.floor(rr()*A),Math.floor(rr()*A)].sort((a,b)=>a-b),pp=post(m,decode(h)),v=tableQ(h);
   for(let q=0;q<Q;q++){let z=0;for(let k=0;k<M;k++){const u=update(m,pp,q,k);z+=u.z*(.5+T*U(u.p)/4)}assert(close(z,v[q],1e-10),"direct normalized h1");checks.canonicalAudit++}
   assert(lookup(h)===canonicalLookup(h),"canonical pair lookup");checks.canonicalAudit++;
   const h1=[h[0]],p1=post(m,decode(h1)),a=new Float64Array(Q);bell(m,p1,2,W(),a);
   for(let q=0;q<Q;q++){assert(close(.5+T*a[q]/4,tableQ(h1)[q],1e-10),"uncached h2");checks.canonicalAudit++}
  }
  summ.push({e,values:vals,first,distribution:dist,weightedGain:weighted,counters,refCost,denseBytes:total,canonicalActionBytes:4*rows.length,canonicalQBytes:84*rows.length,jsonBytes:JSON.stringify(table).length});
  tables.push(table);
 }
 return{tables,summary:{orbit:{histories:total,byDepth:or.byDepth,visits:or.visits,representatives:or.reps.length},noise:summ,mean:Object.fromEntries(Object.keys(summ[0].values).map(k=>[k,mean(summ.map(x=>x.values[k]))])),checks}};
}
function cohort(co,compiled){
 const start=co==="dev"?181001:182001,rows=[];
 for(let i=0;i<64;i++){
  const seed=start+i,rr=rng(seed),cell=Math.floor(rr()*4),signs=[rr()<.5?1:-1,rr()<.5?1:-1],e=eps[Math.floor(rr()*3)],m=setup(e),env=world(m,seed,cell,signs,e,rr),p=prior(m),first=pick(variance(m,p,work()),order),k=env.count(0,first);assert(k===env.independent(0,first),"count");
  const u=update(m,p,first,k),h=[first*M+k],tab=compiled.tables[eps.indexOf(e)],map=new Map(tab.rows.map(x=>[x[0],x[2]])),v=remap(map.get(or.rep[idx(h)]),idx(h));
  function tail(ord,hybrid){const q=pick(variance(m,u.p,work()),ord);let val=0;for(let c=0;c<M;c++){const z=update(m,u.p,q,c);let v2;if(hybrid)v2=.5+T*one(m,z.p,W())/4;else {const q2=pick(variance(m,z.p,work()),ord);v2=0;for(let c2=0;c2<M;c2++){const z2=update(m,z.p,q2,c2);v2+=z2.z*(.5+T*U(z2.p)/4)}}val+=z.z*v2}return val}
  const B2=max(v),VR=tail(order,true),V=tail(order,false),VR1=tail(shuffle(order,rng(seed+1000000)),true),VR2=tail(shuffle(order,rng(seed+2000000)),true);
  const q=+tab.dense[idx(h)];let Tv=0;for(let c=0;c<M;c++){const z=update(m,u.p,q,c),h2=add(h,q,c),q2=+tab.dense[idx(h2)];let val=0;for(let c2=0;c2<M;c2++){const z2=update(m,z.p,q2,c2);val+=z2.z*(.5+T*U(z2.p)/4)}Tv+=z.z*val}
  assert(Math.abs(Tv-B2)<3e-12&&B2>=VR-3e-12,"conditional table");
  rows.push({seed,e,cell,signs,first,count:k,p:Array.from(u.p),values:{B2,VR,V,T:Tv,VR1,VR2},qValues:v});
 }
 return rows;
}
function summarize(compiled,dev,cal){
 const stats=a=>({mean:mean(a),min:Math.min(...a),max:Math.max(...a),wins:a.filter(x=>x>1e-12).length,ties:a.filter(x=>Math.abs(x)<=1e-12).length,losses:a.filter(x=>x< -1e-12).length});
 const contrasts=[["B2","VR"],["B2","V"],["VR","V"],["T","B2"]],summ=rows=>({values:Object.fromEntries(Object.keys(rows[0].values).map(k=>[k,mean(rows.map(x=>x.values[k]))])),effects:Object.fromEntries(contrasts.map(([a,b])=>[a+"-"+b,stats(rows.map(x=>x.values[a]-x.values[b]))])),strata:eps.map(e=>{const x=rows.filter(r=>r.e===e);return {e,n:x.length,primary:stats(x.map(y=>y.values.B2-y.values.VR))}})});
 const sh=x=>["VR1","VR2"].map(k=>x.values[k]-x.values.VR),ext=Math.max(...cal.flatMap(x=>sh(x).map(Math.abs))),den=1e9,frac=x=>`${Math.round(x*den)}/${den}`;
 const pilot={schema_version:1,experiment_id:"SW-ROTATE-18-compiled",independent_unit:"procedural common first-observation family; independence unaudited",alpha:"0.05",scientific_min_effect:"0.08",target_effect:"0.15",measurement_resolution:"1/1000000000",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:4,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:false,external_sham_floor:`${Math.ceil(ext*den)}/${den}`,external_sham_source:"64 separate calibration families; maximum absolute conditional VR tie-order effect, rounded upward; independence unaudited",pilot:dev.map(x=>({unit_id:String(x.seed),paired_effect:frac(x.values.B2-x.values.VR),sham_effects:sh(x).map(frac)}))};
 return {summary:{structural:compiled.summary,dev:summ(dev),cal:summ(cal),external:ext},pilot};
}
function run(){const compiled=compile(),dev=cohort("dev",compiled),cal=cohort("cal",compiled),s=summarize(compiled,dev,cal);return{compiled,dev,cal,...s}}
return{run};

}
if(require.main===module)process.stdout.write(JSON.stringify(library().run())+"\n");
module.exports=library;
