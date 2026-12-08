"use strict";
function library(){
const assert=(x,m)=>{if(!x)throw Error(m)},mean=x=>x.reduce((a,b)=>a+b,0)/x.length,T=.75,N=16,steps=6,bs=[3,4,5,6],eps=[0,1/16,1/8],arms=["V","V1","V2","VR","B2","B3"],sgA=[1,1,-1,-1],sgB=[1,-1,1,-1];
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
function label(m,p,h,history){
 const w=W(),raw=new Float64Array(10);bell(m,p,h,w,raw);
 const values=Array.from(raw,v=>.5+T*v/4),q=pick(values,order),v=pick(variance(m,p,work()),order),r=pick(scores(m,p,"R",work()),order);
 assert(values.every(x=>Number.isFinite(x)&&x>=.5-1e-12&&x<=.875+1e-12),"Bellman range");
 return {h,history:history.map(x=>x.slice()),p:Array.from(p),values,q,v,r,regretV:Math.max(...values)-values[v],regretR:Math.max(...values)-values[r],work:w};
}
function vtail(m,p,h){
 if(h===0)return decision(m,p).value;
 const q=pick(variance(m,p,work()),order);let value=0;for(let k=0;k<=N;k++){const u=update(m,p,q,k);value+=u.z*vtail(m,u.p,h-1)}return value;
}
function decomposition(m,p,L,seed){
 const est=plan(m,p,3,seed,3,"L",work()),cand=est.candidates,exact=cand.map(q=>{let s=0;for(let k=0;k<=N;k++){const u=update(m,p,q,k);s+=u.z*vtail(m,u.p,2)}return s});
 const b=pick(exact,cand.map((_,i)=>i)),qExact=exact[b]>exact[0]+.01?cand[b]:cand[0],opt=Math.max(...L.values),beam=Math.max(...cand.map(q=>L.values[q]));
 const restrict=opt-beam,continuation=beam-L.values[qExact],sampling=L.values[qExact]-L.values[est.q],regret=opt-L.values[est.q];
 assert(close(restrict+continuation+sampling,regret,1e-11),"decomposition");
 return {cand,exact,estimates:est.estimates,qExact,qSample:est.q,restrict,continuation,sampling,regret,meanAbsError:mean(exact.map((x,i)=>Math.abs(x-est.estimates[i]))),maxAbsError:Math.max(...exact.map((x,i)=>Math.abs(x-est.estimates[i])))};
}
function runFamily(seed){
 const rr=rng(seed),cell=Math.floor(rr()*4),signs=[rr()<.5?1:-1,rr()<.5?1:-1],e=eps[Math.floor(rr()*3)],m=setup(e),env=world(m,seed,cell,signs,e,rr);
 const row={seed,cell,signs,e,arms:{},labels:[],decomposition:null},cache=new Map();
 function getLabel(p,h,history,origin){const key=JSON.stringify(history);let L=cache.get(key);if(!L){L=label(m,p,h,history);L.origin=origin;cache.set(key,L);row.labels.push(L)}else assert(L.h===h&&L.p.every((x,i)=>close(x,p[i],1e-12)),"label reuse");return L}
 for(const arm of arms){
  let p=prior(m),trace=[],w=W(),ord=arm==="V1"||arm==="V2"?shuffle(order,rng(seed+(arm==="V1"?1000000:2000000))):order;
  for(let t=0;t<steps;t++){
   const h=steps-t;let q=pick(variance(m,p,work()),ord),L=null;
   if(arm==="V"&&h<=3){L=getLabel(p,h,trace,"V");if(h===3)row.decomposition=decomposition(m,p,L,seed)}
   const cap=arm==="VR"?1:arm==="B2"?2:arm==="B3"?3:0;
   if(h<=cap){L=getLabel(p,h,trace,arm);q=L.q;plus(w,L.work)}
   const count=env.count(t,q);assert(count===env.independent(t,q),"count");p=update(m,p,q,count).p;trace.push([q,count]);
  }
  const a=decision(m,p),z=a.cell===cell?a.signs[0]*signs[0]+a.signs[1]*signs[1]:0;
  row.arms[arm]={trace,p:Array.from(p),cell:a.cell,signs:a.signs,value:a.value,reward:.5+T*z/4,exact:Number(a.cell===cell&&z===2),work:w};
 }
 // First three rounds share V path for VR/B2/B3.
 for(const a of ["VR","B2","B3"])assert(JSON.stringify(row.arms.V.trace.slice(0,3))===JSON.stringify(row.arms[a].trace.slice(0,3)),"common prefix");
 return row;
}
function audit(){
 const results=[],checks={prior:0,one:0,two:0,posterior:0,counts:0,normalized:0};
 const expected=[.769253630027299,.6899921719651075,.6025305085555263];
 for(let i=0;i<3;i++){const m=setup(eps[i]),L=label(m,prior(m),3,[]);const v=Math.max(...L.values);assert(close(v,expected[i],1e-10),"prior exact h3");checks.prior++;results.push({e:eps[i],value:v,values:L.values,work:L.work})}
 const rows=[];
 for(let j=0;j<8;j++){
  const row=runFamily(160001+j),m=setup(row.e),L=row.labels.find(x=>x.origin==="V"&&x.h===2),p=Float64Array.from(L.p);
  const r1=scores(m,p,"R",work()),l1=label(m,p,1,L.history);
  for(let q=0;q<10;q++){
   assert(close(r1[q],l1.values[q],1e-11),"normalized h1");checks.one++;
   let v=0;for(let k=0;k<=N;k++){const u=update(m,p,q,k);let best=0;for(let q2=0;q2<10;q2++){let a=0;for(let k2=0;k2<=N;k2++){const v2=update(m,u.p,q2,k2);a+=v2.z*decision(m,v2.p).value;checks.normalized++}best=Math.max(best,a)}v+=u.z*best}
   assert(close(v,L.values[q],1e-11),"normalized h2");checks.two++;
  }
  for(const a of arms){const z=row.arms[a],w=prior(m);for(const [qid,c] of z.trace)for(let h=0;h<H;h++)w[h]*=m.L[qid][c][h];const den=w.reduce((s,x)=>s+x,0);for(let h=0;h<H;h++){assert(close(w[h]/den,z.p[h],1e-11),"full likelihood posterior");checks.posterior++}checks.counts+=z.trace.length}
  rows.push(row);
 }
 return{results,checks,rows};
}
function shard(co,start,n){const offset=co==="dev"?161001:162001;return Array.from({length:n},(_,i)=>runFamily(offset+start+i))}
function summarize(dev,cal,audit){
 const summar=rows=>({arms:Object.fromEntries(arms.map(a=>[a,{reward:mean(rows.map(x=>x.arms[a].reward)),exact:mean(rows.map(x=>x.arms[a].exact)),value:mean(rows.map(x=>x.arms[a].value)),work:Object.fromEntries(Object.keys(W()).map(k=>[k,mean(rows.map(x=>x.arms[a].work[k]))]))}])),labels:rows.reduce((s,x)=>s+x.labels.length,0),reachable:[3,2,1].map(h=>{const l=rows.map(x=>x.labels.find(y=>y.h===h&&y.origin==="V"));return{h,n:l.length,meanV:mean(l.map(x=>x.regretV)),meanR:mean(l.map(x=>x.regretR)),vPositive:l.filter(x=>x.regretV>1e-12).length,rPositive:l.filter(x=>x.regretR>1e-12).length,vMax:Math.max(...l.map(x=>x.regretV)),rMax:Math.max(...l.map(x=>x.regretR))}}),decomposition:Object.fromEntries(["restrict","continuation","sampling","regret","meanAbsError","maxAbsError"].map(k=>[k,mean(rows.map(x=>x.decomposition[k]))])),sampleChoiceDiff:rows.filter(x=>x.decomposition.qSample!==x.decomposition.qExact).length,strata:eps.map(e=>{const a=rows.filter(x=>x.e===e);return{e,n:a.length,reward:Object.fromEntries(arms.map(k=>[k,mean(a.map(x=>x.arms[k].reward))])),regretV3:mean(a.map(x=>x.labels.find(y=>y.h===3&&y.origin==="V").regretV))}})});
 const contrast=(x,a,b)=>x.arms[a].reward-x.arms[b].reward,stats=v=>({mean:mean(v),wins:v.filter(x=>x>1e-12).length,ties:v.filter(x=>Math.abs(x)<=1e-12).length,losses:v.filter(x=>x< -1e-12).length});
 const effects=Object.fromEntries([["B3","VR"],["B2","VR"],["B3","B2"],["B3","V"],["VR","V"],["B2","V"]].map(([a,b])=>[a+"-"+b,stats(dev.map(x=>contrast(x,a,b)))]));
 for(const h of [3,2])effects["V regret h"+h]=stats(dev.map(x=>x.labels.find(y=>y.h===h&&y.origin==="V").regretV));
 const sh=x=>["V1","V2"].map(a=>contrast(x,a,"V")),external=Math.max(...cal.flatMap(x=>sh(x).map(Math.abs))),frac=x=>`${Math.round(x*16)}/16`;
 const pilot={schema_version:1,experiment_id:"SW-ROTATE-16",independent_unit:"procedural active-sampling parity family; generator independence unaudited",alpha:"0.05",scientific_min_effect:"0.08",target_effect:"0.15",measurement_resolution:"1/16",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:8,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:false,external_sham_floor:frac(external),external_sham_source:"64 separate calibration roots, maximum absolute V acquisition tie-order effect; proxy for VR variation; independence unaudited",pilot:dev.map(x=>({unit_id:String(x.seed),paired_effect:frac(contrast(x,"B3","VR")),sham_effects:sh(x).map(frac)}))};
 return{summary:{dev:summar(dev),cal:summar(cal),effects,external,audit:{results:audit.results,checks:audit.checks}},pilot};
}
return {shard,audit,summarize};

}
if(require.main===module){const [mode,co,start,n]=process.argv.slice(2),lib=library();let out;if(mode==="shard")out=lib.shard(co,+start,+n);else if(mode==="audit")out=lib.audit();else throw Error("mode");process.stdout.write(JSON.stringify(out)+"\n");}
module.exports=library;
