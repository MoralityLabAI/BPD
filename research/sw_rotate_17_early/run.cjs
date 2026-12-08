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
function cacheWork(){return {requests:0,canonicalHits:0,canonicalMisses:0,transformProbes:0,pairHits:0,pairMisses:0,terminalCountTerms:0,logicalTerminalCountTerms:0,likelihoodProducts:0}}
function cachedSolve(m,p){
 const w=W(),memory=new Float64Array(A*A).fill(NaN),values=new Float64Array(Q),pp=new Float64Array(H);
 let hits=0,misses=0,products=0;
 for(let q=0;q<Q;q++){
  let total=0;
  for(let k=0;k<M;k++){
   const a=q*M+k;let best=0;
   for(let q2=0;q2<Q;q2++){
    let sum=0;
    for(let k2=0;k2<M;k2++){
     const b=q2*M+k2,lo=Math.min(a,b),hi=Math.max(a,b),idx=lo*A+hi;
     let z=memory[idx];
     if(Number.isNaN(z)){
      const l1=m.L[Math.floor(lo/M)][lo%M],l2=m.L[Math.floor(hi/M)][hi%M];
      for(let i=0;i<H;i++)pp[i]=(p[i]*l1[i])*l2[i];
      z=one(m,pp,w);memory[idx]=z;misses++;products+=2*H;
     }else hits++;
     sum+=z;
    }
    best=Math.max(best,sum);
   }
   total+=best;
  }
  values[q]=.5+T*total/4;
 }
 assert(hits+misses===A*A&&misses===A*(A+1)/2,"pair cache cardinality");
 return {values:Array.from(values),hits,misses,terminalCountTerms:w.h1CountTerms,products};
}
function engine(){
 const maps=eps.map(()=>new Map()),work=cacheWork(),models=eps.map(setup);
 function get(m,p,history){
  const {key,history:hist,tr}=canonical(history),ix=eps.indexOf(m.e),map=maps[ix];
  work.requests++;work.transformProbes+=transforms.length;work.logicalTerminalCountTerms+=A*A*A;
  const pc=post(m,hist);let err=0;
  for(let i=0;i<H;i++)err=Math.max(err,Math.abs(p[i]-pc[tr.hm[i]]));
  assert(err<1e-12,"canonical posterior");
  assert(close(U(p),U(pc),1e-12),"utility equivariance");
  if(!map.has(key)){
   const v=cachedSolve(m,pc);map.set(key,v.values);work.canonicalMisses++;
   work.pairHits+=v.hits;work.pairMisses+=v.misses;work.terminalCountTerms+=v.terminalCountTerms;work.likelihoodProducts+=v.products;
  }else work.canonicalHits++;
  return {key,values:Array.from(tr.qm,q=>map.get(key)[q]),posteriorError:err};
 }
 return {get,models,work,maps};
}
function vchoice(m,p,ord){return pick(variance(m,p,work()),ord)}
function rchoice(m,p){return pick(scores(m,p,"R",work()),order)}
function fixedPolicy(m,p,h,ord,hybrid){
 if(h===1&&hybrid)return .5+T*one(m,p,W())/4;
 if(h===0)return .5+T*U(p)/4;
 const q=vchoice(m,p,ord);return firstThen(m,p,q,h-1,ord,hybrid);
}
function firstThen(m,p,q,left,ord,hybrid){
 let z=0;for(let k=0;k<M;k++){const u=update(m,p,q,k);z+=u.z*fixedPolicy(m,u.p,left,ord,hybrid)}return z;
}
function row(seed,eng){
 const rr=rng(seed),cell=Math.floor(rr()*4),signs=[rr()<.5?1:-1,rr()<.5?1:-1],e=eps[Math.floor(rr()*3)],m=eng.models[eps.indexOf(e)],env=world(m,seed,cell,signs,e,rr),out={seed,e,cell,signs,states:[]};
 const ord1=shuffle(order,rng(seed+1000000)),ord2=shuffle(order,rng(seed+2000000));let p=prior(m),history=[];
 for(let t=0;t<=2;t++){
  const label=eng.get(m,p,history),qs=label.values,b=pick(qs,order),v=vchoice(m,p,order),r=rchoice(m,p),opt=Math.max(...qs);
  const V=fixedPolicy(m,p,3,order,false),VR=fixedPolicy(m,p,3,order,true),VR1=fixedPolicy(m,p,3,ord1,true),VR2=fixedPolicy(m,p,3,ord2,true),B2=qs[v],B3=qs[b],E=firstThen(m,p,b,2,order,true);
  assert(B3>=B2-1e-11&&B2>=VR-1e-11&&VR>=V-1e-11&&B3>=E-1e-11&&B3>=VR1-1e-11&&B3>=VR2-1e-11,"policy bounds");
  out.states.push({t,history:history.map(x=>x.slice()),p:Array.from(p),key:label.key,posteriorError:label.posteriorError,qValues:qs,teacher:b,variance:v,immediate:r,opt,regretV:opt-qs[v],regretR:opt-qs[r],policies:{V,VR,B2,B3,E,VR1,VR2}});
  if(t<2){const count=env.count(t,v);assert(count===env.independent(t,v),"physical count");history.push([v,count]);p=update(m,p,v,count).p}
 }
 return out;
}
function audit(){
 const eng=engine(),checks={likelihood:0,utility:0,actionValues:0,prior:0,permutations:transforms.length,maxActionError:0,maxPosteriorError:0},rows=[];
 for(const m of eng.models)for(const s of transforms)for(let q=0;q<Q;q++)for(let k=0;k<M;k++)for(let h=0;h<H;h++){
  const a=m.L[q][k][h],b=m.L[s.qm[q]][s.flip[q]?N-k:k][s.hm[h]];assert(close(a,b,1e-14),"likelihood equivariance");checks.likelihood++;
 }
 const priors=[.769253630027299,.6899921719651075,.6025305085555264];
 for(let i=0;i<3;i++){const m=eng.models[i],p=prior(m),a=eng.get(m,p,[]);assert(close(Math.max(...a.values),priors[i],1e-10),"SW16 prior");checks.prior++}
 for(let j=0;j<8;j++){
  const a=row(170001+j,eng),m=eng.models[eps.indexOf(a.e)];rows.push(a);
  for(const st of a.states){
   const p=Float64Array.from(st.p),raw=new Float64Array(Q);bell(m,p,3,W(),raw);
   const ref=Array.from(raw,x=>.5+T*x/4);
   for(let q=0;q<Q;q++){const e=Math.abs(ref[q]-st.qValues[q]);assert(e<1e-10,"uncached action");checks.maxActionError=Math.max(checks.maxActionError,e);checks.actionValues++}
   for(const s of transforms){const pp=new Float64Array(H);for(let h=0;h<H;h++)pp[s.hm[h]]=p[h];assert(close(U(p),U(pp),1e-12),"utility");checks.utility++}
   checks.maxPosteriorError=Math.max(checks.maxPosteriorError,st.posteriorError);
  }
 }
 return {checks,rows,work:eng.work};
}
function cohort(co){const eng=engine(),start=co==="dev"?171001:172001,rows=range(64).map(i=>row(start+i,eng));return {rows,work:eng.work}}
function summarize(dev,cal,audit){
 const summarizeRows=rows=>range(3).map(t=>{const states=rows.map(x=>x.states[t]),stat=a=>({mean:mean(a),max:Math.max(...a),min:Math.min(...a),positive:a.filter(x=>x>1e-12).length});return {t,n:states.length,policies:Object.fromEntries(arms.map(a=>[a,mean(states.map(x=>x.policies[a]))])),gains:Object.fromEntries(["B3","B2","E"].map(a=>[a,stat(states.map(x=>x.policies[a]-x.policies.VR))])),regretV:stat(states.map(x=>x.regretV)),regretR:stat(states.map(x=>x.regretR)),distinctKeys:new Set(rows.map(x=>x.e+"/"+x.states[t].key)).size,teacherDiff:states.filter(x=>x.teacher!==x.variance).length,noise:eps.map(e=>{const x=rows.filter(x=>x.e===e).map(x=>x.states[t]);return {e,n:x.length,meanGain:mean(x.map(y=>y.policies.B3-y.policies.VR))}})}});
 const contrasts=[[1,"B3","VR"],[0,"B3","VR"],[2,"B3","VR"],[1,"B2","VR"],[1,"E","VR"],[1,"VR","V"],[1,"B3","B2"],[1,"B3","V"]];
 const effects=Object.fromEntries(contrasts.map(([t,a,b])=>{const v=dev.rows.map(x=>x.states[t].policies[a]-x.states[t].policies[b]);return [t+":"+a+"-"+b,{mean:mean(v),wins:v.filter(x=>x>1e-12).length,ties:v.filter(x=>Math.abs(x)<=1e-12).length,losses:v.filter(x=>x< -1e-12).length}]}));
 const sham=x=>["VR1","VR2"].map(k=>x.states[1].policies[k]-x.states[1].policies.VR);
 const ext=Math.max(...cal.rows.flatMap(x=>sham(x).map(Math.abs))),den=1e9,frac=x=>`${Math.round(x*den)}/${den}`;
 const pilot={schema_version:1,experiment_id:"SW-ROTATE-17-early",independent_unit:"procedural early posterior family; generator independence unaudited",alpha:"0.05",scientific_min_effect:"0.08",target_effect:"0.15",measurement_resolution:"1/1000000000",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:8,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:false,external_sham_floor:`${Math.ceil(ext*den)}/${den}`,external_sham_source:"64 separate calibration families, maximum absolute conditional VR tie-order effect, rounded upward; independence unaudited",pilot:dev.rows.map(x=>({unit_id:String(x.seed),paired_effect:frac(x.states[1].policies.B3-x.states[1].policies.VR),sham_effects:sham(x).map(frac)}))};
 return {summary:{dev:summarizeRows(dev.rows),cal:summarizeRows(cal.rows),effects,external:ext,work:{dev:dev.work,cal:cal.work},audit:{checks:audit.checks,work:audit.work}},pilot};
}
return {cohort,audit,summarize};

}
if(require.main===module){const lib=library(),mode=process.argv[2];let a;if(mode==="audit")a=lib.audit();else if(mode==="dev"||mode==="cal")a=lib.cohort(mode);else throw Error("mode");process.stdout.write(JSON.stringify(a)+"\n");}
module.exports=library;
