"use strict";
function library(){
const assert=(x,m)=>{if(!x)throw Error(m)},mean=x=>x.reduce((a,b)=>a+b,0)/x.length,T=.75,N=16,steps=16,bs=[4,8,16],eps=[0,1/16,1/8],arms=["V","V1","V2","R","H","F","P","L","P1","P2"],sgA=[1,1,-1,-1],sgB=[1,-1,1,-1];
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
function fixed(m,b,t){if(t<b)return t%m.G;const j=(t-b)%(2*m.cells),g=j%m.G,k=Math.floor(j/m.G/2),side=Math.floor(j/m.G)%2;return m.G+2*(g*m.K+k)+side}
function runFamily(G,K,d,seed,policyList,fitChoice,audit=false){
 const rr=rng(seed),cell=Math.floor(rr()*G*K),signs=[rr()<.5?1:-1,rr()<.5?1:-1],e=eps[Math.floor(rr()*eps.length)],m=make(G,K,d,e),env=world(m,seed,cell,signs,e,rr),Q=m.queries.length,order=m.queries.map((_,i)=>i),data={seed,cell,signs,e,arms:{}},checks={counts:0,posterior:0,variance:0,reward:0};
 for(const arm of policyList){
  let p=prior(m),trace=[],prefix=[],w=work(),ord=arm==="V1"||arm==="V2"?shuffle(order,rng(seed+(arm==="V1"?1000000:2000000))):order;
  for(let t=0;t<steps;t++){
   let q,pl=null;if(arm==="F"||arm.startsWith("F:"))q=fixed(m,arm==="F"?fitChoice:+arm.slice(2),t);
   else if(arm==="R")q=pick(scores(m,p,"R",w),order);
   else if(["P","L","P1","P2"].includes(arm)){pl=plan(m,p,steps-t,seed,t,arm,w);q=pl.q}
   else {const v=variance(m,p,w),allowed=arm==="H"?(t<Math.min(G,8)?order.slice(0,G):order.slice(G)):ord;q=pick(v,allowed)}
   if(audit){const v=variance(m,p,work()),vref=scores(m,p,"V",work());for(let j=0;j<Q;j++){assert(close(v[j],vref[j],1e-12),"variance parity");checks.variance++}const direct=order.map(q2=>{let z=0;for(let j=0;j<=N;j++){const u=update(m,p,q2,j);z+=u.z*decision(m,u.p).value}return z}),fast=scores(m,p,"R",work());for(let j=0;j<Q;j++){assert(close(direct[j],fast[j],1e-11),"one step reward");checks.reward++}}
   const count=env.count(t,q);assert(Number.isInteger(count)&&count>=0&&count<=N,"count");if(audit){assert(count===env.independent(t,q),"direct count");checks.counts++}
   p=update(m,p,q,count,w).p;trace.push(pl?[q,count,pl.horizon,pl.candidates,pl.estimates]:[q,count]);
   if(bs.includes(t+1)){const a=decision(m,p),z=a.cell===cell?a.signs[0]*signs[0]+a.signs[1]*signs[1]:0,reward=.5+T*z/4,exact=Number(a.cell===cell&&z===2);
    if(audit){const direct=prior(m);for(const [qid,c] of trace){const qq=m.queries[qid];for(let h=0;h<m.H;h++)direct[h]*=qq.l[qq.affected.includes(h>>2)?qq.signs[h&3]>0?1:2:0][c]}const den=direct.reduce((a,b)=>a+b,0);for(let h=0;h<m.H;h++){assert(close(p[h],direct[h]/den,1e-11),"direct posterior");checks.posterior++}}
    prefix.push({b:t+1,cell:a.cell,signs:a.signs,reward,exact,value:a.value,bridgeQueries:trace.filter(x=>x[0]<G).length,uniqueQueries:new Set(trace.map(x=>x[0])).size,work:{...w}});
   }
  }
  data.arms[arm]={trace,prefix};
 }
 if(audit)data.checks=checks;
 return data;
}
const configs={small:[4,8,26,151001,152001,155001],large:[8,12,48,153001,154001,156001]};
function fit(label){
 const [G,K,d,,,start]=configs[label],options=[0,Math.floor(G/2),G,2*G],a=options.map(b=>"F:"+b),rows=Array.from({length:32},(_,i)=>runFamily(G,K,d,start+i,a,0)),scores=options.map(b=>({b,reward:mean(rows.map(x=>x.arms["F:"+b].prefix[2].reward))}));
 let choice=scores[0];for(const x of scores)if(x.reward>choice.reward)choice=x;
 return{label,choice:choice.b,scores,rows};
}
function shard(label,co,startIndex,count,choice){const [G,K,d,devStart,calStart]=configs[label],start=co==="dev"?devStart:calStart;return Array.from({length:count},(_,i)=>runFamily(G,K,d,start+startIndex+i,arms,choice))}
function audit(){
 const results=[];
 for(const e of eps){const m=make(2,2,12,e),p=prior(m),order=m.queries.map((_,i)=>i),w=work(),v=variance(m,p,w),v0=pick(v,order),one=scores(m,p,"R",w);
  let nodes=0,leaves=0;
  function opt1(pp){leaves+=order.length*(N+1);return Math.max(...scores(m,pp,"R",work()))}
  function two(pp){let best=-1;for(const q of order){let s=0;for(let k=0;k<=N;k++){const u=update(m,pp,q,k);nodes++;s+=u.z*opt1(u.p)}best=Math.max(best,s)}return best}
  const twoFirst=order.map(q=>{let s=0;for(let k=0;k<=N;k++){const u=update(m,p,q,k);nodes++;s+=u.z*opt1(u.p)}return s});
  for(const q of order){assert(close(one[q],one[q<m.G?0:m.G],1e-11),"one symmetry");assert(close(twoFirst[q],twoFirst[q<m.G?0:m.G],1e-11),"two symmetry")}
  const reps=[0,m.G],three=reps.map(q=>{let s=0;for(let k=0;k<=N;k++){const u=update(m,p,q,k);nodes++;s+=u.z*two(u.p)}return s});
  function valueV(pp,h){if(!h)return decision(m,pp).value;const q=pick(variance(m,pp,work()),order);let s=0;for(let k=0;k<=N;k++){const u=update(m,pp,q,k);s+=u.z*valueV(u.p,h-1)}return s}
  const optimal=Math.max(...three),vv=valueV(p,3),vRegret=optimal-three[v0<m.G?0:1];assert(vv<=optimal+1e-10&&optimal<=.875+1e-10,"horizon value");
  const plans=Array.from({length:8},(_,i)=>{const planResult=plan(m,p,3,150001+i,0,"L",work());return{seed:150001+i,...planResult,firstRegret:optimal-three[planResult.q<m.G?0:1]}});
  results.push({e,optimal1:Math.max(...one),optimal2:Math.max(...twoFirst),optimal3:optimal,threeBridge:three[0],threeSupport:three[1],variance3:vv,varianceFirst:v0,varianceFirstRegret:vRegret,plans,nodes,terminalOutcomeTerms:leaves});
 }
 const rows=Array.from({length:8},(_,i)=>runFamily(2,2,12,150001+i,arms,2,true));
 return {results,rows};
}
const get=(x,a,b,k="reward")=>x.arms[a].prefix[bs.indexOf(b)][k],contr=(x,a,b,n)=>get(x,a,n)-get(x,b,n);
function summarize(dev,cal,fitChoices,auditReceipt){function summ(rows){return bs.map(b=>({b,arms:Object.fromEntries(arms.map(a=>[a,{reward:mean(rows.map(x=>get(x,a,b))),exact:mean(rows.map(x=>get(x,a,b,"exact"))),value:mean(rows.map(x=>get(x,a,b,"value"))),bridge:mean(rows.map(x=>get(x,a,b,"bridgeQueries"))),unique:mean(rows.map(x=>get(x,a,b,"uniqueQueries"))),work:Object.fromEntries(Object.keys(work()).map(k=>[k,mean(rows.map(x=>get(x,a,b,"work")[k]))]))}]))}))}
 const specs=[["large",16,"P","V"],["large",16,"P","L"],["large",16,"P","F"],["large",16,"P","H"],["large",16,"P","R"],["large",8,"P","V"],["small",16,"P","V"],["small",8,"P","V"]];
 const effects=Object.fromEntries(specs.map(([s,n,a,b])=>{const v=dev[s].map(x=>contr(x,a,b,n));return [`${s}/${n} ${a}-${b}`,{mean:mean(v),wins:v.filter(x=>x>0).length,ties:v.filter(x=>x===0).length,losses:v.filter(x=>x<0).length}]}));
 const sh=x=>["V1","V2"].map(a=>contr(x,a,"V",16)),external=Math.max(...cal.large.flatMap(x=>sh(x).map(Math.abs))),frac=x=>`${Math.round(x*16)}/16`;
 const pilot={schema_version:1,experiment_id:"SW-ROTATE-15",independent_unit:"procedural active-sampling parity family; generator independence unaudited",alpha:"0.05",scientific_min_effect:"0.08",target_effect:"0.15",measurement_resolution:"1/16",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:8,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:false,external_sham_floor:frac(external),external_sham_source:"64 separate large calibration roots, maximum absolute V acquisition tie-order effect; independence unaudited",pilot:dev.large.map(x=>({unit_id:String(x.seed),paired_effect:frac(contr(x,"P","V",16)),sham_effects:sh(x).map(frac)}))};
 return{summary:{dev:Object.fromEntries(Object.entries(dev).map(([s,r])=>[s,summ(r)])),cal:Object.fromEntries(Object.entries(cal).map(([s,r])=>[s,summ(r)])),effects,external,fitChoices,audit:auditReceipt.results,auditChecks:auditReceipt.rows.map(x=>x.checks)},pilot};
}
return {fit,shard,audit,summarize,configs,arms};

}
if(require.main===module){const [mode,label,co,start,count,choice]=process.argv.slice(2),lib=library();let data;if(mode==="fit")data=lib.fit(label);else if(mode==="shard")data=lib.shard(label,co,+start,+count,+choice);else if(mode==="audit")data=lib.audit();else throw Error("mode");process.stdout.write(JSON.stringify(data)+"\n");}
module.exports=library;
