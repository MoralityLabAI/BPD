"use strict";
function experiment(){
"use strict";
const assert=(x,m)=>{if(!x)throw Error(m)},mean=x=>x.reduce((a,b)=>a+b,0)/x.length,T=.75,N=16,steps=16,bs=[4,8,16],eps=[0,1/16,1/8],arms=["D","U","V","I","R","I1","I2","X"],sgA=[1,1,-1,-1],sgB=[1,-1,1,-1];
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
function work(){return{queryVisits:0,outcomeTerms:0,affectedHypotheses:0,unaffectedCellTests:0,updateHypotheses:0,updateAffected:0}}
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
function runFamily(G,K,d,seed,audit=false){
 const rr=rng(seed),cell=Math.floor(rr()*G*K),signs=[rr()<.5?1:-1,rr()<.5?1:-1],e=eps[Math.floor(rr()*eps.length)],m=make(G,K,d,e),env=world(m,seed,cell,signs,e,rr),Q=m.queries.length,order=Array.from({length:Q},(_,i)=>i),data={seed,cell,signs,e,arms:{}},checks={counts:0,posterior:0};
 for(const arm of arms){
  let p=prior(m),ap=p,trace=[],prefix=[],w=work(),ord=arm==="I1"||arm==="I2"?shuffle(order,rng(seed+(arm==="I1"?1000000:2000000))):order,ur=rng(seed+3000000);
  for(let t=0;t<steps;t++){
   let q;if(arm==="D")q=t%Q;else if(arm==="U")q=Math.floor(ur()*Q);else q=pick(scores(m,ap,arm==="X"||arm.startsWith("I")?"I":arm,w),ord);
   const actual=env.count(t,q),acq=arm==="X"&&q<G?env.count(t,-1):actual;
   assert(Number.isInteger(actual)&&actual>=0&&actual<=N,"count");
   if(audit){assert(actual===env.independent(t,q)&&acq===env.independent(t,arm==="X"&&q<G?-1:q),"direct count");checks.counts+=2}
   p=update(m,p,q,actual,w).p;ap=arm==="X"?update(m,ap,q,acq,w).p:p;
   trace.push([q,actual,acq]);
   if(bs.includes(t+1)){const a=decision(m,p),z=a.cell===cell?(a.signs[0]*signs[0]+a.signs[1]*signs[1]):0,reward=.5+T*z/4,exact=Number(a.cell===cell&&z===2);
    if(audit){const direct=prior(m);for(const [qid,c] of trace){const q=m.queries[qid];for(let h=0;h<m.H;h++){const cc=h>>2,i=h&3;direct[h]*=q.l[q.affected.includes(cc)?(q.signs[i]>0?1:2):0][c]}}const den=direct.reduce((a,b)=>a+b,0);for(let h=0;h<m.H;h++){assert(close(p[h],direct[h]/den,1e-11),"direct posterior");checks.posterior++}}
    prefix.push({b:t+1,cell:a.cell,signs:a.signs,reward,exact,value:a.value,bridgeQueries:trace.filter(x=>x[0]<G).length,uniqueQueries:new Set(trace.map(x=>x[0])).size,work:{...w}})
   }
  }
  data.arms[arm]={trace,prefix};
 }
 if(audit){
  const A=m.queries[G+2*cell].bits,B=m.queries[G+2*cell+1].bits,par=(x,bits)=>bits.reduce((v,i)=>v*((x>>>i)&1?-1:1),1),q=1-2*e;
  let norm=0;const moments=new Float64Array(Q);
  for(let x=0;x<2**d;x++){const u=par(x,A)*signs[0],v=par(x,B)*signs[1],prob=(1+T*q**4*(u+v)+T*T*q*q*u*v)/2**d;assert(prob>0,"positive law");norm+=prob;for(let j=0;j<Q;j++)moments[j]+=prob*par(x,m.queries[j].bits)}
  assert(close(norm,1),"law norm");for(let j=0;j<Q;j++){const qq=m.queries[j],expected=qq.affected.includes(cell)?m.mu[qq.type]*(j<G?signs[0]*signs[1]:signs[(j-G)%2]):0;assert(close(moments[j],expected),"Fourier law")}
  data.checks={...checks,moments:Q,states:2**d};
 }
 return data;
}
function horizon(){
 const results=[];
 for(const e of eps){const m=make(2,2,12,e),p=prior(m),order=m.queries.map((_,i)=>i),one= scores(m,p,"R",work()),ig=scores(m,p,"I",work()),r0=pick(one,order),i0=pick(ig,order);
  let nodes=0,leaves=0;const v=[],rv=[],iv=[];
  for(const q of order){let a=0,b=0,c=0;for(let k=0;k<=N;k++){const {p:pp,z}=update(m,p,q,k);nodes++;const next=order.map(q2=>{let sum=0;for(let j=0;j<=N;j++){const u=update(m,pp,q2,j);sum+=u.z*decision(m,u.p).value;leaves++}return sum});
    const r=pick(scores(m,pp,"R",work()),order),i=pick(scores(m,pp,"I",work()),order);assert(close(Math.max(...next),Math.max(...scores(m,pp,"R",work())),1e-11),"one-step R oracle");a+=z*Math.max(...next);b+=z*next[r];c+=z*next[i]}
   v.push(a);rv.push(b);iv.push(c)}
  const best=pick(v,order);assert(v[best]<=.875+1e-12&&v[best]>=rv[r0]-1e-12&&v[best]>=iv[i0]-1e-12,"horizon bound");results.push({epsilon:e,optimal:v[best],R:rv[r0],I:iv[i0],optimalFirst:best,Rfirst:r0,Ifirst:i0,nodes,leaves,values:v});
 }
 return results;
}
const audit=Array.from({length:8},(_,i)=>runFamily(2,2,12,140001+i,true)),dev={},cal={};
for(const [label,G,K,d,devStart,calStart] of [["small",4,8,26,141001,142001],["large",8,12,48,143001,144001]]){
 dev[label]=Array.from({length:64},(_,i)=>runFamily(G,K,d,devStart+i));cal[label]=Array.from({length:64},(_,i)=>runFamily(G,K,d,calStart+i))}
const get=(x,a,b,k="reward")=>x.arms[a].prefix[bs.indexOf(b)][k],contr=(x,a,b,n)=>get(x,a,n)-get(x,b,n);
function summary(rows){return bs.map(b=>({b,arms:Object.fromEntries(arms.map(a=>[a,{reward:mean(rows.map(x=>get(x,a,b))),exact:mean(rows.map(x=>get(x,a,b,"exact"))),bridge:mean(rows.map(x=>get(x,a,b,"bridgeQueries"))),unique:mean(rows.map(x=>get(x,a,b,"uniqueQueries"))),work:Object.fromEntries(Object.keys(work()).map(k=>[k,mean(rows.map(x=>get(x,a,b,"work")[k]))]))}]))}))}
const specs=[["large",16,"R","I"],["large",16,"I","V"],["large",16,"I","D"],["large",16,"I","U"],["large",16,"I","X"],["large",8,"R","I"],["small",16,"R","I"],["small",8,"R","I"]];
const effects=Object.fromEntries(specs.map(([s,n,a,b])=>{const v=dev[s].map(x=>contr(x,a,b,n));return [`${s}/${n} ${a}-${b}`,{mean:mean(v),wins:v.filter(x=>x>0).length,ties:v.filter(x=>x===0).length,losses:v.filter(x=>x<0).length}]}));
const sh=x=>["I1","I2"].map(a=>contr(x,a,"I",16)),external=Math.max(...cal.large.flatMap(x=>sh(x).map(Math.abs))),frac=x=>`${Math.round(x*16)}/16`;
const pilot={schema_version:1,experiment_id:"SW-ROTATE-14",independent_unit:"procedural active-sampling parity family; generator independence unaudited",alpha:"0.05",scientific_min_effect:"0.08",target_effect:"0.15",measurement_resolution:"1/16",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:8,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:false,external_sham_floor:frac(external),external_sham_source:"64 separate large calibration roots, maximum absolute I acquisition tie-order effect; independence unaudited",pilot:dev.large.map(x=>({unit_id:String(x.seed),paired_effect:frac(contr(x,"R","I",16)),sham_effects:sh(x).map(frac)}))};
return{summary:{dev:Object.fromEntries(Object.entries(dev).map(([s,r])=>[s,summary(r)])),cal:Object.fromEntries(Object.entries(cal).map(([s,r])=>[s,summary(r)])),effects,external,horizon:horizon(),audit:audit.map(x=>x.checks)},pilot,audit,dev,cal};
}
if(require.main===module)process.stdout.write(JSON.stringify(experiment())+'\n');
module.exports=experiment;
