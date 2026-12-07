// SW-ROTATE-12: deterministic noisy support discovery, Node.js stdlib.
function run(){
"use strict";
const N=12,X=1<<N,T=[.5,.875],budgets=[16,64,256],assert=(v,m)=>{if(!v)throw Error(m)},sum=a=>a.reduce((s,x)=>s+x,0),avg=a=>sum(a)/a.length;
const pc=new Uint8Array(X);for(let i=1;i<X;i++)pc[i]=pc[i>>1]+(i&1);
const masks=Array.from({length:X},(_,i)=>i).filter(i=>pc[i]===4),M=masks.length;
const pairs=[];for(let i=0;i<M;i++)for(let j=i+1;j<M;j++)if(!(masks[i]&masks[j]))pairs.push([i,j]);assert(M===495&&pairs.length===17325,"candidate roster");
const subs=masks.map(x=>{const r=[];for(let s=x;;s=(s-1)&x){r.push(s);if(!s)break}return r});
const chi=(a,x)=>1-2*(pc[a&x]&1);
function rng(s){return()=>{s=(s+0x6D2B79F5)|0;let t=Math.imul(s^(s>>>15),1|s);t^=t+Math.imul(t^(t>>>7),61|t);return((t^(t>>>14))>>>0)/4294967296}}
function shuffle(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
const pairIds=Array.from({length:pairs.length},(_,i)=>i),hids=Array.from({length:8},(_,i)=>i);
function family(seed){
 const r=rng(seed),pi=Math.floor(r()*pairs.length),[i,j]=pairs[pi],ab=[masks[i],masks[j]],sg=[r()<.5?1:-1,r()<.5?1:-1],theta=T[Math.floor(r()*2)],epsilon=[0,1/16,1/8][Math.floor(r()*3)],a=theta*(1-2*epsilon)**4;
 const samples=Array.from({length:256},()=>{let x=Math.floor(r()*X);for(let k=0;k<2;k++){const want=r()<(1+a*sg[k])/2?1:-1;if(chi(ab[k],x)!==want)x^=ab[k]&-ab[k]}return x});
 const orders=[1000000,2000000].map(off=>{const rr=rng(seed+off),pr=shuffle(pairIds,rr),hr=shuffle(hids,rr),pRanks=new Int32Array(pairs.length),hRanks=new Int32Array(8);pr.forEach((v,k)=>pRanks[v]=k);hr.forEach((v,k)=>hRanks[v]=k);return{pRanks,hRanks}});
 return{seed,pi,ab,sg,theta,epsilon,a,samples,orders};
}
function fwht(a){const b=Float64Array.from(a);for(let k=1;k<X;k*=2)for(let i=0;i<X;i+=2*k)for(let j=i;j<i+k;j++){const x=b[j],y=b[j+k];b[j]=x+y;b[j+k]=x-y}return b}
const close=(a,b,t=1e-12)=>Math.abs(a-b)<=t;
let checks={parityCounts:0,lowMoments:0,noiseFourier:0,plantedFourier:0,likelihood:0,subsetAudits:0,normalizers:0,positivity:0};
function structuralAudit(f){
 const law=Array.from({length:X},(_,x)=>(1+f.a*f.sg[0]*chi(f.ab[0],x))*(1+f.a*f.sg[1]*chi(f.ab[1],x))/X);
 const clean=Array.from({length:X},(_,x)=>(1+f.theta*f.sg[0]*chi(f.ab[0],x))*(1+f.theta*f.sg[1]*chi(f.ab[1],x))/X);
 assert(law.every(v=>v>=0)&&close(sum(law),1),"law normalization");checks.positivity++;
 const w=fwht(law),c=fwht(clean);
 for(let i=0;i<X;i++){
  const expected=i===0?1:i===f.ab[0]?f.a*f.sg[0]:i===f.ab[1]?f.a*f.sg[1]:i===(f.ab[0]^f.ab[1])?f.a*f.a*f.sg[0]*f.sg[1]:0;
  assert(close(w[i],expected),"Fourier support");if(expected!==0)checks.plantedFourier++;
  if(pc[i]>=1&&pc[i]<=3){assert(close(w[i],0)&&close(c[i],0),"low moment");checks.lowMoments++}
  assert(close(w[i],c[i]*(1-2*f.epsilon)**pc[i]),"noise channel");checks.noiseFourier++;
 }
}
function decode(f,n,audit){
 const hist=new Uint16Array(X);for(let i=0;i<n;i++)hist[f.samples[i]]++;
 const w=fwht(hist),counts=masks.map(a=>w[a]),lp=T.map(theta=>{const a=theta*(1-2*f.epsilon)**4;return counts.map(k=>{const np=(n+k)/2,nm=(n-k)/2;assert(Number.isInteger(np)&&Number.isInteger(nm),"integer parity count");return[np*Math.log1p(a)+nm*Math.log1p(-a),np*Math.log1p(-a)+nm*Math.log1p(a)]})});
 if(audit){for(let i=0;i<M;i++){assert(counts[i]===sum(f.samples.slice(0,n).map(x=>chi(masks[i],x))),"FWHT count");checks.parityCounts++}
 for(const pi of [...Array.from({length:8},(_,i)=>i),f.pi]){const [i,j]=pairs[pi];for(let h=0;h<8;h++){const th=h>>2,sa=(h&2)?1:0,sb=h&1,a=T[th]*(1-2*f.epsilon)**4;let v=0;for(let k=0;k<n;k++)v+=Math.log((1+a*(sa?-1:1)*chi(masks[i],f.samples[k]))*(1+a*(sb?-1:1)*chi(masks[j],f.samples[k])));assert(close(v,lp[th][i][sa]+lp[th][j][sb],1e-9),"factor likelihood");checks.likelihood++}}}
 const maxLog=Math.max(...lp.flat(2)),wgt=lp.map(row=>row.map(([p,m])=>(Math.exp(p-maxLog)+Math.exp(m-maxLog))/2)),signW=lp.map(row=>row.map(([p,m])=>(Math.exp(p-maxLog)-Math.exp(m-maxLog))/2));
 const d=wgt.map(()=>new Float64Array(M));let Z=0,entropyNumer=0,truePairMass=0;
 let bestMap=-Infinity,mapBest=[null,null,null],spectralBest=-Infinity,spec=0;
 for(let k=0;k<pairs.length;k++){
  const [i,j]=pairs[k];let pairW=0;
  for(let t=0;t<2;t++){const a=wgt[t][i],b=wgt[t][j],v=a*b;d[t][i]+=b;d[t][j]+=a;pairW+=v}
  Z+=pairW;if(pairW>0)entropyNumer+=pairW*Math.log(pairW);if(k===f.pi)truePairMass=pairW;
  const s=Math.abs(counts[i])+Math.abs(counts[j]);if(s>spectralBest){spectralBest=s;spec=k}
  for(let h=0;h<8;h++){const t=h>>2,v=lp[t][i][(h>>1)&1]+lp[t][j][h&1];
   if(v>bestMap+1e-10){bestMap=v;mapBest=[{k,h},{k,h},{k,h}]}else if(Math.abs(v-bestMap)<=1e-10){
     for(let m=1;m<3;m++){const z=mapBest[m],o=f.orders[m-1];if(o.pRanks[k]<o.pRanks[z.k]||(k===z.k&&o.hRanks[h]<o.hRanks[z.h]))mapBest[m]={k,h}}
   }
  }
 }
 assert(Z>0&&Number.isFinite(Z),"posterior normalizer");
 // A disjoint-subset identity and stable nonnegative subset zeta comparison.
 const alt=[],zeta=[];let maxRel=0,maxZeta=0,fallback=0;
 for(let t=0;t<2;t++){
  const upper=new Float64Array(X),z=new Float64Array(X);for(let i=0;i<M;i++){const v=wgt[t][i];z[masks[i]]=v;for(const s of subs[i])upper[s]+=v}
  for(let bit=1;bit<X;bit*=2)for(let x=0;x<X;x++)if(x&bit)z[x]+=z[x^bit];
  const a=new Float64Array(M),zz=new Float64Array(M);
  for(let i=0;i<M;i++){let s=0;for(const sub of subs[i])s+=(pc[sub]&1?-1:1)*upper[sub];a[i]=s;zz[i]=z[(X-1)^masks[i]];
    const rel=Math.abs(s-d[t][i])/Math.max(d[t][i],1e-300),rz=Math.abs(zz[i]-d[t][i])/Math.max(d[t][i],1e-300);
    maxRel=Math.max(maxRel,rel);maxZeta=Math.max(maxZeta,rz);if(rel>1e-9||s<0)fallback++;assert(rz<=1e-12,"nonnegative subset zeta");
    if(audit)checks.subsetAudits++;
  }alt.push(a);zeta.push(zz)
 }
 const Z2=sum(wgt.map((ws,t)=>sum(ws.map((v,i)=>v*zeta[t][i]))))/2;
 const Z3=sum(wgt.map((ws,t)=>sum(ws.map((v,i)=>v*alt[t][i]))))/2;
 assert(close(Z2/Z,1,1e-12),"subset normalizer");if(audit)checks.normalizers++;
 const incl=masks.map((_,i)=>sum(T.map((_,t)=>wgt[t][i]*d[t][i]))/Z);
 const moments=masks.map((_,i)=>sum(T.map((th,t)=>th*signW[t][i]*d[t][i]))/Z);
 const im=masks.map((_,i)=>sum(T.map((th,t)=>th*signW[t][i])));
 for(let i=0;i<M;i++){const zz=sum(T.map((_,t)=>wgt[t][i]*zeta[t][i]))/Z2,mz=sum(T.map((th,t)=>th*signW[t][i]*zeta[t][i]))/Z2;assert(close(zz,incl[i],1e-12)&&close(mz,moments[i],1e-12),"posterior zeta");if(audit)checks.subsetAudits++}
 assert(close(sum(incl),2,1e-10),"support mass");
 const jval=k=>Math.abs(moments[pairs[k][0]])+Math.abs(moments[pairs[k][1]]),ival=k=>Math.abs(im[pairs[k][0]])+Math.abs(im[pairs[k][1]]);
 function argmax(fn){let k=0,v=fn(0);for(let i=1;i<pairs.length;i++){const z=fn(i);if(z>v+1e-14){v=z;k=i}}return k}
 const sgn=x=>x<0?-1:1,action=(k,vals)=>{const ids=pairs[k];return {pair:k,masks:ids.map(i=>masks[i]),signs:ids.map(i=>sgn(vals[i]))}};
 const mapact=z=>({pair:z.k,masks:pairs[z.k].map(i=>masks[i]),signs:[(z.h&2)?-1:1,(z.h&1)?-1:1],theta:T[z.h>>2]});
 function reward(a){let matched=0,signed=0,sc=0;for(let k=0;k<2;k++){const i=f.ab.indexOf(a.masks[k]);if(i>=0){matched++;const z=f.sg[i]===a.signs[k]?1:-1;signed+=z;sc+=Number(z===1)}}return{...a,reward:.5+f.theta*signed/4,support:matched/2,signedOverlap:signed,signedFraction:sc/2,exact:Number(sc===2),pairExact:Number(matched===2)}}
 const J=reward(action(argmax(jval),moments)),I=reward(action(argmax(ival),im)),S=reward(action(spec,counts)),MAP=reward(mapact(mapBest[0])),MAP1=reward(mapact(mapBest[1])),MAP2=reward(mapact(mapBest[2])),O=reward({pair:f.pi,masks:f.ab,signs:f.sg});
 const posteriorBayes=.5+jval(J.pair)/4;
 for(const a of [I,S,MAP,MAP1,MAP2]){const ids=pairs[a.pair],v=.5+(a.signs[0]*moments[ids[0]]+a.signs[1]*moments[ids[1]])/4;assert(v<=posteriorBayes+1e-12,"Bayes optimality")}
 return{n,counts,arms:{J,I,S,MAP,MAP1,MAP2,O,L:{reward:.5}},posterior:{pairEntropy:(Math.log(Z)-entropyNumer/Z)/Math.log(2),truePairMass:truePairMass/Z,bayesValue:posteriorBayes,topInclusion:Math.max(...incl),trueInclusion:f.ab.map(a=>incl[masks.indexOf(a)]),maxIErelativeError:maxRel,IEfallbacks:fallback,IErelativeNormalizerError:Math.abs(Z3/Z-1),maxZetaRelativeError:maxZeta}};
}
function cohort(start,count,audit=false){return Array.from({length:count},(_,i)=>{const f=family(start+i);if(audit)structuralAudit(f);const {orders,...meta}=f;return{...meta,budgets:budgets.map(n=>decode(f,n,audit))}})}
const audit=cohort(121001,8,true),dev=cohort(123001,64),cal=cohort(124001,64),arms=["J","I","S","MAP","MAP1","MAP2","O","L"];
const bindex=n=>budgets.indexOf(n),get=(r,a,n=64,k="reward")=>r.budgets[bindex(n)].arms[a][k];
function summary(rows){return budgets.map(n=>({n,arms:Object.fromEntries(arms.map(a=>[a,Object.fromEntries((a==="L"?["reward"]:["reward","support","signedFraction","exact","pairExact"]).map(k=>[k,avg(rows.map(r=>get(r,a,n,k)))]))])),entropy:avg(rows.map(r=>r.budgets[bindex(n)].posterior.pairEntropy)),truePairMass:avg(rows.map(r=>r.budgets[bindex(n)].posterior.truePairMass)),conditionalBayes:avg(rows.map(r=>r.budgets[bindex(n)].posterior.bayesValue)),IEfallbacks:sum(rows.map(r=>r.budgets[bindex(n)].posterior.IEfallbacks)),maxIErelative:Math.max(...rows.map(r=>r.budgets[bindex(n)].posterior.maxIErelativeError)),maxIERelativeNormalizerError:Math.max(...rows.map(r=>r.budgets[bindex(n)].posterior.IErelativeNormalizerError)),maxZetaRelative:Math.max(...rows.map(r=>r.budgets[bindex(n)].posterior.maxZetaRelativeError))}))}
const contrasts={"J-MAP@64":r=>get(r,"J")-get(r,"MAP"),"J-S@64":r=>get(r,"J")-get(r,"S"),"J-I@64":r=>get(r,"J")-get(r,"I"),"J-L@64":r=>get(r,"J")-get(r,"L"),"O-J@64":r=>get(r,"O")-get(r,"J"),"J256-J64":r=>get(r,"J",256)-get(r,"J",64),"J64-J16":r=>get(r,"J",64)-get(r,"J",16),"J-MAP@256":r=>get(r,"J",256)-get(r,"MAP",256)};
const effects=Object.fromEntries(Object.entries(contrasts).map(([k,f])=>{const v=dev.map(f);return[k,{mean:avg(v),win:v.filter(x=>x>0).length,tie:v.filter(x=>x===0).length,loss:v.filter(x=>x<0).length}]}));
const sh=r=>["MAP1","MAP2"].map(a=>get(r,a)-get(r,"MAP")),frac=x=>`${Math.round(x*64)}/64`,external=Math.max(...cal.flatMap(r=>sh(r).map(Math.abs)));
const pilot={schema_version:1,experiment_id:"SW-ROTATE-12",independent_unit:"procedural noisy parity family; generator independence unaudited",alpha:"0.05",scientific_min_effect:"0.08",target_effect:"0.15",measurement_resolution:"1/64",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:8,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:false,external_sham_floor:frac(external),external_sham_source:"64 disjoint calibration seeds, maximum absolute MAP tie-order effect; independence unaudited",pilot:dev.map(r=>({unit_id:String(r.seed),paired_effect:frac(contrasts["J-MAP@64"](r)),sham_effects:sh(r).map(frac)}))};
const strata=[0,1/16,1/8].map(e=>{const r=dev.filter(x=>x.epsilon===e);return{epsilon:e,families:r.length,budgets:budgets.map(n=>({n,J:avg(r.map(x=>get(x,"J",n))),support:avg(r.map(x=>get(x,"J",n,"support"))),exact:avg(r.map(x=>get(x,"J",n,"exact")))}))}});
const witness={theta0:.5,epsilon0:0,theta1:.5/(7/8)**4,epsilon1:1/16};assert(witness.theta1<1&&close(witness.theta1*(1-2*witness.epsilon1)**4,.5),"noise witness");
const structural={N,M,pairs:pairs.length,lowOrderMoments:298,codeDimension:2,minimumWeight:4,preimages:X/4,operationCounts:{fwhtAdditions:12*X,pairVisits:pairs.length,MAPHypothesisVisits:8*pairs.length,IEAccumulationsPerAmplitude:16*M,IEEvaluationTermsPerAmplitude:16*M,nonnegativeZetaAdditionsPerAmplitude:12*X/2},witness};
return{structural,checks,summary:summary(dev),calSummary:summary(cal),effects,strata,externalSham:external,pilot,audit,dev,cal};
}
const data=run();if(JSON.stringify(data)!==JSON.stringify(run()))throw Error('replay mismatch');process.stdout.write(JSON.stringify(data)+'\n');
