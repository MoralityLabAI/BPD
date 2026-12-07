"use strict";
function experiment(){
"use strict";
const assert=(x,m)=>{if(!x)throw Error(m)},avg=x=>x.reduce((a,b)=>a+b,0)/x.length;
function rng(s){return()=>{s=(s+0x6D2B79F5)|0;let t=Math.imul(s^(s>>>15),1|s);t^=t+Math.imul(t^(t>>>7),61|t);return((t^(t>>>14))>>>0)/4294967296}}
function pc(x){x-=((x>>>1)&0x55555555);x=(x&0x33333333)+((x>>>2)&0x33333333);return (((x+(x>>>4))&0x0f0f0f0f)*0x01010101)>>>24}
const chi=(m,x)=>1-2*(pc(m&x)&1);
const thetas=[.5,.875],eps=[0,1/16,1/8],dims=[12,18,24],ns=[64,256],arms=["S","G","A","R","G1024","G1","G2","A1","A2","O"];
const rosters={};for(const d of dims){let masks=[],bits=[];for(let a=0;a<d;a++)for(let b=a+1;b<d;b++)for(let c=b+1;c<d;c++)for(let e=c+1;e<d;e++){masks.push((1<<a)|(1<<b)|(1<<c)|(1<<e));bits.push([a,b,c,e])}rosters[d]={masks,bits};}
function world(d,seed){
 const {masks}=rosters[d],r=rng(seed),A=masks[Math.floor(r()*masks.length)],k=1+Math.floor(r()*2),cand=masks.filter(b=>pc(A&b)===k),B=cand[Math.floor(r()*cand.length)],sa=r()<.5?1:-1,sb=r()<.5?1:-1,theta=thetas[Math.floor(r()*2)],epsilon=eps[Math.floor(r()*3)],samples=[];
 const p=A&~B,q=B&~A;
 for(let j=0;j<256;j++){let x=Math.floor(r()*2**d);if(chi(A,x)!==(r()<(1+theta*sa)/2?1:-1))x^=p&-p;if(chi(B,x)!==(r()<(1+theta*sb)/2?1:-1))x^=q&-q;for(let i=0;i<d;i++)if(r()<epsilon)x^=1<<i;samples.push(x)}
 return {d,seed,A,B,k,sa,sb,theta,epsilon,samples};
}
function coefficients(theta,e,k){const q=1-2*e,a=theta*q**4,c=theta*theta*q**(8-2*k);const vals=[1+2*a+c,1-c,1-c,1-2*a+c];assert(vals.every(v=>v>0)&&Math.abs(avg(vals)-1)<1e-12,"density");const [p,m,,z]=vals.map(Math.log);return [(p+2*m+z)/4,(p-z)/4,(p+z-2*m)/4]}
function makeHeap(better){const h=[];return {push(x){let i=h.length;h.push(x);while(i){let p=(i-1)>>1;if(!better(h[i],h[p]))break;[h[i],h[p]]=[h[p],h[i]];i=p}},pop(){if(!h.length)return null;let x=h[0],v=h.pop();if(h.length){h[0]=v;let i=0;for(;;){let a=i*2+1,b=a+1;if(a>=h.length)break;let j=b<h.length&&better(h[b],h[a])?b:a;if(!better(h[j],h[i]))break;[h[i],h[j]]=[h[j],h[i]];i=j}}return x}}}
function decode(f,n,audit){
 const {masks,bits}=rosters[f.d],M=masks.length,W=n/32,cols=new Int32Array(f.d*W),par=new Int32Array(M*W),counts=new Int16Array(M);
 for(let s=0;s<n;s++)for(let b=0;b<f.d;b++)if((f.samples[s]>>>b)&1)cols[b*W+(s>>>5)]|=1<<(s&31);
 for(let i=0;i<M;i++){const [a,b,c,e]=bits[i];let z=0;for(let w=0;w<W;w++){const v=cols[a*W+w]^cols[b*W+w]^cols[c*W+w]^cols[e*W+w];par[i*W+w]=v;z+=pc(v)}counts[i]=n-2*z}
 const co=[null,...[1,2].map(k=>thetas.map(t=>coefficients(t,f.epsilon,k)))];
 function calc(i,j,k){let z=0;for(let w=0;w<W;w++)z+=pc(par[i*W+w]^par[j*W+w]);const c=n-2*z;let best=-Infinity,signs=null,theta=null;
  for(let t=0;t<2;t++){const [l0,l1,l2]=co[k][t];for(const a of [1,-1])for(const b of [1,-1]){const v=n*l0+l1*(a*counts[i]+b*counts[j])+l2*a*b*c;if(v>best+1e-10){best=v;signs=[a,b];theta=thetas[t]}}}
  return {i,j,signs,theta,score:best,xorCount:c};
 }
 function ranking(sham){const a=Array.from({length:M},(_,i)=>i);let comparisons=0,ties=null;if(sham){const r=rng(f.seed+sham*1000000),p=a.slice();for(let i=M-1;i>0;i--){let j=Math.floor(r()*(i+1));[p[i],p[j]]=[p[j],p[i]]}ties=new Int32Array(M);p.forEach((v,i)=>ties[v]=i)}
  a.sort((i,j)=>{comparisons++;return Math.abs(counts[j])-Math.abs(counts[i])||(sham?ties[i]-ties[j]:masks[i]-masks[j])});return {a,comparisons};
 }
 const ranks=[ranking(0),ranking(1),ranking(2)];
 function search(mode,rank,budget){
  const {a}=rank;const abs=a.map(i=>Math.abs(counts[i]));const h=makeHeap((x,y)=>x[2]>y[2]||(x[2]===y[2]&&(x[0]<y[0]||(x[0]===y[0]&&x[1]<y[1]))));
  const push=(i,j)=>{if(j<M)h.push([i,j,abs[i]+abs[j]])};push(0,1);
  let probes=0,duplicates=0,valid=0,best=null,first=null,snap=null,anchors=null;const seen=new Set(),cursors=new Map();
  function tryPair(i,j){probes++;if(i===j)return false;if(i>j)[i,j]=[j,i];const key=i*M+j;if(seen.has(key)){duplicates++;return false}seen.add(key);const k=pc(masks[a[i]]&masks[a[j]]);if(k!==1&&k!==2)return false;
   const z=calc(a[i],a[j],k);z.ri=i;z.rj=j;valid++;if(!first)first=z;if(!best||z.score>best.score+1e-10)best=z;return true;
  }
  function nextGlobal(){for(;;){const p=h.pop();if(!p)return false;const [i,j]=p;push(i,j+1);if(j===i+1)push(i+1,i+2);if(tryPair(i,j))return true}}
  function expand(anchor){let j=cursors.get(anchor)||0;while(j<M){const k=j++;cursors.set(anchor,j);if(tryPair(anchor,k))return true}return false}
  function receipt(){return {best:{...best},valid,probes,duplicates,xorWords:valid*W}}
  while(valid<budget){let ok=false;if(mode==="G"||valid<32)ok=nextGlobal();else{if(!anchors)anchors=[best.ri,best.rj];const pair=mode==="A"?anchors:[best.ri,best.rj],side=(valid-32)&1;ok=expand(pair[side])||expand(pair[1-side])||nextGlobal()}if(!ok)break;if(valid===120)snap=receipt()}
  assert(valid===budget,"budget exhausted");return {...receipt(),first,snap};
 }
 function grade(z){const mm=[masks[z.i],masks[z.j]],ss=z.signs;let signed=0,moment=0;for(let h=0;h<2;h++){const m=mm[h],s=ss[h];if(m===f.A){signed+=Number(s===f.sa);moment+=s*f.sa*f.theta}else if(m===f.B){signed+=Number(s===f.sb);moment+=s*f.sb*f.theta}else if(m===(f.A^f.B)){moment+=s*f.sa*f.sb*f.theta*f.theta}}
  return {masks:mm,signs:ss,theta:z.theta??null,score:z.score??null,reward:.5+moment/4,signed:signed/2,exact:Number(signed===2)};
 }
 const big=search("G",ranks[0],1024),g=big.snap,a=search("A",ranks[0],120),r=search("R",ranks[0],120),g1=search("G",ranks[1],120),g2=search("G",ranks[2],120),a1=search("A",ranks[1],120),a2=search("A",ranks[2],120);
 function pack(x){return {...grade(x.best),valid:x.valid,probes:x.probes,duplicates:x.duplicates,xorWords:x.xorWords}}
 const s=big.first,act={S:grade({i:s.i,j:s.j,signs:[counts[s.i]<0?-1:1,counts[s.j]<0?-1:1]}),G:pack(g),A:pack(a),R:pack(r),G1024:pack(big),G1:pack(g1),G2:pack(g2),A1:pack(a1),A2:pack(a2),O:grade({i:masks.indexOf(f.A),j:masks.indexOf(f.B),signs:[f.sa,f.sb],theta:f.theta})};
 let checks=null;
 if(audit){
  let parityChecks=0,likelihoodChecks=0,exactPairs=0,exact=null,normal=0,mu=[0,0,0];
  for(let i=0;i<M;i++){let v=0;for(let j=0;j<n;j++)v+=chi(masks[i],f.samples[j]);assert(v===counts[i],"direct count");parityChecks++}
  for(let x=0;x<2**f.d;x++){const u=chi(f.A,x),v=chi(f.B,x),q=1-2*f.epsilon,den=(1+f.theta*f.sa*q**4*u+f.theta*f.sb*q**4*v+f.theta**2*f.sa*f.sb*q**(8-2*f.k)*u*v)/2**f.d;normal+=den;mu[0]+=den*u;mu[1]+=den*v;mu[2]+=den*u*v}
  const q=1-2*f.epsilon;assert(Math.abs(normal-1)<1e-10&&Math.abs(mu[0]-f.theta*f.sa*q**4)<1e-10&&Math.abs(mu[1]-f.theta*f.sb*q**4)<1e-10&&Math.abs(mu[2]-f.theta**2*f.sa*f.sb*q**(8-2*f.k))<1e-10,"Fourier law");
  const chosen=[[masks.indexOf(f.A),masks.indexOf(f.B)],[s.i,s.j],[r.best.i,r.best.j],[a.best.i,a.best.j]];
  for(const [i,j] of chosen){const k=pc(masks[i]&masks[j]);let c=0;for(let h=0;h<n;h++)c+=chi(masks[i]^masks[j],f.samples[h]);assert(c===calc(i,j,k).xorCount,"xor count");for(const t of thetas)for(const u of [1,-1])for(const v of [1,-1]){const [l0,l1,l2]=coefficients(t,f.epsilon,k);let direct=0;for(let h=0;h<n;h++){const aa=chi(masks[i],f.samples[h])*u,bb=chi(masks[j],f.samples[h])*v;direct+=Math.log(1+t*q**4*(aa+bb)+t*t*q**(8-2*k)*aa*bb)}const exp=n*l0+l1*(u*counts[i]+v*counts[j])+l2*u*v*c;assert(Math.abs(exp-direct)<1e-9,"likelihood expansion");likelihoodChecks++}}
  for(let i=0;i<M;i++)for(let j=i+1;j<M;j++){const k=pc(masks[i]&masks[j]);if(k!==1&&k!==2)continue;const z=calc(i,j,k);exactPairs++;if(!exact||z.score>exact.score+1e-10)exact=z}
  for(const z of [g,a,r,big,g1,g2,a1,a2])assert(z.best.score<=exact.score+1e-9,"bounded MAP score");
  checks={parityChecks,likelihoodChecks,exactPairs,exact:grade(exact),gMatches:Math.abs(g.best.score-exact.score)<1e-9,rMatches:Math.abs(r.best.score-exact.score)<1e-9,bigMatches:Math.abs(big.best.score-exact.score)<1e-9};
 }
 return {n,common:{candidates:M,physicalBitTests:f.d*n,supportXorWords:3*M*W,supportPopcounts:M*W,rankComparisons:ranks.map(x=>x.comparisons)},arms:act,checks};
}
function cohort(d,start,count,audit=false){return Array.from({length:count},(_,i)=>{const f=world(d,start+i+1);return {...f,budgets:ns.map(n=>decode(f,n,audit))}})}
const audit=cohort(12,130000,8,true),dev={},cal={};
for(const d of [18,24]){dev[d]=cohort(d,131000+d*1000,64);cal[d]=cohort(d,132000+d*1000,64)}
function summary(rows){return ns.map((n,b)=>({n,arms:Object.fromEntries(arms.map(a=>{const v=rows.map(x=>x.budgets[b].arms[a]);return [a,Object.fromEntries(["reward","exact","signed","valid","probes","xorWords"].filter(k=>v[0][k]!=null).map(k=>[k,avg(v.map(x=>x[k]))]))]})),strata:[1,2].map(k=>({k,families:rows.filter(x=>x.k===k).length,arms:Object.fromEntries(arms.map(a=>[a,avg(rows.filter(x=>x.k===k).map(x=>x.budgets[b].arms[a].reward))]))}))}))}
const contrast=(x,b,a,c)=>x.budgets[b].arms[a].reward-x.budgets[b].arms[c].reward, effects={};
for(const d of [24,18])for(let b=0;b<2;b++)for(const c of ["A","G"]){const v=dev[d].map(x=>contrast(x,b,"R",c));effects[`${d}/${ns[b]} R-${c}`]={mean:avg(v),wins:v.filter(x=>x>0).length,ties:v.filter(x=>x===0).length,losses:v.filter(x=>x<0).length}}
const sh=x=>["A1","A2"].map(a=>contrast(x,0,a,"A")),frac=x=>`${Math.round(x*256)}/256`;
const external=Math.max(...cal[24].flatMap(x=>sh(x).map(Math.abs)));
const pilot={schema_version:1,experiment_id:"SW-ROTATE-13",independent_unit:"procedural noisy parity family; generator independence unaudited",alpha:"0.05",scientific_min_effect:"0.08",target_effect:"0.15",measurement_resolution:"1/256",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:8,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:false,external_sham_floor:frac(external),external_sham_source:"64 separate n24 calibration families, maximum absolute A tie-order effect; independence unaudited",pilot:dev[24].map(x=>({unit_id:String(x.seed),paired_effect:frac(contrast(x,0,"R","A")),sham_effects:sh(x).map(frac)}))};
return {summary:{dev:Object.fromEntries([18,24].map(d=>[d,summary(dev[d])])),cal:Object.fromEntries([18,24].map(d=>[d,summary(cal[d])])),effects,externalSham:external,audit:audit.flatMap(x=>x.budgets.map(b=>b.checks))},pilot,audit,dev,cal};
}
const data=experiment();
if(require.main===module)process.stdout.write(JSON.stringify(data)+'\n');
module.exports=experiment;
