// Verify compact sufficient statistics, action rewards, posterior aggregates,
// paired comparisons and preflight receipts; optional full runner replay.
const fs=require("node:fs"),read=n=>JSON.parse(fs.readFileSync(n,"utf8"));
const assert=(x,m)=>{if(!x)throw Error(m)},sum=a=>a.reduce((s,x)=>s+x,0),avg=a=>sum(a)/a.length,close=(a,b)=>Math.abs(a-b)<=1e-12*Math.max(1,Math.abs(a),Math.abs(b));
const h=read("summary.json"),pilot=read("pilot.json"),audit=read("audit.json");
const load=k=>Array.from({length:4},(_,i)=>read(k+"_"+i+".json")).flat(),dev=load("dev"),cal=load("cal"),budgets=[16,64,256],X=4096;
const pc=new Uint8Array(X);for(let i=1;i<X;i++)pc[i]=pc[i>>1]+(i&1);
const masks=Array.from({length:X},(_,i)=>i).filter(i=>pc[i]===4),pairs=[];
for(let i=0;i<masks.length;i++)for(let j=i+1;j<masks.length;j++)if(!(masks[i]&masks[j]))pairs.push([masks[i],masks[j]]);
assert(masks.length===495&&pairs.length===17325,"candidate roster");
const chi=(a,x)=>1-2*(pc[a&x]&1),get=(r,a,n=64,k="reward")=>r.budgets[budgets.indexOf(n)].arms[a][k];
assert(audit.length===8&&dev.length===64&&cal.length===64,"family counts");
let countChecks=0,actionChecks=0,spectralChecks=0;
for(const [rows,start] of [[audit,121001],[dev,123001],[cal,124001]])for(let i=0;i<rows.length;i++){
 const r=rows[i];assert(r.seed===start+i&&r.budgets.length===3&&r.samples.length===256,"seed or sample roster");
 assert(JSON.stringify(pairs[r.pi])===JSON.stringify(r.ab)&&[.5,.875].includes(r.theta)&&[0,1/16,1/8].includes(r.epsilon)&&r.sg.every(s=>s===1||s===-1),"world domain");
 assert(close(r.a,r.theta*(1-2*r.epsilon)**4)&&r.samples.every(x=>Number.isInteger(x)&&x>=0&&x<X),"observed law domain");
 for(let j=0;j<3;j++){
  const b=r.budgets[j],n=budgets[j];assert(b.n===n&&b.counts.length===495,"prefix");
  for(let k=0;k<495;k++){assert(b.counts[k]===sum(r.samples.slice(0,n).map(x=>chi(masks[k],x))),"parity count");countChecks++}
  for(const [key,a] of Object.entries(b.arms)){
   if(key==="L"){assert(a.reward===.5,"lower-order baseline");continue}
   assert(JSON.stringify(pairs[a.pair])===JSON.stringify(a.masks)&&a.signs.every(s=>s===1||s===-1),"action domain");
   let overlap=0,signed=0,correct=0;
   for(let l=0;l<2;l++){const k=r.ab.indexOf(a.masks[l]);if(k>=0){overlap++;const v=r.sg[k]===a.signs[l]?1:-1;signed+=v;correct+=Number(v===1)}}
   assert(a.reward===.5+r.theta*signed/4&&a.support===overlap/2&&a.signedOverlap===signed&&a.signedFraction===correct/2&&a.exact===Number(correct===2)&&a.pairExact===Number(overlap===2),"action reward");
   actionChecks++;
  }
  const c=new Map(masks.map((m,k)=>[m,Math.abs(b.counts[k])]));let best=-1,bestId=-1;
  for(let k=0;k<pairs.length;k++){const score=c.get(pairs[k][0])+c.get(pairs[k][1]);if(score>best){best=score;bestId=k}}
  assert(b.arms.S.pair===bestId&&b.arms.MAP.pair===bestId,"MAP/spectral optimum");
  assert(b.posterior.maxZetaRelativeError<=1e-12,"stable posterior audit");spectralChecks++;
 }
}
for(const [rows,ss] of [[dev,h.summary],[cal,h.calSummary]])for(let j=0;j<3;j++){
 const n=budgets[j],s=ss[j];assert(s.n===n,"summary budget");
 for(const [a,metrics] of Object.entries(s.arms))for(const [k,v] of Object.entries(metrics))assert(close(avg(rows.map(r=>get(r,a,n,k))),v),"aggregate "+a+" "+k);
 for(const [k,field] of [["entropy","pairEntropy"],["truePairMass","truePairMass"],["conditionalBayes","bayesValue"]])assert(close(avg(rows.map(r=>r.budgets[j].posterior[field])),s[k]),"posterior aggregate "+k);
 assert(sum(rows.map(r=>r.budgets[j].posterior.IEfallbacks))===s.IEfallbacks,"IE failure count");
}
const contrasts={"J-MAP@64":r=>get(r,"J")-get(r,"MAP"),"J-S@64":r=>get(r,"J")-get(r,"S"),"J-I@64":r=>get(r,"J")-get(r,"I"),"J-L@64":r=>get(r,"J")-get(r,"L"),"O-J@64":r=>get(r,"O")-get(r,"J"),"J256-J64":r=>get(r,"J",256)-get(r,"J",64),"J64-J16":r=>get(r,"J",64)-get(r,"J",16),"J-MAP@256":r=>get(r,"J",256)-get(r,"MAP",256)};
for(const [k,f] of Object.entries(contrasts)){const v=dev.map(f),o=h.effects[k];assert(close(avg(v),o.mean)&&v.filter(x=>x>0).length===o.win&&v.filter(x=>x===0).length===o.tie&&v.filter(x=>x<0).length===o.loss,"contrast "+k)}
const sh=r=>["MAP1","MAP2"].map(a=>get(r,a)-get(r,"MAP")),frac=x=>Math.round(x*64)+"/64";
for(let i=0;i<64;i++){const r=dev[i],v=pilot.pilot[i];assert(v.unit_id===String(r.seed)&&v.paired_effect===frac(contrasts["J-MAP@64"](r))&&JSON.stringify(v.sham_effects)===JSON.stringify(sh(r).map(frac)),"preflight row "+i)}
assert(pilot.external_sham_floor===frac(Math.max(...cal.flatMap(r=>sh(r).map(Math.abs))))&&JSON.stringify(pilot)===JSON.stringify(h.pilot),"calibration/preflight");
if(process.argv[2]){const full=read(process.argv[2]),{audit:a,dev:d,cal:c,...header}=full;for(const [x,y,k] of [[a,audit,"audit"],[d,dev,"dev"],[c,cal,"cal"],[header,h,"summary"]])assert(JSON.stringify(x)===JSON.stringify(y),"full replay "+k)}
console.log(JSON.stringify({status:"PASS",families:136,countChecks,actionChecks,spectralChecks,contrasts:8,developmentPairs:64,calibrationPairs:64}));
