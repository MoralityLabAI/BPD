// Verify receipt aggregates, paired preflight inputs and optional complete replay.
const fs=require("node:fs");
const assert=(x,m)=>{if(!x)throw Error(m)},read=n=>JSON.parse(fs.readFileSync(n,"utf8"));
const local=read("local.json"),auditRows=read("audit.json"),header=read("summary.json"),pilot=read("pilot.json");
const load=k=>Array.from({length:4},(_,i)=>read(k+"_"+i+".json")).flat(),dev=load("dev"),cal=load("cal");
const sum=a=>a.reduce((s,x)=>s+x,0),avg=a=>sum(a)/a.length,close=(a,b)=>Math.abs(a-b)<1e-12,frac=x=>Math.round(x*1e6)+"/1000000";
assert(dev.length===64&&cal.length===64&&auditRows.length===8,"family counts");
assert(local.train.length===108&&local.off.length===48&&local.fits.length===3,"calibration roster");
for(const [rows,start] of [[dev,92001],[cal,93001],[auditRows,91001]])for(let i=0;i<rows.length;i++){
 const r=rows[i];assert(r.seed===start+i&&r.regimes.length===3,"seed/regime roster");
 for(let j=0;j<3;j++){
  const v=r.regimes[j];assert(v.rho===[.5,.75,.9375][j]&&v.scenarios.length===13,"scenario roster");
  for(const a of Object.values(v.arms)){
   assert(a.actions.length===8&&a.rewards.length===8&&a.qonly.length===8,"start roster");
   assert(close(avg(a.rewards),a.reward)&&close(avg(a.qonly),a.queryOnly),"arm aggregation");
   assert(a.actions.every(x=>x.length===3&&x[0]>=0&&x[0]<6&&x.slice(1).every(y=>y>=0&&y<8)),"action domain");
  }
  for(let q=0;q<6;q++)assert(close(v.scenarios[2*q].queryProbability+v.scenarios[2*q+1].queryProbability,1),"report law");
 }
}
const get=(r,a,k="reward",i=2)=>r.regimes[i].arms[a][k];
for(let i=0;i<3;i++)for(const [a,v] of Object.entries(header.summary[i].arms))for(const k of ["reward","queryOnly"])assert(close(avg(dev.map(r=>get(r,a,k,i))),v[k]),"aggregate "+a+" "+k+" "+i);
const contrast={"J-M":r=>get(r,"J")-get(r,"M"),"J-L":r=>get(r,"J")-get(r,"L"),"J-M-query":r=>get(r,"J","queryOnly")-get(r,"M","queryOnly"),"J-L-query":r=>get(r,"J","queryOnly")-get(r,"L","queryOnly"),"M-L":r=>get(r,"M")-get(r,"L"),"J-entropy":r=>get(r,"J")-get(r,"entropy"),"J-hindsight":r=>get(r,"J")-get(r,"hindsight"),"T-shams":r=>get(r,"T")-avg(["S0","S1","S2"].map(a=>get(r,a)))};
for(const [k,f] of Object.entries(contrast)){const v=dev.map(f),o=header.effects[k];assert(close(avg(v),o.mean)&&v.filter(x=>x>1e-12).length===o.win&&v.filter(x=>Math.abs(x)<=1e-12).length===o.tie&&v.filter(x=>x< -1e-12).length===o.loss,"contrast "+k)}
const sh=r=>["S1","S2"].map(a=>get(r,a)-get(r,"S0"));
for(let i=0;i<64;i++){const r=dev[i],v=pilot.pilot[i];assert(v.unit_id===String(r.seed)&&v.paired_effect===frac(contrast["J-M"](r))&&JSON.stringify(v.sham_effects)===JSON.stringify(sh(r).map(frac)),"pilot "+i)}
assert(pilot.external_sham_floor===frac(Math.max(...cal.flatMap(r=>sh(r).map(Math.abs)))),"external sham");
assert(JSON.stringify(pilot)===JSON.stringify(header.pilot),"summary pilot");
if(process.argv[2]){const full=read(process.argv[2]),{local:ll,auditRows:aa,dev:dd,cal:cc,...ss}=full;
 for(const [a,b,k] of [[ll,local,"local"],[aa,auditRows,"audit"],[dd,dev,"dev"],[cc,cal,"cal"],[ss,header,"summary"]])assert(JSON.stringify(a)===JSON.stringify(b),"byte-level replay object mismatch "+k)
}
console.log("PASS: all 136 family receipts, arm/start aggregates, eight contrasts, and 64 paired effects plus 64 calibration families.");
