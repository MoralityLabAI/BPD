// Verify archived family receipts and optional full runner replay.
const fs=require("node:fs"),read=n=>JSON.parse(fs.readFileSync(n,"utf8"));
const assert=(v,m)=>{if(!v)throw Error(m)},sum=a=>a.reduce((s,x)=>s+x,0),avg=a=>sum(a)/a.length,close=(a,b)=>Math.abs(a-b)<1e-12;
const header=read("summary.json"),pilot=read("pilot.json"),audits=read("audit.json");
const load=(k,n)=>Array.from({length:n},(_,i)=>read(k+"_"+i+".json")).flat(),train=load("train",3),dev=load("dev",4),cal=load("cal",4);
assert(audits.length===8&&train.length===48&&dev.length===64&&cal.length===64,"family counts");
for(const [rows,start] of [[audits,101001],[train,102001],[dev,103001],[cal,104001]])for(let i=0;i<rows.length;i++){
 const r=rows[i];assert(r.seed===start+i&&r.scenarios.length===21&&r.edges.length===10&&r.probs.length===20,"roster");
 for(let q=0;q<10;q++)assert(close(r.probs[2*q]+r.probs[2*q+1],1),"query report probability");
 if(!r.arms)continue;
 for(const a of Object.values(r.arms)){assert(a.actions.length===8&&a.rewards.length===8&&a.queryOnly.length===8,"action roster");assert(close(avg(a.rewards),a.reward)&&close(avg(a.queryOnly),a.query),"start aggregate");assert(a.actions.every(x=>x.length===3&&x[0]>=0&&x[0]<10&&x.slice(1).every(y=>[-1,0,1].includes(y))),"action domain")}
 assert(r.arms.M.reward===.5,"marginal baseline");
}
const get=(r,a,k="reward")=>r.arms[a][k];
for(const [a,v] of Object.entries(header.summary))for(const k of ["reward","query","mae"])assert(close(avg(dev.map(r=>get(r,a,k))),v[k]),"aggregate "+a+" "+k);
for(const [a,v] of Object.entries(header.trainSummary))for(const k of ["reward","mae"])assert(close(avg(train.map(r=>get(r,a,k))),v[k]),"train aggregate");
const contrast={"J-M":r=>get(r,"J")-get(r,"M"),"J-path":r=>get(r,"J")-get(r,"path"),"BP8-BP2":r=>get(r,"BP8")-get(r,"BP2"),"J-BP8":r=>get(r,"J")-get(r,"BP8"),"F4-BP4":r=>get(r,"F4")-get(r,"BP4"),"J-hindsight":r=>get(r,"J")-get(r,"hindsight"),"J-entropy":r=>get(r,"J")-get(r,"entropy"),"J-shams":r=>get(r,"J")-avg(["S0","S1","S2"].map(a=>get(r,a)))};
for(const [k,f] of Object.entries(contrast)){const v=dev.map(f),o=header.effects[k];assert(close(avg(v),o.mean)&&v.filter(x=>x>1e-12).length===o.win&&v.filter(x=>Math.abs(x)<=1e-12).length===o.tie&&v.filter(x=>x< -1e-12).length===o.loss,"contrast "+k)}
const sh=r=>["S1","S2"].map(a=>get(r,a)-get(r,"S0")),frac=x=>Math.round(x*1e6)+"/1000000";
for(let i=0;i<64;i++){const r=dev[i],v=pilot.pilot[i];assert(v.unit_id===String(r.seed)&&v.paired_effect===frac(contrast["J-M"](r))&&JSON.stringify(v.sham_effects)===JSON.stringify(sh(r).map(frac)),"pilot "+i)}
assert(pilot.external_sham_floor===frac(Math.max(...cal.flatMap(r=>sh(r).map(Math.abs)))),"calibration floor");assert(JSON.stringify(pilot)===JSON.stringify(header.pilot),"summary pilot");
for(const [k,v] of Object.entries(header.routing))for(const [j,n] of Object.entries(v))assert(sum(dev.map(r=>r.rc[k][j]))===n,"routing");
for(const [k,v] of Object.entries(header.dose))assert(close(avg(dev.map(r=>r.dose[k])),v),"dose");
if(process.argv[2]){const full=read(process.argv[2]),{audits:a,train:t,dev:d,cal:c,...h}=full;for(const [x,y,k] of [[a,audits,"audit"],[t,train,"train"],[d,dev,"dev"],[c,cal,"cal"],[h,header,"summary"]])assert(JSON.stringify(x)===JSON.stringify(y),"replay "+k)}
console.log("PASS: 184 family receipts, all scenario and start rosters, eight contrasts, recovery/dose aggregates and preflight inputs");
