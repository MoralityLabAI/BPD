// DQC-LOOP-02: exact, finite, unweighted action/fiber accounting.
// Standalone Node: node finite_fibers.mjs. No packages or model weights.
function audit(rows, labels, chosen) {
  const n=rows.length, m=rows[0]?.length;
  if (!n || !m || labels.length!==n || rows.some(r=>r.length!==m || r.some(x=>x!==0 && x!==1)))
    throw Error("invalid binary matrix");
  const groups=new Map();
  let attainable=0, actual=0;
  for(let i=0;i<n;i++){
    const r=rows[i];
    attainable+=Math.max(...r);
    if(!groups.has(labels[i]))groups.set(labels[i],Array(m).fill(0));
    r.forEach((x,j)=>groups.get(labels[i])[j]+=x);
    if(chosen!==undefined){
      const j=chosen[i];
      if(!Number.isInteger(j)||j<0||j>=m)throw Error("invalid action");
      actual+=r[j];
    }
  }
  const fiberBest=[...groups.values()].reduce((s,g)=>s+Math.max(...g),0);
  let result={n,m,attainable,fiberBest,unreachable:n-attainable,
              observationRegret:attainable-fiberBest};
  if(chosen!==undefined){
    const policy=new Map();
    for(let i=0;i<n;i++){
      if(policy.has(labels[i])&&policy.get(labels[i])!==chosen[i])
        throw Error("policy uses information outside fiber");
      policy.set(labels[i],chosen[i]);
    }
    result={...result,actual,controllerRegret:fiberBest-actual,totalFailure:n-actual};
  }
  return result;
}
function minLabels(rows) {
  const m=rows[0].length;
  if(m>20)throw Error("finite cover exhaustive cap");
  if(rows.some(r=>!r.some(Boolean)))return null;
  let best=m;
  for(let mask=1;mask<2**m;mask++){
    const cols=Array.from({length:m},(_,j)=>j).filter(j=>mask&(1<<j));
    if(cols.length<best && rows.every(r=>cols.some(j=>r[j])))best=cols.length;
  }
  return best;
}
function selftest(){
  const check=(x,msg)=>{if(!x)throw Error(msg)};
  const partitions=[[0,0,0],[0,0,1],[0,1,0],[0,1,1],[0,1,2]];
  let matrices=0,fiberCases=0,policies=0,coverCases=0;
  for(let mask=0;mask<512;mask++){
    const r=Array.from({length:3},(_,i)=>Array.from({length:3},(_,j)=>(mask>>(3*i+j))&1));
    matrices++;
    let bruteCover=Infinity;
    for(let p=0;p<27;p++){
      const acts=[p%3,Math.floor(p/3)%3,Math.floor(p/9)%3];
      if(acts.every((a,i)=>r[i][a]))bruteCover=Math.min(bruteCover,new Set(acts).size);
    }
    check(minLabels(r)===(bruteCover===Infinity?null:bruteCover),"cover");
    coverCases++;
    for(const z of partitions){
      let brute=-1;
      const k=new Set(z).size;
      for(let p=0;p<3**k;p++){
        const chosen=z.map(i=>Math.floor(p/3**i)%3);
        const a=audit(r,z,chosen);
        check(a.unreachable>=0&&a.observationRegret>=0&&a.controllerRegret>=0,"sign");
        check(a.totalFailure===a.unreachable+a.observationRegret+a.controllerRegret,"decomp");
        brute=Math.max(brute,a.actual);
        policies++;
      }
      check(audit(r,z).fiberBest===brute,"fiber max");
      fiberCases++;
    }
  }
  const disjoint=audit([[1,0],[0,1]],[0,0],[0,0]);
  const triple=[[1,1,0],[0,1,1],[1,0,1]];
  check(disjoint.observationRegret===1,"disjoint");
  check(triple.every((r,i)=>triple.every((s,j)=>i===j||r.some((a,k)=>a&&s[k]))),"pair overlaps");
  check(audit(triple,[0,0,0]).fiberBest===2&&minLabels(triple)===2,"triple conflict");
  let rejected=false;
  try{audit([[1,0],[0,1]],[0,0],[0,1])}catch{rejected=true}
  check(rejected,"outside-fiber policy");
  return {status:"PASS",evidence:"finite_enumeration_only",matrices,fiberCases,policies,coverCases,
          disjoint,triple:{pairwiseIntersections:true,commonIntersection:false,minimumLabels:minLabels(triple),bestSharedSuccess:2/3},
          nativeScored:0};
}
if(typeof process!=="undefined"&&process.versions?.node)console.log(JSON.stringify(selftest(),null,2));
