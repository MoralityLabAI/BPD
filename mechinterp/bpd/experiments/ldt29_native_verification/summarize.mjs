/* Analyze archived native timings. No timing thresholds are replay assertions. */
export function summarize(sources){
 const A=(x,m="invalid receipt")=>{if(!x)throw Error(m)},kinds=["sparse_repeat","sparse_fresh","dense_repeat","dense_unique","mixed"],modes=["scalar","avx","byte","packed","support_cold","guard"];
 const median=a=>{const b=a.slice().sort((x,y)=>x-y),n=b.length;A(n>0);return n%2?b[n>>1]:(b[n/2-1]+b[n/2])/2};
 const runs=[],stats=[],rootRows=[];
 for(const src of sources){
  const ls=src.csv.trimEnd().split("\n"),fields=ls.shift().split(","),rows=ls.map(l=>{const x=l.split(",");A(x.length===fields.length,"CSV field count");return Object.fromEntries(fields.map((k,i)=>[k,k==="kind"||k==="mode"?x[i]:Number(x[i])]))});
  A(rows.length===1800,"incomplete run");const keys=new Set();
  let coverage=0,proofs=0;
  for(const r of rows){
   A([8,10].includes(r.m)&&kinds.includes(r.kind)&&modes.includes(r.mode)&&[0,1,2].includes(r.root)&&[0,1,2,3,4].includes(r.trial)&&[0,1].includes(r.warm)&&r.requests===16&&r.cap===src.cap&&r.states===(r.m===8?1697:4521),"unexpected config");
   for(const k of fields)if(k!=="kind"&&k!=="mode")A(Number.isFinite(r[k])&&r[k]>=0,"nonfinite or negative field "+k);
   const key=[r.m,r.kind,r.mode,r.root,r.trial,r.warm].join("/");A(!keys.has(key),"duplicate "+key);keys.add(key);
   A(r.peak_payload_bound<=r.cap,"payload overflow");A(r.cache_live_requested_bytes<=r.cache_peak_requested_bytes,"live exceeds peak");
   A(r.proof_us<=r.verify_us+1e-6,"proof time exceeds verify");
   if(r.warm===0)A(r.prime_us===0);
   r.cold_per=(r.init_us+r.verify_us+r.teardown_us)/r.requests;
   r.timed_per=r.verify_us/r.requests;
   r.prime_per=r.prime_us/r.requests;
   r.two_pass_per=(r.init_us+r.prime_us+r.verify_us+r.teardown_us)/((r.warm+1)*r.requests);
   r.proof_per=r.proof_us/r.requests;
   r.build_per=r.build_us/r.requests;
   r.pattern_per=r.pattern_us/r.requests;
   coverage+=r.requests*r.states*(r.warm+1);proofs+=r.requests*(r.warm+1);
  }
  A(coverage===134308800&&proofs===43200,"count mismatch");
  runs.push({filename:src.filename,cap:src.cap,sha256:src.sha256,git_blob:src.blob,rows:rows.length,coverage_comparisons:coverage,complete_proof_checks:proofs,check_counts_derived_from_rows:true});
  const fields2=["cold_per","timed_per","prime_per","two_pass_per","proof_per","build_per","pattern_per","cache_peak_requested_bytes","cache_live_requested_bytes","peak_payload_bound","hits","misses","pattern_hits","pattern_misses","direct_functions","support_functions","allocations","column_builds"];
  for(const m of [8,10])for(const kind of kinds)for(const warm of [0,1])for(const mode of modes){
   const rs=[];for(const root of [0,1,2]){
    const a=rows.filter(r=>r.m===m&&r.kind===kind&&r.warm===warm&&r.mode===mode&&r.root===root);A(a.length===5,"missing trials");
    const med=Object.fromEntries(fields2.map(f=>[f,median(a.map(r=>r[f]))]));
    const row={cap:src.cap,m,kind,warm,mode,root,...med};rs.push(row);rootRows.push(row)
   }
   const med=Object.fromEntries(fields2.map(f=>[f,median(rs.map(r=>r[f]))]));
   const field=warm?"timed_per":"cold_per";
   stats.push({cap:src.cap,m,kind,warm,mode,...med,latency_us:med[field],min_root_us:Math.min(...rs.map(r=>r[field])),max_root_us:Math.max(...rs.map(r=>r[field]))});
  }
 }
 return {runs,stats,rootMedians:rootRows,checks:{rows:runs.reduce((a,r)=>a+r.rows,0),coverage:runs.reduce((a,r)=>a+r.coverage_comparisons,0),proofs:runs.reduce((a,r)=>a+r.complete_proof_checks,0)}}
}
