"use strict";
const fs=require("node:fs"),path=require("node:path");
function diagnostic(source,tables){
 const assert=(v,m)=>{if(!v)throw Error(m)},anchor="return{run,configs};";
 assert(source.split(anchor).length===2,"export anchor");
 const l=new Function(source.split("\nif(require.main")[0].replace(anchor,"return{configs,model,generators,family,directTwo,mask,choose,comb};")+"\nreturn library();")();
 const out=[];
 for(const t of tables){
  const cfg=l.configs.find(x=>x[0]===t.result.name),m=l.model(cfg),gens=l.generators(m,cfg[4]),map=new Map(t.result.packed),A=m.A,rank=h=>{let s=h.length===0?0:l.comb(A+h.length-1,h.length-1);for(let i=0;i<h.length;i++)s+=l.comb(h[i]+i,i+1);return s};
  const lookup=h=>{const key=rank(h),queue=[{h,map:m.order}],seen=new Set([key]);let best=key,bm=m.order,edges=0;
    for(let j=0;j<queue.length;j++){const x=queue[j];for(const g of gens){const z=x.h.map(a=>g.codes[a]).sort((a,b)=>a-b),id=rank(z);edges++;if(seen.has(id))continue;seen.add(id);const nm=x.map.map(q=>g.qm[q]);queue.push({h:z,map:nm});if(id<best){best=id;bm=nm}}}
    const mask=map.get(best);assert(mask!==undefined,"missing");for(let q=0;q<m.Q;q++)if(mask&(1<<bm[q]))return {q,visited:queue.length,edges};throw Error("mask")};
  const rows=Array.from({length:64},(_,i)=>l.family({m},193001+i,m.h-2)),dense=h=>parseInt(t.result.dense.slice(rank(h)*2,rank(h)*2+2),16),cache=new Map(),direct=x=>l.choose(l.mask(l.directTwo(m,x.p))),key=x=>x.h.join(",");
  let cold=Date.now(),hits=0,misses=0,checksum=0;const receipts=[];
  for(const x of rows){const k=key(x);if(cache.has(k))hits++;else{cache.set(k,direct(x));misses++}const q=cache.get(k),p=lookup(x.h);assert(q===p.q&&q===dense(x.h),"standalone parity");checksum+=q;receipts.push({seed:x.seed,h:x.h,q,orbit:p.visited,edges:p.edges})}
  cold=Date.now()-cold;
  const timing={};
  for(const [name,reps,n,fn] of [["standalonePacked",2,64,x=>lookup(x.h).q],["directTwo",1,8,direct],["warmActionCache",256,64,x=>cache.get(key(x))]]){const times=[],sums=[];for(let b=0;b<3;b++){let s=0;const before=Date.now();for(let i=0;i<reps;i++)for(let j=0;j<n;j++)s+=fn(rows[j]);times.push(Date.now()-before);sums.push(s)}assert(sums.every(x=>x===sums[0]),"timing");timing[name]={timesMs:times,medianMs:times.slice().sort((a,b)=>a-b)[1],queries:reps*n,checksum:sums[0]}}
  out.push({name:m.name,cache:{hits,misses,coldBatchMs:cold,checksum,actionDataBytes:misses,idealRankAndActionBytes:5*misses},timing,receipts});
 }
 return{scope:"Exposed-data diagnostic, no new independent roots or gate changes. Standalone packed orbit lookup holds only packed Map, generators and current orbit, no dense history or rank-index array. Dense reference used only outside timed paths. Direct two-step evaluates normalized child posterior without reconstructing history. Warm action cache is filled on the same 64 states; not held-out generalization, excludes runtime map overhead. Cold batch includes standalone comparison and receipt construction.",workloads:out}
}
const read=n=>fs.readFileSync(path.join(__dirname,n),"utf8");const tables=["U22H3","U23H3","U32H3","U22H4","N23H3"].map(n=>{const a=JSON.parse(read(n+".json"));if(n==="U22H4")a.result.dense=Array.from({length:a.result.denseParts},(_,j)=>read("U22H4_dense_"+j+".hex").trim()).join("");return a});process.stdout.write(JSON.stringify(diagnostic(read("run.cjs"),tables))+"\n");
