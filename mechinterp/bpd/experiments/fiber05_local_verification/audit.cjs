/* Independent BigInt certificate, geometry, query, and outcome audit. */
function audit(roots){
"use strict";
const H=8,S=64,Q=65536,E=1024,BI=88,VI=96,CI=112,seq=n=>Array.from({length:n},(_,i)=>i),A=(x,m)=>{if(!x)throw Error(m)},sum=a=>a.reduce((s,v)=>s+v,0),dot=(a,b)=>sum(a.map((v,i)=>v*b[i])),norm=a=>Math.sqrt(dot(a,a)),distance=(a,b)=>Math.max(...a.map((v,i)=>Math.abs(v-b[i]))),eq=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
const bit=(x,i)=>1-2*((x>>i)&1),chi=(m,x)=>{let z=m&x,p=1;for(;z;z&=z-1)p=-p;return p};
const out={roots:roots.length,cases:0,candidates:0,decisions:0,forcedEdits:0,noops:0,certificateChecks:0,queryChecks:0,queryRankingChecks:0,anchorBoundChecks:0,verifiedTransfers:0,sourceProbes:0,cleanCorrect:0,oracleCorrect:0,primaryCorrect:0,baselineCorrect:0,positive:0,negative:0,ties:0,targeted:{certificates:0,transferred:0,transferWithoutPositiveQueriedCenter:0,centerOnly:0,probes:0,interval:0,issuingRoots:0,failedRoots:0,queryDifferentGroups:0},maxRadiusError:0,maxDoseError:0};
const seen=new Set();
for(const r of roots){
 A(!seen.has(r.seed),"duplicate seed");seen.add(r.seed);
 const w=r.weights.map(BigInt),input=[...r.split.train,...r.split.source,...r.split.dev];
 A(w.length===114&&r.weights.every(v=>Number.isSafeInteger(v)&&Math.abs(v)<=192),"quantized parameters");
 A(input.length===512&&new Set(input).size===512&&input.every(x=>x>=0&&x<512)&&r.split.train.length===320&&r.split.source.length===128&&r.split.dev.length===64,"split");
 A(/^[01]{512}$/.test(r.labels),"labels");
 function interval(center,den,suffix,steps,radius=0){
   let lo=center.map(x=>BigInt(x)-BigInt(radius)),hi=center.map(x=>BigInt(x)+BigInt(radius)),d=BigInt(den);
   for(let t=0;t<steps;t++){
     const nextLo=[],nextHi=[];
     for(let j=0;j<H;j++){
       let l=w[BI+j]*d;
       for(let k=0;k<3;k++)l+=w[64+3*j+k]*BigInt(bit(suffix,3*t+k))*d;
       let u=l;
       for(let k=0;k<H;k++){const a=w[8*j+k];if(a<0n){l+=a*hi[k];u+=a*lo[k]}else{l+=a*lo[k];u+=a*hi[k]}}
       nextLo.push((l<0n?0n:l)+16n*d);nextHi.push((u<0n?0n:u)+16n*d);
     }
     lo=nextLo;hi=nextHi;d*=64n;
   }
   let l=(w[CI+1]-w[CI])*d,u=l;
   for(let k=0;k<H;k++){const a=w[VI+8+k]-w[VI+k];if(a<0n){l+=a*hi[k];u+=a*lo[k]}else{l+=a*lo[k];u+=a*hi[k]}}
   return [l,u];
 }
 const exact=(c,s)=>{const [l,h]=interval(c,Q,s,2);A(l===h,"exact point");return Number(l)};
 const cert=(c,s,t,rad)=>{const [l,h]=interval(c,Q,s,2,rad);return t?l>0n:h<0n};
 const pre=seq(8).map(x=>seq(8).map(j=>Math.max(0,r.weights[BI+j]+sum(seq(3).map(k=>r.weights[64+3*j+k]*bit(x,k))))/S+.25));
 for(let x=0;x<8;x++){
   const h=pre[x],n=norm(h),expected=[];
   for(let j=0;j<8;j++)if(j!==x){
     const d=pre[j].map((v,k)=>v-h[k]*dot(pre[j],h)/(n*n)),dn=norm(d);if(dn<1e-9)continue;
     const c=h.map((v,k)=>Math.round((.8*v+.6*n*d[k]/dn)*Q));
     if(!expected.some(z=>distance(z.c,c)===0))expected.push({j,c});
   }
   // Floating expression order differs slightly; exact integer grid is the invariant.
   A(eq(expected,r.prefixCenters[x]),"candidate reconstruction");
   for(const z of expected){const v=z.c.map(a=>a/Q),e=Math.abs(norm(v)-n),f=Math.abs(norm(v.map((a,k)=>a-h[k]))-Math.sqrt(.4)*n);out.maxRadiusError=Math.max(out.maxRadiusError,e);out.maxDoseError=Math.max(out.maxDoseError,f);A(e<.00005&&f<.00005,"physical dose")}
 }
 const fit=r.fit,code=(c,s)=>s*8+sum(fit.axes.map((j,k)=>c[j]/Q<fit.mean[j]?1<<k:0)),predict=(c,s)=>sum(fit.model.sel.map((v,i)=>fit.model.beta[i]*chi(v,code(c,s))));
 A(fit.k===[1,3,6,12][fit.errors.indexOf(Math.min(...fit.errors))],"source k selection");
 const groups=new Map();
 for(const [i,a] of r.audits.entries()){
   const x=r.split.dev[i],t=Number(r.labels[x]),s=x>>3,cs=r.prefixCenters[x&7],m=interval(Array(8).fill(0),1,x,3);
   A(m[0]===m[1]&&a.x===x&&a.t===t&&a.pre===+(m[0]>0n)&&a.eligible===(cs.length>=2),"clean outcome");
   A(a.candidates.length===cs.length,"candidate count");
   for(let j=0;j<cs.length;j++){A(a.candidates[j].j===cs[j].j&&a.candidates[j].m===exact(cs[j].c,s),"candidate exact margin");out.candidates++}
   if(a.eligible){const key=2*s+t;if(!groups.has(key))groups.set(key,[]);groups.get(key).push(i)}
 }
 A(r.audits.length===64&&r.n===64&&r.groups===groups.size&&r.preCorrect===r.audits.filter(a=>a.pre===a.t).length,"root count");
 A(r.sourceProbes===sum(r.split.source.map(x=>r.prefixCenters[x&7].length)),"source budget");
 out.cases+=64;out.sourceProbes+=r.sourceProbes;out.cleanCorrect+=r.preCorrect;
 const decisions={};for(const name of Object.keys(r.stats))decisions[name]={choices:Array(64).fill(-1),cert:Array(64).fill(0),centerCert:Array(64).fill(0),transfer:Array(64).fill(0),probes:0,interval:0};
 const queryNames=["targeted","omp_query",...seq(8).map(i=>"random"+i)];
 for(const [g,[key,indices]] of [...groups.entries()].entries()){
  const s=key>>1,t=key&1,sign=2*t-1,pool=[],byCase={};
  for(const i of indices){byCase[i]=[];for(const [j,z] of r.prefixCenters[r.audits[i].x&7].entries()){
   let p=pool.findIndex(a=>distance(a.c,z.c)===0);if(p<0){p=pool.length;pool.push({c:z.c,pred:predict(z.c,s)})}byCase[i].push([p,j])
  }}
  const max=E+Math.max(...pool.flatMap(a=>pool.map(b=>distance(a.c,b.c))));
  const offers=(p,rad,i)=>byCase[i].filter(([q])=>distance(pool[p].c,pool[q].c)+E<=rad);
  for(const name of queryNames){
   const tr=r.stats[name].traces[g],d=decisions[name],used=new Set(),cov=new Map(),observed=[];
   A(tr.key===key&&eq(tr.indices,indices)&&tr.pool===pool.length&&tr.observed.length===Math.min(2,pool.length),"probe budget or group");
   for(const p of tr.observed){
    A(Number.isInteger(p.p)&&p.p>=0&&p.p<pool.length&&!used.has(p.p),"unique probe");
    if(name==="targeted"||name==="omp_query"){
      let best=-1,bestCov=-1,bestMargin=-Infinity;
      for(const q of seq(pool.length).filter(q=>!used.has(q))){
       const m=sign*pool[q].pred,rad=fit.L>0?Math.max(-1,Math.floor(Q*m/fit.L)):(m>0?max:-1);
       const c=name==="targeted"?indices.filter(i=>!cov.has(i)&&offers(q,rad,i).length).length:+indices.some(i=>!cov.has(i)&&byCase[i].some(([v])=>v===q));
       if(c>bestCov||c===bestCov&&m>bestMargin+1e-9){best=q;bestCov=c;bestMargin=m}
      }
      A(best===p.p,"query ranking");out.queryRankingChecks++;
    }
    used.add(p.p);observed.push(p);out.queryChecks++;d.probes++;
    A(p.m===exact(pool[p.p].c,s),"queried exact margin");
    if(sign*p.m<=0)A(p.r===-1&&p.checks===0,"negative anchor");
    else{
      let lo=0,hi=max+1,k=0;
      while(hi-lo>1){const m=Math.floor((lo+hi)/2);k++;out.anchorBoundChecks++;if(cert(pool[p.p].c,s,t,m))lo=m;else hi=m}
      A(p.r===lo&&p.checks===k,"maximal interval proof");
    }
    d.interval+=p.checks;
    for(const i of indices)for(const [q,j] of offers(p.p,p.r,i)){
      const slack=p.r-distance(pool[p.p].c,pool[q].c)-E;if(!cov.has(i)||slack>cov.get(i).slack)cov.set(i,{j,slack})
    }
   }
   for(const i of indices){
    const a=byCase[i],c=cov.get(i),known=observed.filter(p=>sign*p.m>0&&a.some(([q])=>q===p.p)).sort((a,b)=>sign*(b.m-a.m)||a.p-b.p)[0];
    const fallback=a.reduce((u,v)=>sign*pool[v[0]].pred>sign*pool[u[0]].pred+1e-9?v:u)[1];
    const j=c?c.j:known?a.find(([q])=>q===known.p)[1]:fallback;
    const q=a.find(([_,k])=>k===j)[0],transfer=+!!c*+!used.has(q);
    d.choices[i]=j;d.cert[i]=+!!c;d.centerCert[i]=+!!known;d.transfer[i]=transfer;
    if(name==="targeted"||name==="omp_query"){
     const v=decisions[name==="targeted"?"targeted_selective":"omp_selective"];v.choices[i]=c?j:-1;v.cert[i]=+!!c;v.centerCert[i]=+!!known;v.transfer[i]=transfer;
     if(name==="targeted"){decisions.targeted_point.choices[i]=known?a.find(([q])=>q===known.p)[1]:-1;decisions.targeted_point.centerCert[i]=+!!known;
      out.targeted.transferWithoutPositiveQueriedCenter+=+(!!c&&!known);out.targeted.centerOnly+=+(!c&&!!known)}
    }
   }
  }
  out.targeted.queryDifferentGroups+=+!eq(r.stats.targeted.traces[g].observed.map(p=>p.p),r.stats.omp_query.traces[g].observed.map(p=>p.p));
  for(const i of indices){
    decisions.omp_zero.choices[i]=byCase[i].reduce((u,v)=>sign*pool[v[0]].pred>sign*pool[u[0]].pred+1e-9?v:u)[1];
    const cs=r.audits[i].candidates;
    decisions.oracle.choices[i]=seq(cs.length).reduce((a,b)=>sign*cs[b].m>sign*cs[a].m?b:a);
  }
 }
 for(const [name,s] of Object.entries(r.stats)){
  const d=decisions[name];A(eq(d.choices,s.choices)&&eq(d.cert,s.cert)&&eq(d.centerCert,s.centerCert)&&d.probes===s.probes&&d.interval===s.interval,"policy receipt");
  let correct=0,recovered=0,corrupted=0,edits=0,certificates=0,falsecert=0;
  for(const [i,a] of r.audits.entries()){
    const j=d.choices[i],y=j<0?a.pre:+(a.candidates[j].m>0),ok=y===a.t,before=a.pre===a.t;
    correct+=+ok;recovered+=+(!before&&ok);corrupted+=+(before&&!ok);edits+=+(j>=0);out.decisions++;if(j>=0)out.forcedEdits++;else out.noops++;
    if(d.cert[i]){A(j>=0&&cert(r.prefixCenters[a.x&7][j].c,a.x>>3,a.t,E),"independent BigInt epsilon proof");out.certificateChecks++;certificates++;falsecert+=+!ok}
  }
  const transferred=sum(d.transfer);A(correct===s.correct&&recovered===s.recovered&&corrupted===s.corrupted&&edits===s.edits&&certificates===s.certified&&falsecert===s.falsecert&&sum(d.centerCert)===s.centers&&transferred===s.transferred,"outcome totals");
  out.verifiedTransfers+=transferred;
 }
 const t=r.stats.targeted,b=r.stats.omp_query,o=r.stats.oracle;
 out.primaryCorrect+=t.correct;out.baselineCorrect+=b.correct;out.oracleCorrect+=o.correct;
 const delta=t.correct-b.correct;out[delta>0?"positive":delta<0?"negative":"ties"]++;
 for(const k of ["certificates","transferred","probes","interval"])out.targeted[k]+=k==="certificates"?t.certified:t[k];
 out.targeted.issuingRoots+=+(t.certified>0);out.targeted.failedRoots+=+(t.falsecert>0);
 A(queryNames.every(n=>r.stats[n].probes===t.probes),"matched query counts");
}
return out;
}
if(typeof require!=='undefined'&&require.main===module){const fs=require('node:fs');const roots=process.argv.slice(2).flatMap(p=>JSON.parse(fs.readFileSync(p,'utf8')));process.stdout.write(JSON.stringify(audit(roots),null,2)+'\n');}
