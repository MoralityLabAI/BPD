// SDA-BPD-01: development-only synthetic associative recall. Node >=18; no dependencies.
// Usage: node pilot.mjs > receipt.json
// Float64 arithmetic; memory is logical scalar counts, not measured process RAM.
function campaign() {
  "use strict";
  const D=32, B=4, W=96, Q=128, ROOTS=24, A=Math.floor((D*D-D*B)/(2*D+3)), AO=Math.floor(D*D/(2*D+3));
  function rng(seed) {let x=seed>>>0;return ()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)/4294967296;};}
  const vec=(n,r)=>Array.from({length:n},()=>2*r()-1);
  const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
  const unit=x=>{const n=Math.sqrt(dot(x,x));return x.map(v=>v/n);};
  const diff=(a,b)=>a.map((x,i)=>x-b[i]);
  const shuffle=(a,r)=>{a=a.slice();for(let i=a.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]];}return a;};
  const blocks=(width,order=Array.from({length:D},(_,i)=>i))=>Array.from({length:D/width},(_,i)=>order.slice(i*width,(i+1)*width));
  const normal=blocks(B), mixed=[...blocks(2),...blocks(2,Array.from({length:D},(_,i)=>(i+1)%D))];
  function core(groups){
    const cells=groups.map(g=>new Float64Array(g.length*g.length));
    function read(k){const y=Array(D).fill(0);groups.forEach((g,p)=>{for(let i=0;i<g.length;i++)for(let j=0;j<g.length;j++)y[g[j]]+=k[g[i]]*cells[p][i*g.length+j];});return y;}
    function write(k,v){
      const e=diff(v,read(k)), dose=Array(D).fill(0);
      groups.forEach(g=>{const n=g.reduce((s,i)=>s+k[i]*k[i],0);for(const j of g)dose[j]+=n;});
      groups.forEach((g,p)=>{for(let i=0;i<g.length;i++)for(let j=0;j<g.length;j++)cells[p][i*g.length+j]+=.8*k[g[i]]*e[g[j]]/Math.max(dose[g[j]],1e-12);});
      return dot(e,e);
    }
    return {read,write};
  }
  function world(seed,regime){
    const r=rng(seed), perm=regime==="block_local"?normal.flatMap(g=>shuffle(g,r)):shuffle(Array.from({length:D},(_,i)=>i),r);
    const signs=Array.from({length:D},()=>r()<.5?-1:1);
    const writes=Array.from({length:W},(_,id)=>{
      const k=unit(vec(D,r)), exceptional=r()<.20, v=exceptional?unit(vec(D,r)):perm.map((p,j)=>signs[j]*k[p]);
      return {id,k,v,p:r()<.20?8:1,exceptional,uniform:r()};
    });
    const shuffled=Array.from({length:4},()=>shuffle(writes.map(w=>w.p),r));
    const total=writes.reduce((s,w)=>s+w.p,0);
    const queries=Array.from({length:Q},()=>{let x=r()*total,id=0;while(id<W-1&&x>=writes[id].p)x-=writes[id++].p;const w=writes[id], exact=r()<.5, noise=unit(vec(D,r));return {id,k:exact?w.k:unit(w.k.map((v,j)=>v+.12*noise[j])),v:w.v,exact,exceptional:w.exceptional};});
    return {writes,queries,shuffled};
  }
  const arms=[
    ["dense",blocks(D),"none",0],["block",normal,"none",0],
    ["uniform",normal,"uniform",A],["recency",normal,"recency",A],
    ["residual",normal,"residual",A],["policy",normal,"policy",A],
    ["policy_residual",normal,"policy_residual",A],["mixed_policy_residual",mixed,"policy_residual",A],
    ["archive_only",[],"uniform",AO],["archive_only_policy",[],"policy",AO],
    ...Array.from({length:4},(_,i)=>["sham"+i,normal,"sham"+i,A])
  ];
  function run(w,arm){
    const [name,groups,mode,cap]=arm, c=core(groups), archive=[];
    for(const entry of w.writes){
      const e=c.write(entry.k,entry.v);
      if(cap===0)continue;
      let score=entry.uniform;
      if(mode==="recency")score=entry.id;
      if(mode==="residual")score=e;
      if(mode==="policy")score=entry.p;
      if(mode==="policy_residual")score=entry.p*e;
      if(mode.startsWith("sham"))score=w.shuffled[Number(mode.slice(4))][entry.id]*e;
      archive.push({id:entry.id,k:entry.k,v:entry.v,uniform:entry.uniform,score});
      archive.sort((a,b)=>b.score-a.score||b.uniform-a.uniform);
      if(archive.length>cap)archive.pop();
    }
    let good=0, mse=0, accepted=0, correct=0, exactGood=0, exactN=0, exceptionGood=0, exceptionN=0;
    const outcomes=[];
    for(const q of w.queries){
      let best=null, sim=.85;
      for(const a of archive){const s=dot(q.k,a.k);if(s>sim){sim=s;best=a;}}
      const pred=best?c.read(diff(q.k,best.k)).map((x,j)=>x+best.v[j]):c.read(q.k);
      const e=dot(diff(pred,q.v),diff(pred,q.v)), ok=e<=.25;
      mse+=e;good+=Number(ok);accepted+=Number(!!best);correct+=Number(best?.id===q.id);
      if(q.exact){exactN++;exactGood+=Number(ok);}
      if(q.exceptional){exceptionN++;exceptionGood+=Number(ok);}
      outcomes.push([q.id,Number(q.exact),Number(q.exceptional),Number(ok),e,best?.id??-1]);
    }
    return {good,n:w.queries.length,mse,accepted,correct,exactGood,exactN,exceptionGood,exceptionN,outcomes};
  }
  const roots=[];
  for(let i=0;i<ROOTS;i++){
    const row={id:"sda-dev-"+i,regimes:{}};
    for(const [j,regime] of ["block_local","cross_block"].entries()){
      const w=world(0x4a17b3+i*15485863+j*32452843,regime);
      row.regimes[regime]=Object.fromEntries(arms.map(a=>[a[0],run(w,a)]));
    }
    roots.push(row);
  }
  const pilot=roots.map(r=>{
    const score=a=>Object.values(r.regimes).reduce((s,v)=>s+v[a].good,0)/(2*Q);
    return {unit_id:r.id,paired_effect:String(score("policy_residual")-score("residual")),sham_effects:Array.from({length:4},(_,i)=>String(score("sham"+i)-score("residual")))};
  });
  const preflight={schema_version:1,experiment_id:"SDA-BPD-01",independent_unit:"fresh synthetic generator root, two correlated regimes per root",alpha:"0.05",scientific_min_effect:"0.08",target_effect:"0.15",measurement_resolution:String(1/(2*Q)),sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:1,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:true,pilot};
  const summary={};
  for(const regime of ["block_local","cross_block"]){
    summary[regime]={};
    for(const [name,groups,mode,cap] of arms){
      const rows=roots.map(r=>r.regimes[regime][name]), sum=k=>rows.reduce((s,x)=>s+x[k],0);
      summary[regime][name]={success:sum("good")/sum("n"),nmse:sum("mse")/sum("n"),archive_hit:sum("correct")/sum("n"),accepted:sum("accepted")/sum("n"),exception_success:sum("exceptionGood")/sum("exceptionN"),exact_success:sum("exactGood")/sum("exactN"),logical_words:groups.reduce((s,g)=>s+g.length*g.length,0)+cap*(2*D+3),capacity:cap};
    }
  }
  return {schema:"sda-bpd-01-dev-v1",constants:{D,B,W,Q,ROOTS,A,AO},summary,preflight,roots};
}
console.log(JSON.stringify(campaign(), null, 2));
