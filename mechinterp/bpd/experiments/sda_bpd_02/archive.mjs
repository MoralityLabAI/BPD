// Node >=18; development only. Run: node archive.mjs > archive_full.json
function archiveCampaign() {
  const D=32,B=4,G=8,W=128,Q=64,R=64,H=256,CAP=13,AO=15;
  function rng(seed){let x=seed>>>0||1;return ()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)/4294967296;};}
  const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
  const unit=x=>{const n=Math.sqrt(dot(x,x));return x.map(v=>v/n);};
  const vec=r=>unit(Array.from({length:D},()=>2*r()-1));
  const sub=(a,b)=>a.map((x,i)=>x-b[i]);
  const mse=(a,b)=>dot(sub(a,b),sub(a,b));
  function shuffle(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]];}return a;}
  function draw(a,r){let x=r()*a.reduce((s,v)=>s+v,0);for(let i=0;i<a.length;i++){x-=a[i];if(x<0)return i;}return a.length-1;}
  const ids=Array.from({length:D},(_,i)=>i);
  const blocks=b=>Array.from({length:D/b},(_,i)=>ids.slice(i*b,i*b+b));
  function world(seed,cross,shift){
    const r=rng(seed);
    const perm=cross?shuffle(ids,r):blocks(B).flatMap(g=>shuffle(g,r));
    const signs=ids.map(()=>r()<.5?-1:1);
    const order=shuffle(Array.from({length:G},(_,i)=>i),r);
    const old=Array(G).fill(1),future=Array(G).fill(1),counts=Array(G).fill(1);
    for(const g of order.slice(0,2))old[g]=8;
    for(const g of order.slice(shift?2:0,shift?4:2))future[g]=8;
    for(let i=0;i<H;i++)counts[draw(old,r)]++;
    const tags=shuffle(Array.from({length:W},(_,i)=>i%G),r);
    const writes=tags.map((g,id)=>{const k=vec(r),exception=r()<.2;return {id,g,k,v:exception?vec(r):perm.map((p,j)=>signs[j]*k[p]),exception,tie:r()};});
    const shams=Array.from({length:4},()=>shuffle(counts,r));
    const weights=writes.map(w=>future[w.g]);
    const queries=Array.from({length:Q},()=>{const w=writes[draw(weights,r)],exact=r()<.5,n=vec(r);return {id:w.id,k:exact?w.k:unit(w.k.map((v,j)=>v+.12*n[j])),v:w.v,exact,exception:w.exception};});
    return {writes,queries,counts,shams,future};
  }
  function delta(groups){
    const mats=groups.map(g=>new Float64Array(g.length*g.length));
    function read(k){const y=Array(D).fill(0);groups.forEach((g,h)=>{const n=g.length,a=mats[h];for(let j=0;j<n;j++)for(let i=0;i<n;i++)y[g[j]]+=a[j*n+i]*k[g[i]];});return y;}
    function write(k,v){const e=sub(v,read(k));groups.forEach((g,h)=>{const n=g.length,a=mats[h],den=1e-12+g.reduce((s,i)=>s+k[i]*k[i],0);for(let j=0;j<n;j++)for(let i=0;i<n;i++)a[j*n+i]+=.8*e[g[j]]*k[g[i]]/den;});return dot(e,e);}
    return {read,write};
  }
  const A=[["dense","none",0,blocks(D)],["block","none",0,blocks(B)],["uniform","uniform",CAP,blocks(B)],["recency","recency",CAP,blocks(B)],["residual","residual",CAP,blocks(B)],["learned","learned",CAP,blocks(B)],["learned_residual","learned_residual",CAP,blocks(B)],["archive_only","learned",AO,[]],["archive_uniform","uniform",AO,[]],["oracle_residual","oracle_residual",CAP,blocks(B)]];
  for(let i=0;i<4;i++)A.push(["sham"+i,"sham"+i,CAP,blocks(B)]);
  function run(w,arm){
    const [name,mode,cap,groups]=arm,c=delta(groups),archive=[];
    for(const a of w.writes){
      const e=c.write(a.k,a.v);if(!cap)continue;let score=a.tie;
      if(mode==="recency")score=a.id;
      if(mode==="residual")score=e;
      if(mode==="learned")score=w.counts[a.g];
      if(mode==="learned_residual")score=w.counts[a.g]*e;
      if(mode==="oracle_residual")score=w.future[a.g]*e;
      if(mode.startsWith("sham"))score=w.shams[Number(mode.slice(4))][a.g]*e;
      archive.push({id:a.id,k:a.k,v:a.v,score,tie:a.tie});
      archive.sort((a,b)=>b.score-a.score||b.tie-a.tie);if(archive.length>cap)archive.pop();
    }
    let good=0,error=0,hit=0,wrong=0,miss=0,missGood=0,exGood=0,exN=0,exactGood=0,exactN=0;
    const bits=[],retrieved=[];
    for(const q of w.queries){
      let best=null,sim=.85;for(const a of archive){const s=dot(q.k,a.k);if(s>sim){best=a;sim=s;}}
      const y=best?c.read(sub(q.k,best.k)).map((x,j)=>x+best.v[j]):c.read(q.k),e=mse(y,q.v),ok=+(e<=.25);
      if(!Number.isFinite(e))throw Error("nonfinite");
      good+=ok;error+=e;hit+=+(best?.id===q.id);wrong+=+(!!best&&best.id!==q.id);miss+=+(!best);missGood+=!best?ok:0;
      exN+=+q.exception;exGood+=q.exception?ok:0;exactN+=+q.exact;exactGood+=q.exact?ok:0;bits.push(ok);retrieved.push(best?.id??-1);
    }
    return {good,error,hit,wrong,miss,missGood,exGood,exN,exactGood,exactN,bits:bits.join(""),retrieved};
  }
  const regs=["local_stable","local_shift","cross_stable","cross_shift"],roots=[];
  for(let i=0;i<R;i++){
    const row={id:"sda02-dev-"+i,regimes:{}};
    for(let j=0;j<regs.length;j++){
      const w=world((0x7293ad11+i*15485863+j*32452843)>>>0,j>=2,j%2===1);
      const results={};for(const arm of A)results[arm[0]]=run(w,arm);
      row.regimes[regs[j]]={counts:w.counts,actual_hot:w.future.map((p,g)=>p===8?g:-1).filter(x=>x>=0),queryIds:w.queries.map(q=>q.id),exact:w.queries.map(q=>+q.exact).join(""),exception:w.queries.map(q=>+q.exception).join(""),arms:results};
    }
    roots.push(row);
  }
  const summary={};
  for(const reg of regs){
    summary[reg]={};
    for(const [name,mode,cap,groups] of A){
      const rows=roots.map(r=>r.regimes[reg].arms[name]),s=k=>rows.reduce((a,b)=>a+b[k],0),n=R*Q;
      summary[reg][name]={success:s("good")/n,nmse:s("error")/n,hit:s("hit")/n,wrong:s("wrong")/n,miss_success:s("miss")?s("missGood")/s("miss"):null,exception_success:s("exGood")/s("exN"),exact_success:s("exactGood")/s("exactN"),logical_words:groups.reduce((s,g)=>s+g.length*g.length,0)+cap*(2*D+3)+(cap?G:0),capacity:cap};
    }
  }
  const pilot=roots.map(r=>{
    const score=a=>regs.reduce((s,k)=>s+r.regimes[k].arms[a].good,0)/(4*Q);
    return {unit_id:r.id,paired_effect:String(score("learned_residual")-score("residual")),sham_effects:Array.from({length:4},(_,i)=>String(score("sham"+i)-score("residual")))};
  });
  const preflight={schema_version:1,experiment_id:"SDA-BPD-02",independent_unit:"synthetic generator root, four nested regimes",alpha:"0.05",scientific_min_effect:"0.08",target_effect:"0.15",measurement_resolution:String(1/(4*Q)),sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:1,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:true,pilot};
  return {schema:"sda-bpd-02-archive-v1",constants:{D,B,G,W,Q,R,H,CAP,AO},summary,preflight,roots};
}
console.log(JSON.stringify(archiveCampaign(),null,2));
