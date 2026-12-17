/* Independent truth-table dictionary, version-set and decision audit. */
function audit(d){
const A=(v,m)=>{if(!v)throw Error(m)},seq=n=>Array.from({length:n},(_,i)=>i),sum=a=>a.reduce((s,x)=>s+x,0),eq=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
function parity(v){let p=0;while(v){p^=v&1;v>>>=1}return p}
const bit=(m,x)=>parity(m&x),makeRow=(m,s)=>sum(seq(8).map(x=>(bit(m,x)^s)<<x));
const fs=new Map();function add(rows,narrow){const key=rows.join(",");if(!fs.has(key))fs.set(key,{rows,narrow})}
const ps=seq(16).map(p=>makeRow(p>>1,p&1));
for(const x of ps)add(seq(8).map(()=>x),true);
const gs=[];for(let m=1;m<8;m++)gs.push(seq(8).map(c=>bit(m,c)));
for(let i=0;i<8;i++)for(let j=i+1;j<8;j++)gs.push(seq(8).map(c=>+(c===i||c===j)));
for(const g of gs)for(let p=0;p<16;p++)for(let q=0;q<16;q++)if(p!==q)add(g.map(t=>ps[t?q:p]),true);
const cm=[0,1,2,4];
for(let a=1;a<8;a++)for(let b=a+1;b<8;b++)for(let c=b+1;c<8;c++)for(let i=0;i<8;i++)for(let j=0;j<8;j++)for(let k=0;k<8;k++){
 const ms=[a,b,c],cfg=[i,j,k],rs=seq(8).map(h=>sum(seq(8).map(x=>+(sum(ms.map((m,t)=>bit(m,x)^bit(cm[cfg[t]>>1],h)^(cfg[t]&1)))>=2)<<x)));add(rs,false)
}
const dict=[...fs.values()];A(dict.length===19616&&dict.filter(f=>f.narrow).length===8416,"dictionary");
const vn=["narrow_point_src","broad_point_src","broad_point_qual","broad_union_src","broad_union_qual"];
let fits=0,rows=0,decisions=0,certChecks=0,memberCert=0,memberFalse=0,matched=0,noops=0,qualNarrowed=0,unionRestored=0;
const diffs=[],falseRoots=[],all=[...d.cal,...d.dev],seeds=new Set();
for(const r of all){
 A(!seeds.has(r.seed),"root seed");seeds.add(r.seed);
 A(r.source.length===4&&r.qual.length===2&&r.held.length===2&&new Set([...r.source,...r.qual,...r.held]).size===8&&[...r.source,...r.qual,...r.held].every(x=>x>=0&&x<8),"context split");
 A(r.table.length===8&&r.table.every(x=>Number.isInteger(x)&&x>=0&&x<256),"labels");
 A(r.maps.length>=1&&r.maps.length<=9&&new Set(r.maps.map(x=>JSON.stringify(x))).size===r.maps.length,"map count");
 const v=Object.fromEntries(vn.map(n=>[n,{pairs:0,patterns:new Set()}]));
 function append(n,p){v[n].pairs++;v[n].patterns.add(p)}
 for(const [mi,map] of r.maps.entries()){
  A(map.length===8&&map.every(x=>x.length===8&&x.every(q=>Number.isInteger(q)&&q>=0&&q<8)),"code map");
  // Construct each context's observed-code label constraints, then a whitelist of consistent row masks.
  const accepted=r.source.concat(r.qual).map(c=>{
   let zeros=0,ones=0;for(let x=0;x<8;x++){const m=1<<map[c][x];if(r.table[c]&(1<<x))ones|=m;else zeros|=m}
   return seq(256).map(p=>((p&ones)===ones&&(p&zeros)===0));
  });
  const hp=r.held.map(c=>seq(256).map(p=>sum(map[c].map((z,x)=>((p>>z)&1)<<x))));
  for(const f of dict){fits++;if(!r.source.every((c,i)=>accepted[i][f.rows[c]]))continue;
   const p=hp[0][f.rows[r.held[0]]]|(hp[1][f.rows[r.held[1]]]<<8);
   append("broad_union_src",p);
   if(!mi){append("broad_point_src",p);if(f.narrow)append("narrow_point_src",p)}
   if(r.qual.every((c,i)=>accepted[4+i][f.rows[c]])){append("broad_union_qual",p);if(!mi)append("broad_point_qual",p)}
  }
 }
 const truth=r.table[r.held[0]]|(r.table[r.held[1]]<<8);
 for(const n of vn){const a=v[n],p=[...a.patterns].sort((a,b)=>a-b);A(a.pairs===r.versions[n].pairs&&eq(p,r.versions[n].patterns)&&a.patterns.has(truth)===r.versions[n].truthMember,"version set")}
 const uq=r.versions.broad_union_qual,us=r.versions.broad_union_src,pq=r.versions.broad_point_qual;
 qualNarrowed+=+(uq.patterns.length<us.patterns.length);unionRestored+=+(uq.truthMember&&!pq.truthMember);
 const rs=r.held.flatMap((c,i)=>seq(8).flatMap(x=>seq(2).map(t=>({c,i,x,t}))));A(rs.length===r.n,"denominator");rows+=r.n;
 const m=r.fit.model;A(r.fit.k===[1,3,6,12][r.fit.scores.indexOf(Math.max(...r.fit.scores))]&&m.sel.length===r.fit.k&&m.beta.length===r.fit.k,"OMP selection receipt");
 function pred(c,x){return sum(m.sel.map((p,i)=>m.beta[i]*(1-2*bit(p>>3,c))*(1-2*bit(p&7,r.maps[0][c][x]))))}
 function omp(z){let j=0;const vals=seq(3).map(a=>(2*z.t-1)*pred(z.c,z.x^(1<<a)));for(let a=1;a<3;a++)if(vals[a]>vals[j]+1e-9)j=a;return j}
 for(const [name,s] of Object.entries(r.stats)){
   A(s.choices.length===r.n&&s.certBits.length===r.n,"receipt size");
   const selective=name.endsWith("_selective"),key=selective?name.slice(0,-10):name,version=r.versions[key];let correct=0,rec=0,cor=0,cert=0,falsecert=0;
   for(const [k,z] of rs.entries()){
    const j=Number(s.choices[k]);A(Number.isInteger(j)&&j>=0&&(j<3||j===3&&(selective||name==="noop")),"action dose");
    let promised=false;
    if(version){
      const ps=version.patterns,counts=seq(3).map(a=>ps.filter(p=>((p>>(8*z.i+(z.x^(1<<a))))&1)===z.t).length);
      const best=counts.indexOf(Math.max(...counts));promised=ps.length>0&&counts[best]===ps.length;
      const expected=selective&&!promised?3:ps.length?best:omp(z);A(j===expected,"policy ranking");certChecks++;
    }else if(name==="omp")A(j===omp(z),"OMP action");
    else if(name==="noop")A(j===3,"no-op");
    const pre=((r.table[z.c]>>z.x)&1)===z.t,post=((r.table[z.c]>>(j===3?z.x:z.x^(1<<j)))&1)===z.t;
    if(name==="oracle")A(post||seq(3).every(a=>((r.table[z.c]>>(z.x^(1<<a)))&1)!==z.t),"oracle ceiling");
    A(s.certBits[k]===(promised?"1":"0"),"certificate flag");
    correct+=+post;rec+=+(!pre&&post);cor+=+(pre&&!post);cert+=+promised;falsecert+=+(promised&&!post);decisions++;if(j===3)noops++;else matched++;
    if(version?.truthMember&&promised){memberCert++;memberFalse+=+!post;A(post,"conditional soundness")}
   }
   A(correct===s.correct&&rec===s.recovered&&cor===s.corrupted&&cert===s.certified&&falsecert===s.falsecert,"outcome recount");
 }
 if(r.stats.broad_union_qual.falsecert)falseRoots.push({id:r.id,family:r.family,severity:r.severity,truthMember:uq.truthMember,falsecert:r.stats.broad_union_qual.falsecert,certified:r.stats.broad_union_qual.certified});
 if(r.id.startsWith("fiber04-dev-")){const delta=r.stats.broad_union_qual.correct-r.stats.omp.correct;diffs.push(delta);const p=d.pilot.pilot[diffs.length-1];A(p.unit_id===r.id&&p.paired_effect===delta+"/32","pilot");for(let j=0;j<4;j++)A(p.sham_effects[j]===(r.stats["random"+2*j].correct-r.stats["random"+(2*j+1)].correct)+"/32","sham")}
}
const issued=d.cal.filter(r=>r.stats.broad_union_qual.certified>0),failed=issued.filter(r=>r.stats.broad_union_qual.falsecert>0);
A(issued.length===d.gate.issuingRoots&&failed.length===d.gate.failureRoots&&sum(d.cal.map(r=>r.stats.broad_union_qual.certified))/(64*32)===d.gate.meanCoverage,"risk gate counts");
return {roots:all.length,calibrationRoots:d.cal.length,developmentRoots:d.dev.length,cases:rows,arms:Object.keys(d.dev[0].stats).length,sourceFitChecks:fits,decisions,matched,noops,certChecks,memberCert,memberFalse,qualNarrowed,unionRestored,falseRoots,positive:diffs.filter(x=>x>0).length,negative:diffs.filter(x=>x<0).length,ties:diffs.filter(x=>x===0).length,calibrationIssuers:issued.length,calibrationFailures:failed.length};
}
if(typeof require!=='undefined'&&require.main===module){const fs=require('node:fs');process.stdout.write(JSON.stringify(audit(JSON.parse(fs.readFileSync(process.argv[2]||'receipt.json','utf8'))),null,2)+'\n');}
