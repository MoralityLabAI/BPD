/* Independent discrete decision audit and exact sparse context alias. */
function audit(d){
 const assert=(v,m)=>{if(!v)throw Error(m)},range=n=>Array.from({length:n},(_,i)=>i);
 const chi=(a,c)=>{let v=a&c,p=0;for(;v;v&=v-1)p^=1;return p?-1:1};
 let aliasChecks=0;
 // Every unseen two-context pair is a coset of a 1D subspace.
 // Split its four-term Walsh indicator into two signed two-term models.
 for(let a=0;a<8;a++)for(let b=a+1;b<8;b++){
   const orth=range(8).filter(m=>chi(m,a^b)===1);assert(orth.length===4,"annihilator");
   for(let c=0;c<8;c++){
     const t=orth.map(m=>chi(m,a)*chi(m,c)),left=t[0]+t[1],right=-t[2]-t[3];
     assert(left-right===((c===a||c===b)?4:0),"sparse context alias");aliasChecks++;
   }
 }
 let cases=0,decisions=0,matched=0,noop=0,maxAxis=0,cvCases=0;const arms=Object.keys(d.roots[0].stats),delta=[];
 for(const [i,r] of d.roots.entries()){
   assert(r.id==="fiber02-dev-"+i,"root id");
   assert(r.source.length===6&&r.held.length===2&&new Set([...r.source,...r.held]).size===8&&[...r.source,...r.held].every(c=>c>=0&&c<8),"context partition");
   assert(r.split.every(s=>s.length===32&&new Set(s).size===32&&s.every(x=>x>=0&&x<32)),"state partition");
   assert(r.table.every(t=>/^[01]{32}$/.test(t)),"truth table");
   function edges(xs){const set=new Set(xs);return xs.reduce((n,x)=>n+range(5).filter(j=>!(x&(1<<j))&&set.has(x^(1<<j))).length,0)}
   const trainE=r.source.reduce((s,c)=>s+edges(r.split[c].slice(0,16)),0),finalE=r.source.reduce((s,c)=>s+edges(r.split[c].slice(0,28)),0);
   assert(trainE===r.source_fit_edges&&finalE===r.source_final_edges&&r.source_fit_states===96&&r.source_final_states===168,"source fit counts");
   let valN=0;for(const c of r.source){const xs=r.split[c].slice(16,28),set=new Set(xs);valN+=2*xs.filter(x=>range(5).filter(j=>set.has(x^(1<<j))).length>=2).length;}
   assert(valN===r.val_n,"calibration denominator");cvCases+=valN;
   const ks=[1,3,6,12];for(const [name,v] of Object.entries(r.valScores)){
      assert(v.scores.length===ks.length&&v.scores.every(s=>Number.isInteger(s)&&s>=0&&s<=valN),"validation scores");
      assert(v.k===ks[v.scores.indexOf(Math.max(...v.scores))],"source k selection");
      const model=r.models[name];assert(model.indices.length===v.k&&model.beta.length===v.k&&model.beta.every(Number.isFinite),"model");
   }
   const base=["joint","pooled","raw"].reduce((a,b)=>Math.max(...r.valScores[b].scores)>Math.max(...r.valScores[a].scores)?b:a);
   assert(base===r.baseline&&JSON.stringify(r.stats.baseline)===JSON.stringify(r.stats[base]),"baseline selection");
   const rows=[];for(const c of r.held)for(let x=0;x<32;x++)for(let t=0;t<2;t++)rows.push([c,x,t]);
   assert(rows.length===r.n,"target count");cases+=r.n;maxAxis=Math.max(maxAxis,r.maxAxisError);
   for(const arm of arms){
      const a=r.stats[arm];assert(a.choices.length===r.n,"choice count");
      let correct=0,recovered=0,corrupted=0;
      for(const [k,[c,x,t]] of rows.entries()){
        const j=Number(a.choices[k]);assert(arm==="noop"?j===5:Number.isInteger(j)&&j>=0&&j<5,"action");
        const pre=Number(r.table[c][x])===t,post=Number(r.table[c][j===5?x:x^(1<<j)])===t;
        correct+=+post;recovered+=+(!pre&&post);corrupted+=+(pre&&!post);decisions++;if(j===5)noop++;else matched++;
        if(arm==="oracle")assert(post||range(5).every(b=>Number(r.table[c][x^(1<<b)])!==t),"oracle");
      }
      assert(correct===a.correct&&recovered===a.recovered&&corrupted===a.corrupted,"outcome accounting");
   }
   const p=d.pilot.pilot[i],diff=r.stats.edge.correct-r.stats.baseline.correct;delta.push(diff);
   assert(p.unit_id===r.id&&p.paired_effect===diff+"/128","primary");
   for(let j=0;j<4;j++)assert(p.sham_effects[j]===(r.stats["random"+(2*j)].correct-r.stats["random"+(2*j+1)].correct)+"/128","sham");
 }
 assert(cases===d.summary.cases&&maxAxis<1e-8,"root accounting and recorded axis fidelity");
 return {roots:d.roots.length,calibration_cases:cvCases,development_cases:cases,arms:arms.length,decisions_recounted:decisions,matched_one_bit_decisions:matched,noop_decisions:noop,alias_checks:aliasChecks,max_recorded_axis_error:maxAxis,positive:delta.filter(x=>x>0).length,negative:delta.filter(x=>x<0).length,ties:delta.filter(x=>x===0).length};
}
if(typeof require!=='undefined'&&require.main===module){const fs=require('node:fs');process.stdout.write(JSON.stringify(audit(JSON.parse(fs.readFileSync(process.argv[2]||'receipt.json','utf8'))),null,2)+'\n');}
