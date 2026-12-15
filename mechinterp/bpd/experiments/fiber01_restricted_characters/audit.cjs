/* Independent receipt accounting, no policy fitting. */
function audit(d){
  let checked=0,rows=0;
  const assert=(v,m)=>{if(!v)throw Error(m)};
  const arms=Object.keys(d.roots[0].stats);
  for(const [i,r] of d.roots.entries()){
    assert(r.id==="fiber01-dev-"+i,"root index");
    const cases=[];
    for(let c=0;c<4;c++){
      const xs=r.split[c], seen=new Set(xs);
      assert(xs.length===64&&seen.size===64&&xs.every(x=>Number.isInteger(x)&&x>=0&&x<64),"partition");
      assert(/^[01]{64}$/.test(r.table[c]),"table");
      const dev=new Set(xs.slice(32));
      for(let x=0;x<64;x++){
        if(!dev.has(x))continue;
        const allowed=[];for(let j=0;j<6;j++)if(dev.has(x^(1<<j)))allowed.push(j);
        if(allowed.length<2)continue;
        cases.push([c,x,0,allowed],[c,x,1,allowed]);
      }
    }
    assert(cases.length===r.n&&r.clean*2===r.n&&r.excluded_states===128-r.n/2,"denominator");
    rows+=r.n;
    for(const arm of arms){
      const a=r.stats[arm];assert(a.choices.length===cases.length,"choice count");
      let correct=0,recovered=0,corrupted=0;
      for(let k=0;k<cases.length;k++){
        const [c,x,target,allowed]=cases[k],j=Number(a.choices[k]);
        assert(allowed.includes(j),"illegal action");
        const pre=Number(r.table[c][x])===target,post=Number(r.table[c][x^(1<<j)])===target;
        correct+=+post;recovered+=+(!pre&&post);corrupted+=+(pre&&!post);checked++;
        if(arm==="oracle")assert(post||allowed.every(b=>Number(r.table[c][x^(1<<b)])!==target),"oracle");
      }
      assert(correct===a.correct&&recovered===a.recovered&&corrupted===a.corrupted,"receipt mismatch");
    }
    const p=d.pilot.pilot[i];assert(p.unit_id===r.id&&p.paired_effect===(r.stats.fiber3.correct-r.stats.baseline_cv.correct)+"/"+r.n,"primary");
    for(let j=0;j<4;j++)assert(p.sham_effects[j]===(r.stats["random_a"+j].correct-r.stats["random_b"+j].correct)+"/"+r.n,"sham");
    const max=Math.max(...Object.values(r.cv.totals));assert(r.cv.totals[r.cv.winner]===max,"selection receipt");
  }
  assert(rows===d.summary.cases,"total");
  return {roots:d.roots.length,cases:rows,actions_recomputed:checked,arms:arms.length,pilot_rows_verified:d.pilot.pilot.length,oracle_checked:true};
}
if(typeof require!=='undefined'&&require.main===module){const fs=require('node:fs');const d=JSON.parse(fs.readFileSync(process.argv[2]||'receipt.json','utf8'));process.stdout.write(JSON.stringify(audit(d),null,2)+'\n');}
