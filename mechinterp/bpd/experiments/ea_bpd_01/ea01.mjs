// EA-BPD-01: synthetic, read-only loop-monitor instrument validation. Node >=18.
// Sources: Anwar et al., arXiv:2609.36316v1; Deckenbach et al., arXiv:2605.28591.
// Run node ea01.mjs > receipt.json. No network, GPU or model training.
function ea01(){
  const assert=(p,m)=>{if(!p)throw Error(m)};
  function rng(seed){let s=seed>>>0||1;return()=>{s^=s<<13;s^=s>>>17;s^=s<<5;return(s>>>0)/4294967296;};}
  const D=12,V=6, roots=128;
  const train=[],dev=[];
  for(let i=0;i<roots;i++){
    const r=rng((0x9e3779b9*(i+1))>>>0), split=i<64?"train":"development", family=`family-${Math.floor(i/16)}`;
    const offset=Array.from({length:D},()=>0.8*(2*r()-1));
    const taskCorrect=r()<0.85;
    const order=[0,1,2,3];
    for(let k=3;k>0;k--){const j=Math.floor(r()*(k+1));[order[k],order[j]]=[order[j],order[k]];}
    for(let c=0;c<4;c++){
      const context=c>>1,latent=c&1,shuffled=order[c]&1;
      const report=r()<(latent?0.30:0.03);
      for(let v=0;v<V;v++){
        const state=offset.map(x=>x+1.2*(2*r()-1));
        // The synthetic signal is known by construction; zero at visit 0.
        const amp=v*0.26*(latent?1:-1);
        state[0]+=1.5*(context?1:-1);state[1]+=amp;state[2]-=amp;state[3]+=0.5*amp;
        const row={root:`r${i}`,family,split,case:c,visit:v,assigned_context:context,synthetic_latent:latent,shuffled,report,task_correct:taskCorrect,state};
        (split==="train"?train:dev).push(row);
      }
    }
  }
  const norm=a=>Math.sqrt(a.reduce((s,x)=>s+x*x,0));
  const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
  function fit(rows,label){
    const means=[Array(D).fill(0),Array(D).fill(0)],counts=[0,0];
    for(const row of rows){const y=row[label];counts[y]++;row.state.forEach((x,j)=>means[y][j]+=x);}
    for(let y=0;y<2;y++)means[y]=means[y].map(x=>x/counts[y]);
    const raw=means[1].map((x,j)=>x-means[0][j]),n=norm(raw);
    assert(n>0,"degenerate probe");
    const w=raw.map(x=>x/n),bias=dot(w,means[0].map((x,j)=>(x+means[1][j])/2));
    return {w,bias};
  }
  const predict=(p,row)=>+(dot(p.w,row.state)>=p.bias);
  function metric(rows,fn){
    const m={tp:0,tn:0,fp:0,fn:0};
    for(const row of rows){const y=row.synthetic_latent,p=+fn(row);m[y?(p?"tp":"fn"):(p?"fp":"tn")]++;}
    return {...m,balanced_accuracy:(m.tp/(m.tp+m.fn)+m.tn/(m.tn+m.fp))/2,sensitivity:m.tp/(m.tp+m.fn),specificity:m.tn/(m.tn+m.fp)};
  }
  const familySet=rows=>new Set(rows.map(r=>r.family));
  const rootSet=rows=>new Set(rows.map(r=>r.root));
  assert([...familySet(train)].every(f=>!familySet(dev).has(f)),"family leakage");
  assert([...rootSet(train)].every(f=>!rootSet(dev).has(f)),"root leakage");
  assert(train.length===1536&&dev.length===1536,"unexpected rows");
  const visits=[];
  for(let v=0;v<V;v++){
    const t=train.filter(r=>r.visit===v),d=dev.filter(r=>r.visit===v);
    const probe=fit(t,"synthetic_latent"),sham=fit(t,"shuffled");
    const scores={probe:metric(d,r=>predict(probe,r)),shuffled:metric(d,r=>predict(sham,r)),surface:metric(d,r=>r.assigned_context),report:metric(d,r=>r.report)};
    const paired=[];
    for(const root of rootSet(d)){
      const q=d.filter(r=>r.root===root);
      paired.push({root,probe_correct:q.filter(r=>predict(probe,r)===r.synthetic_latent).length/4,shuffled_correct:q.filter(r=>predict(sham,r)===r.synthetic_latent).length/4});
    }
    visits.push({visit:v,scores,probe,sham,paired});
  }
  assert(visits.every(v=>v.scores.surface.balanced_accuracy===0.5),"surface baseline");
  assert(visits[5].scores.probe.balanced_accuracy>0.85,"known synthetic signal not recovered");
  assert(visits[0].scores.probe.balanced_accuracy<0.65,"unexpected null signal");
  assert(visits[5].scores.probe.balanced_accuracy>visits[5].scores.shuffled.balanced_accuracy+0.2,"shuffled control");
  const primary=visits[5],effects=primary.paired.map(x=>x.probe_correct-x.shuffled_correct),mean=effects.reduce((a,b)=>a+b,0)/effects.length;
  // Whole-root resampling, purely descriptive synthetic fixture.
  const r=rng(78219),bs=[];
  for(let k=0;k<2000;k++){let s=0;for(let j=0;j<effects.length;j++)s+=effects[Math.floor(r()*effects.length)];bs.push(s/effects.length);}
  bs.sort((a,b)=>a-b);
  return {schema:"ea-bpd-01/v1",evidence_class:"synthetic instrument validation only",unit:"generated root",train_roots:64,development_roots:64,rows:train.length+dev.length,visits,primary_visit:5,primary_contrast:"synthetic probe minus shuffled-label probe balanced accuracy",root_mean_effect:mean,descriptive_root_bootstrap_95:[bs[50],bs[1949]],task_accuracy:dev.filter(x=>x.visit===5&&x.task_correct).length/256,scientific_causal_effect:null,physical_dose:null,matched_physical_sham_floor:null,evalmath_verdict:"PILOT_ONLY: native root effects and physical shams unavailable; preflight not executed",confirmation:"SEALED: no confirmation roots generated",checks:{split_disjoint:true,known_signal_recovered:true,null_visit_checked:true,shuffled_control_checked:true},limitations:["Latent label is injected synthetic ground truth; no native belief label or model activation measured.","Task score and report process are simulated and cannot demonstrate behavior preservation or faithful introspection.","All visit sweeps exploratory except the preselected fixture visit 5; no native causal claim."]};
}
// Amendment: a shuffled-label fit can recover the same planted axis with reversed sign.
const result = ea01();
result.raw_signed_comparator_invalid = {
  root_mean_effect: result.root_mean_effect,
  descriptive_root_bootstrap_95: result.descriptive_root_bootstrap_95,
  reason: "A reversed shuffled probe detects the planted axis; signed accuracy exaggerates separation."
};
delete result.root_mean_effect;
delete result.descriptive_root_bootstrap_95;
result.primary_contrast = "No accepted causal or specificity contrast; synthetic recovery diagnostic only";
result.orientation_audit = result.visits.map(v => {
  const p = v.scores.probe.balanced_accuracy, s = v.scores.shuffled.balanced_accuracy;
  return {visit:v.visit, probe:p, shuffled_signed:s, shuffled_orientation_free:Math.max(s,1-s), descriptive_gap:p-Math.max(s,1-s)};
});
result.checks.shuffled_control_checked = "FAILED AS SPECIFICITY CONTROL: reversed direction retains signal";
result.evalmath_verdict = "REDESIGN_OR_PILOT_ONLY: shuffled specificity control fails; native effects and physical shams unavailable; preflight not executed";
result.limitations.push("Orientation-free sham score selects polarity on development data and is a retrospective upper-bound diagnostic only. Named train/development families use the same generator.");
console.log(JSON.stringify(result,null,2));
