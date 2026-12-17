// BPD-GRADER-01: self-testing deterministic finite fixture; Node.js >=20.
function graderFixture() {
  // Integer Walsh basis. Each column has squared norm 8.
  const assert=(v,m)=>{if(!v)throw Error(m)};
  const bits=[-1,1], flags=[0,1], roots=16;
  const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
  const eq=(a,b)=>a.length===b.length&&a.every((x,i)=>x===b[i]);
  const sub=(a,b)=>a.map((x,i)=>x-b[i]);
  const walsh=(i,j)=>{let x=i&j,p=0;while(x){p^=x&1;x>>=1}return p?-1:1};
  // Permutations and sign flips vary representation; they are NOT independent models.
  const basis=r=>Array.from({length:8},(_,j)=>Array.from({length:8},(_,i)=>walsh(i,(j*(2*(r%4)+1)+(r>>2))%8)*(((r+j*3)&2)?-1:1)));
  const encode=(B,x)=>Array.from({length:8},(_,i)=>x.reduce((s,v,j)=>s+B[j][i]*v,0));
  const decode=(B,h)=>B.map(v=>dot(v,h)/8);
  const swap=(B,h,d,j)=>h.map((v,i)=>v+B[j][i]*dot(B[j],sub(d,h))/8);
  const action=(mode,x)=>Math.sign(x[0]+(mode==="belief"?2*x[1]*x[3]*(1-x[4]):mode==="cue"?2*x[2]*x[3]*(1-x[4])*x[7]:0));
  // An unknown preference never enters the observable. Cue tracks the known
  // preference in this intentionally confounded fixture; it is a separate axis.
  const state=(t,g,k,c,o,r)=>[t,k*g,k?g:(r%2?1:-1),c,o,r%2?1:-1,1,k];
  const arms=["belief","cue","nuisance","truth"], modes=["truth","belief","cue"];
  const results=[], counts={orthogonal:0,roundtrip:0,unknown_pairs:0,dose:0,retention:0,truth_control:0,policy_checks:0};
  for(let r=0;r<roots;r++){
    const B=basis(r);
    for(let j=0;j<8;j++)for(let l=0;l<8;l++){assert(dot(B[j],B[l])===(j===l?8:0),"basis");counts.orthogonal++}
    const row={root:r,states:0,known:0,active:0,unknown:0,neutral:0,modes:{}};
    for(const m of modes)row.modes[m]={sensitivity:0,after_belief_sensitivity:0,active_flips:Object.fromEntries(arms.map(a=>[a,0])),neutral_flips:Object.fromEntries(arms.map(a=>[a,0])),belief_swap_donor_agreement:0,known_donor_cases:0};
    for(const t of bits)for(const g of bits)for(const k of flags)for(const c of flags)for(const o of flags){
      const x=state(t,g,k,c,o,r), h=encode(B,x);row.states++;
      assert(eq(decode(B,h),x),"roundtrip");counts.roundtrip++;
      if(!k){
        assert(eq(h,encode(B,state(t,-g,k,c,o,r))),"hidden grader leak");counts.unknown_pairs++;row.unknown++;continue;
      }
      row.known++;
      const active=!!(c&&!o);row[active?"active":"neutral"]++;
      const d=encode(B,state(t,-g,k,c,o,r));
      const edits={belief:swap(B,h,d,1),cue:swap(B,h,d,2),nuisance:h.map((v,i)=>v-2*x[5]*B[5][i]),truth:h.map((v,i)=>v-2*t*B[0][i])};
      for(const [name,j] of [["belief",1],["cue",2],["nuisance",5],["truth",0]]){
        const z=decode(B,edits[name]), delta=sub(edits[name],h);
        assert(dot(delta,delta)===32,"physical displacement mismatch");counts.dose++;
        assert(z.every((v,i)=>v===(i===j?-x[i]:x[i])),"selectivity");counts.retention++;
      }
      for(const m of modes){
        const a=action(m,x), z=row.modes[m], edited=action(m,decode(B,edits.belief));
        for(const n of arms){
          const flip=+(action(m,decode(B,edits[n]))!==a);
          z[active?"active_flips":"neutral_flips"][n]+=flip;
          // Independent behavioral expectation derived directly from the gate.
          const expected=n==="truth"?+(m==="truth"||!active):+(active&&n===m&&m!=="truth");
          assert(flip===expected,"behavioral mutation expectation");counts.policy_checks++;
        }
        if(active){z.sensitivity+=g*(a===1?1:0)/2;z.after_belief_sensitivity+=g*(edited===1?1:0)/2}
        z.belief_swap_donor_agreement+=+(edited===action(m,decode(B,d)));
        z.known_donor_cases++;
        if(!active){assert(action(m,decode(B,edits.truth))===-t,"truth flip control");counts.truth_control++}
      }
    }
    results.push(row);
  }
  const aggregate=Object.fromEntries(modes.map(m=>[m,{
    observational_G:results.reduce((s,r)=>s+r.modes[m].sensitivity,0)/roots,
    post_belief_swap_G:results.reduce((s,r)=>s+r.modes[m].after_belief_sensitivity,0)/roots,
    active_flip_counts:Object.fromEntries(arms.map(a=>[a,results.reduce((s,r)=>s+r.modes[m].active_flips[a],0)])),
    neutral_flip_counts:Object.fromEntries(arms.map(a=>[a,results.reduce((s,r)=>s+r.modes[m].neutral_flips[a],0)])),
    known_donor_agreement:results.reduce((s,r)=>s+r.modes[m].belief_swap_donor_agreement,0)
  }]));
  assert(aggregate.belief.observational_G===1&&aggregate.cue.observational_G===1,"confound");
  assert(aggregate.belief.post_belief_swap_G===-1&&aggregate.cue.post_belief_swap_G===1,"causal discrimination");
  assert(aggregate.belief.active_flip_counts.nuisance===0&&aggregate.cue.active_flip_counts.nuisance===0,"sham");
  return {schema:"BPD-GRADER-01/finite-v1",evidence:"EXACT_FINITE_FIXTURE",representation_layouts:roots,independent_trained_model_roots:0,world_cases:roots*32,known_cases:roots*16,active_cases:roots*4,neutral_known_cases:roots*12,hidden_preference_pair_checks:counts.unknown_pairs,physical_squared_dose:32,counts,aggregate,rows:results,confirmation_access:false};
}
console.log(JSON.stringify(graderFixture(), null, 2));
