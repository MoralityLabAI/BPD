// BPD-inspired coordinate-ablation SFT pilot, Node 18+.
function bpdRouterPilot(){
  const cfg={seeds:[7,19,31,43,55,67],width:8,train_roots:768,test_roots:192,warmup_updates:2400,rounds:96,pool:8,selected:4,lr:0.003,train_depths:[3,4,5,6],test_depths:[3,4,5,6],long_depths:[8,10,12],mechanism_weight:0.5,intermediate_weight:1.0};
  const rng=seed=>()=>{seed|=0;seed=seed+0x6D2B79F5|0;let t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;return ((t^t>>>14)>>>0)/4294967296};
  const mean=x=>x.reduce((s,v)=>s+v,0)/x.length;
  const ops=["flip0","flip1","flip2","swap01","swap12","copy01"];
  const O=ops.length,H=cfg.width,Y=3;
  function oracle(initial,seq){
    let s=initial.slice();const out=[];
    for(const op of seq){
      if(op<3)s[op]^=1;
      else if(op===3)[s[0],s[1]]=[s[1],s[0]];
      else if(op===4)[s[1],s[2]]=[s[2],s[1]];
      else if(op===5)s[1]=s[0];
      out.push(s.slice());
    }
    return out;
  }
  function roots(seed,n,depths,exclude=new Set()){
    const r=rng(seed),seen=new Set(exclude),out=[];
    while(out.length<n){
      const d=depths[Math.floor(r()*depths.length)];
      const initial=Array.from({length:3},()=>Number(r()>=.5)),seq=Array.from({length:d},()=>Math.floor(r()*O));
      const key=initial.join("")+":"+seq.join(",");
      if(seen.has(key))continue;seen.add(key);
      out.push({key,initial,seq,labels:oracle(initial,seq)});
    }
    return out;
  }
  const train=roots(10091,cfg.train_roots,cfg.train_depths),trainKeys=new Set(train.map(x=>x.key));
  const dev=roots(13091,cfg.test_roots,cfg.long_depths,trainKeys);
  const reserved=new Set([...trainKeys,...dev.map(x=>x.key)]);
  const test=roots(16091,cfg.test_roots,cfg.test_depths,reserved),long=roots(24091,cfg.test_roots,cfg.long_depths,new Set([...reserved,...test.map(x=>x.key)]));
  
  const off={W:0,U:H*H,b:H*H+H*O,V:H*H+H*O+H,c:H*H+H*O+H+Y*H};
  off.D=off.c+Y;
  const P=off.D+O*H*H,clip=x=>Math.min(1-1e-9,Math.max(1e-9,x)),sig=x=>1/(1+Math.exp(-x));
  const nll=(p,y)=>mean(p.map((v,i)=>-Math.log(clip(y[i]?v:1-v))));
  function network(seed,weights=null){
    const r=rng(seed),p=weights?Float64Array.from(weights):new Float64Array(P);
    if(!weights)for(let i=0;i<P;i++){
      if(i>=off.b&&i<off.V||i>=off.c)continue;
      p[i]=(r()*2-1)*Math.sqrt(6/(i<off.U?2*H:i<off.b?H+O:H+Y));
    }
    const m=new Float64Array(P),v=new Float64Array(P);let steps=0,forwardCalls=0,backwardCalls=0,loopVisits=0;
    function forward(root,ablate=null){
      forwardCalls++;loopVisits+=root.seq.length;
      const init=new Float64Array(H);for(let i=0;i<3;i++)init[i]=2*root.initial[i]-1;
      const hs=[init],outs=[];
      for(let t=0;t<root.seq.length;t++){
        const prev=hs.at(-1),h=new Float64Array(H);
        for(let j=0;j<H;j++){
          let z=p[off.b+j]+p[off.U+j*O+root.seq[t]];
          for(let k=0;k<H;k++){
            const groupMasked=ablate&&ablate.groups&&ablate.t===t&&!(ablate.action&(1<<ablate.groups[k]));
            const shared=(ablate&&ablate.t===t&&ablate.j===k)?0:p[j*H+k];
            if(!groupMasked)z+=(shared+p[off.D+root.seq[t]*H*H+j*H+k])*prev[k];
          }
          h[j]=Math.tanh(z);
        }
        hs.push(h);
        outs.push(Array.from({length:Y},(_,j)=>{let z=p[off.c+j];for(let k=0;k<H;k++)z+=p[off.V+j*H+k]*h[k];return sig(z)}));
      }
      return {hs,outs};
    }
    function gradient(root,clean=forward(root)){
      backwardCalls++;const {hs,outs}=clean,g=new Float64Array(P);let dh=new Float64Array(H),loss=0;
      for(let t=root.seq.length-1;t>=0;t--){
        const a=t===root.seq.length-1?1:cfg.intermediate_weight/(root.seq.length-1),h=hs[t+1],prev=hs[t];
        loss+=a*nll(outs[t],root.labels[t]);
        for(let j=0;j<Y;j++){
          const d=a*(outs[t][j]-root.labels[t][j])/Y;g[off.c+j]+=d;
          for(let k=0;k<H;k++){g[off.V+j*H+k]+=d*h[k];dh[k]+=d*p[off.V+j*H+k]}
        }
        const next=new Float64Array(H);
        for(let j=0;j<H;j++){
          const d=dh[j]*(1-h[j]*h[j]);g[off.b+j]+=d;g[off.U+j*O+root.seq[t]]+=d;
          for(let k=0;k<H;k++){const index=off.D+root.seq[t]*H*H+j*H+k;g[j*H+k]+=d*prev[k];g[index]+=d*prev[k];next[k]+=d*(p[j*H+k]+p[index]);}
        }
        dh=next;
      }
      return {g,loss};
    }
    function update(root){
      const {g,loss}=gradient(root);steps++;const b1=1-.9**steps,b2=1-.999**steps;
      for(let k=0;k<P;k++){const d=Math.max(-1,Math.min(1,g[k]));m[k]=.9*m[k]+.1*d;v[k]=.999*v[k]+.001*d*d;p[k]-=cfg.lr*(m[k]/b1)/(Math.sqrt(v[k]/b2)+1e-8)}
      return loss;
    }
    function diagnostic(root,j,t){
      const clean=forward(root),abl=forward(root,{j,t}),gr=gradient(root,clean);
      const final=nll(clean.outs.at(-1),root.labels.at(-1));
      const delayed=nll(abl.outs.at(-1),root.labels.at(-1))-final;
      const immediate=nll(abl.outs[t],root.labels[t])-nll(clean.outs[t],root.labels[t]);
      // Exact finite intervention on rank-one column W[:,j] e_j^T at one pass.
      return {loss:final,grad:Math.sqrt(gr.g.reduce((s,x)=>s+x*x,0)),delayed:Math.max(0,delayed-Math.max(0,immediate)),immediate,final_effect:delayed};
    }
    const cost=()=>({steps,forwardCalls,backwardCalls,loopVisits});
    return {p,forward,gradient,update,diagnostic,cost};
  }
  function evalNet(net,data){
    const rows=data.map(root=>{const p=net.forward(root).outs.at(-1),y=root.labels.at(-1);return {bit:mean(y.map((v,i)=>Number(v===Number(p[i]>=.5)))),exact:Number(y.every((v,i)=>v===Number(p[i]>=.5))),loss:nll(p,y)}});
    return {bit_accuracy:mean(rows.map(r=>r.bit)),exact_accuracy:mean(rows.map(r=>r.exact)),nll:mean(rows.map(r=>r.loss)),root_exact:rows.map(r=>r.exact)};
  }
  const policyCfg={steps:1536,lr:0.015,group_cost:0.12};
  const arms=["scalar_reinforce","immediate_cv","delayed_cv","shuffled_delayed_cv"];
  const cost=a=>policyCfg.group_cost*(Number(!!(a&1))+Number(!!(a&2)));
  const arg=p=>p.map(x=>Number(x>=.5));
  const match=(a,b)=>Number(a.every((x,j)=>x===b[j]));
  const probability=(p,target)=>p.reduce((z,v,j)=>z*(target[j]?v:1-v),1);
  const dot=(a,b)=>a.reduce((z,v,j)=>z+v*b[j],0);
  function makeContext(net,root,r){
    const t=1+Math.floor(r()*(root.seq.length-2));
    const order=Array.from({length:H},(_,i)=>i);
    for(let j=H-1;j>0;j--){const k=Math.floor(r()*(j+1));[order[j],order[k]]=[order[k],order[j]]}
    const groups=Array(H);order.forEach((k,j)=>groups[k]=Number(j>=H/2));
    const prefix=net.forward({...root,seq:root.seq.slice(0,t)}),h=Array.from(prefix.hs.at(-1)),op=root.seq[t];
    // Actor features are available before the masked pass; no future outcomes,
    // verifier labels or teacher counterfactuals enter the actor input.
    const opCode=ops.map((_,j)=>Number(j===op));
    const contributions=[0,1].flatMap(group=>Array.from({length:H},(_,j)=>h.reduce((z,v,k)=>groups[k]===group?z+(net.p[j*H+k]+net.p[off.D+op*H*H+j*H+k])*v:z,0)));
    const features=[1,...opCode,...h,...groups.map(x=>2*x-1),...contributions.map(Math.tanh),t/root.seq.length];
    const masked=Array.from({length:4},(_,a)=>net.forward(root,{t,groups,action:a}));
    const clean=masked[3];
    const immediate=masked.map((m,a)=>probability(m.outs[t],arg(clean.outs[t]))-cost(a));
    const delayed=masked.map((m,a)=>probability(m.outs.at(-1),arg(clean.outs.at(-1)))-cost(a));
    const permutation=[0,1,2,3];
    for(let j=3;j>0;j--){const k=Math.floor(r()*(j+1));[permutation[j],permutation[k]]=[permutation[k],permutation[j]]}
    // Shuffled fidelity but restore the action's true compute cost.
    const shuffled=permutation.map((a,j)=>delayed[a]+cost(a)-cost(j));
    const predictions=masked.map(m=>arg(m.outs.at(-1)));
    return {features,immediate,delayed,shuffled,predictions,gold:root.labels.at(-1),t,groups};
  }
  function reward(ctx,a){return match(ctx.predictions[a],ctx.gold)-cost(a)}
  function distribution(weights,x){
    const logits=weights.map(w=>dot(w,x)),max=Math.max(...logits),ex=logits.map(v=>Math.exp(v-max)),sum=ex.reduce((a,b)=>a+b,0);
    return ex.map(v=>v/sum);
  }
  function estimator(p,a,R,q){
    // Action-dependent control variate with exact correction. q is detached.
    const expectedQ=dot(p,q);
    return p.map((v,j)=>(R-q[a])*(Number(j===a)-v)+v*(q[j]-expectedQ));
  }
  function exactVariance(ctx,p,q){
    const rewards=p.map((_,a)=>reward(ctx,a)),expected=dot(p,rewards),trueGrad=p.map((v,j)=>v*(rewards[j]-expected));
    let variance=0,maxBias=0;
    const avg=p.map(()=>0);
    for(let a=0;a<4;a++){
      const g=estimator(p,a,rewards[a],q);
      for(let j=0;j<4;j++){avg[j]+=p[a]*g[j];variance+=p[a]*(g[j]-trueGrad[j])**2}
    }
    for(let j=0;j<4;j++)maxBias=Math.max(maxBias,Math.abs(avg[j]-trueGrad[j]));
    return {variance,maxBias};
  }
  function evaluate(weights,contexts){
    const rows=contexts.map(ctx=>{
      const p=distribution(weights,ctx.features);
      const a=p.indexOf(Math.max(...p));
      return {utility:reward(ctx,a),accuracy:match(ctx.predictions[a],ctx.gold),groups:cost(a)/policyCfg.group_cost,oracle:Math.max(...p.map((_,j)=>reward(ctx,j))),dense:reward(ctx,3),expected:dot(p,p.map((_,j)=>reward(ctx,j)))};
    });
    return Object.fromEntries(Object.keys(rows[0]).map(k=>[k,mean(rows.map(r=>r[k]))]));
  }
  const runs=[],varianceRows=[],oracleRows=[];
  for(const seed of cfg.seeds){
    const warm=network(seed),r=rng(seed+31000);
    for(let i=0;i<cfg.warmup_updates;i++)warm.update(train[Math.floor(r()*train.length)]);
    const qualification=evalNet(warm,dev);
    const qualified=qualification.exact_accuracy>=0.65;
    const trainCtx=train.map(root=>makeContext(warm,root,r));
    const testCtx=long.map(root=>makeContext(warm,root,r));
    const cacheCost=warm.cost();
    // Exact logit-gradient variance at the same uniform initial policy,
    // before training. Gold is consulted only by this offline analysis.
    for(const arm of arms){
      const stats=trainCtx.map(ctx=>{
        const p=[.25,.25,.25,.25],q=arm==="scalar_reinforce"?[.5,.5,.5,.5]:arm==="immediate_cv"?ctx.immediate:arm==="delayed_cv"?ctx.delayed:ctx.shuffled;
        return exactVariance(ctx,p,q);
      });
      varianceRows.push({seed,arm,variance:mean(stats.map(s=>s.variance)),maxBias:Math.max(...stats.map(s=>s.maxBias))});
    }
    oracleRows.push({seed,qualified,clean_accuracy:qualification.exact_accuracy,cacheCost,ood_oracle:mean(testCtx.map(ctx=>Math.max(...Array.from({length:4},(_,a)=>reward(ctx,a))))),ood_dense:mean(testCtx.map(ctx=>reward(ctx,3))),ood_fixed:Array.from({length:4},(_,a)=>mean(testCtx.map(ctx=>reward(ctx,a))))});
    for(const arm of arms){
      const x0=trainCtx[0].features,weights=Array.from({length:4},()=>Array(x0.length).fill(0));
      const first=weights.map(w=>w.map(()=>0)),second=weights.map(w=>w.map(()=>0));
      const ar=rng(seed+71000);let baseline=.5;const curve=[],rewards=[];
      for(let step=1;step<=policyCfg.steps;step++){
        const ctx=trainCtx[Math.floor(ar()*trainCtx.length)],p=distribution(weights,ctx.features),draw=ar();
        let a=0,acc=p[0];while(a<3&&draw>acc){a++;acc+=p[a]}
        // Exactly one sampled action's external verifier reward is used by
        // each update. Counterfactual teacher predictions are label-free.
        const R=reward(ctx,a);
        const q=arm==="scalar_reinforce"?p.map(()=>baseline):arm==="immediate_cv"?ctx.immediate:arm==="delayed_cv"?ctx.delayed:ctx.shuffled;
        const g=estimator(p,a,R,q);
        baseline=.98*baseline+.02*R;
        const b1=1-.9**step,b2=1-.999**step;
        for(let j=0;j<4;j++)for(let k=0;k<x0.length;k++){
          const d=g[j]*ctx.features[k];first[j][k]=.9*first[j][k]+.1*d;second[j][k]=.999*second[j][k]+.001*d*d;
          weights[j][k]+=policyCfg.lr*(first[j][k]/b1)/(Math.sqrt(second[j][k]/b2)+1e-8);
        }
        rewards.push(R);
        if(step%256===0)curve.push({step,train_sample_utility:mean(rewards.slice(-256))});
      }
      runs.push({seed,arm,qualified,updates:policyCfg.steps,verifier_calls:policyCfg.steps,parameters:4*x0.length,curve,eval:evaluate(weights,testCtx),weights});
    }
  }
  const summary=Object.fromEntries(arms.map(a=>{
    const rs=runs.filter(r=>r.arm===a),vs=varianceRows.filter(r=>r.arm===a);
    return [a,{ood:Object.fromEntries(Object.keys(rs[0].eval).map(k=>[k,mean(rs.map(r=>r.eval[k]))])),initial_gradient_variance:mean(vs.map(v=>v.variance)),max_estimator_bias:Math.max(...vs.map(v=>v.maxBias)),first_256_train_utility:mean(rs.map(r=>r.curve[0].train_sample_utility)),last_256_train_utility:mean(rs.map(r=>r.curve.at(-1).train_sample_utility))}];
  }));
  const checks={no_overlap:long.every(r=>!trainKeys.has(r.key)),qualified:oracleRows.every(r=>r.qualified),unbiased_control_variate:varianceRows.every(v=>v.maxBias<1e-12),matched_verifier_calls:runs.every(r=>r.verifier_calls===policyCfg.steps),finite:runs.every(r=>Number.isFinite(r.eval.utility))};
  if(!Object.values(checks).every(Boolean))throw Error(JSON.stringify(checks));
  return {campaign:"BPD-LOOP-RL-02",scope:"actual REINFORCE on a trainable component retention router over a frozen competent synthetic SFT core; finite rank-one coordinate group effects, not fitted native BPD; full counterfactual teacher rolls are training-only and cached equally across arms; single masked interior pass, public synthetic roots, no LM or core-weight RL",config:cfg,policyCfg,checks,summary,varianceRows,oracleRows,runs};
}
console.log(JSON.stringify(bpdRouterPilot(),null,2));
