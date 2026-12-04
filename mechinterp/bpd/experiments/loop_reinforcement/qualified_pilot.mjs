// BPD-inspired coordinate-ablation SFT pilot, Node 18+.
function bpdLoopPilot(mode="report"){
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
  if(mode==="export-train")return train.map(({key,initial,seq,labels})=>({id:"BPD-LOOP-RL-01:"+key,split:"train",initial,operations:seq.map(i=>ops[i]),verified_states:labels,final:labels.at(-1)}));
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
            const shared=(ablate&&ablate.t===t&&ablate.j===k)?0:p[j*H+k];
            z+=(shared+p[off.D+root.seq[t]*H*H+j*H+k])*prev[k];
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
  const arms=["uniform","loss","gradient","bpd_delayed","shuffled_bpd"];
  const runs=[];
  for(const seed of cfg.seeds){
    const warm=network(seed),r=rng(seed+30000);let warmLoss=0;
    for(let i=0;i<cfg.warmup_updates;i++)warmLoss+=warm.update(train[Math.floor(r()*train.length)]);
    const init=Array.from(warm.p),warmCost=warm.cost(),warmDev=evalNet(warm,dev);
    const qualifies=warmDev.exact_accuracy>=0.65;
    // Same candidate sets, probe indices and shuffle permutation for each arm.
    const pools=Array.from({length:cfg.rounds},()=>{
      const depth=cfg.train_depths[Math.floor(r()*cfg.train_depths.length)];
      const available=train.map((root,i)=>root.seq.length===depth?i:-1).filter(i=>i>=0);
      const chosen=new Set();while(chosen.size<cfg.pool)chosen.add(available[Math.floor(r()*available.length)]);
      const indices=[...chosen],probe=indices.map(i=>({j:Math.floor(r()*H),t:1+Math.floor(r()*(train[i].seq.length-2))}));
      const shuffle=Array.from({length:cfg.pool},(_,i)=>i);for(let i=shuffle.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[shuffle[i],shuffle[j]]=[shuffle[j],shuffle[i]]}
      return {indices,probe,shuffle};
    });
    for(const arm of arms){
      const net=network(seed,init),selectedEffects=[],diagnosticEffects=[],selectedLosses=[];
      for(const {indices,probe,shuffle} of pools){
        const diagnostics=indices.map((i,k)=>net.diagnostic(train[i],probe[k].j,probe[k].t));
        const score=diagnostics.map((d,k)=>arm==="uniform"?-shuffle.indexOf(k):arm==="loss"?d.loss:arm==="gradient"?d.grad:arm==="bpd_delayed"?d.loss+cfg.mechanism_weight*d.delayed:d.loss+cfg.mechanism_weight*diagnostics[shuffle[k]].delayed);
        const picked=score.map((s,k)=>k).sort((a,b)=>score[b]-score[a]||a-b).slice(0,cfg.selected);
        diagnosticEffects.push(...diagnostics.map(d=>d.delayed));
        selectedEffects.push(...picked.map(k=>diagnostics[k].delayed));
        for(const k of picked)selectedLosses.push(net.update(train[indices[k]]));
      }
      const cost=net.cost(),id=evalNet(net,test),ood=evalNet(net,long);
      runs.push({seed,arm,parameters:P,warmDev,qualifies,warmup_mean_loss:warmLoss/cfg.warmup_updates,warmCost,cost,selected_mechanism:mean(selectedEffects),pool_mechanism:mean(diagnosticEffects),selected_train_loss:mean(selectedLosses),id,ood});
    }
  }
  // Candidate pools are matched; updates, forward and backward call counts must agree.
  const checks={no_overlap:[...test,...long].every(r=>!trainKeys.has(r.key)),equal_updates:runs.every(r=>r.cost.steps===cfg.rounds*cfg.selected),equal_forward_calls:new Set(runs.map(r=>r.cost.forwardCalls)).size===1,equal_backward_calls:new Set(runs.map(r=>r.cost.backwardCalls)).size===1,equal_loop_visits_within_seed:cfg.seeds.every(s=>new Set(runs.filter(r=>r.seed===s).map(r=>r.cost.loopVisits)).size===1),finite:runs.every(r=>Number.isFinite(r.ood.nll))};
  if(!Object.values(checks).every(Boolean))throw Error(JSON.stringify(checks));
  const summary=Object.fromEntries(arms.map(a=>{const rs=runs.filter(r=>r.arm===a);return [a,{id_exact:mean(rs.map(r=>r.id.exact_accuracy)),ood_exact:mean(rs.map(r=>r.ood.exact_accuracy)),ood_bit:mean(rs.map(r=>r.ood.bit_accuracy)),ood_nll:mean(rs.map(r=>r.ood.nll)),selected_mechanism:mean(rs.map(r=>r.selected_mechanism)),mean_loop_visits:mean(rs.map(r=>r.cost.loopVisits))}]}));
  const paired=Object.fromEntries(arms.filter(a=>a!=="bpd_delayed").map(a=>[a,cfg.seeds.map(s=>runs.find(r=>r.seed===s&&r.arm==="bpd_delayed").ood.exact_accuracy-runs.find(r=>r.seed===s&&r.arm===a).ood.exact_accuracy)]));
  return {campaign:"BPD-LOOP-RL-01B",scope:"post-failure qualification pilot; shared recurrence plus learned operation-conditioned matrices, no XOR; finite shared-coordinate interventions, not a fitted BPD basis; actual toy SFT, no RL optimizer or LM; public roots, exact depth-matched diagnostic calls, no compute reinvestment; gate on separate development roots; failures retained",config:cfg,checks,qualified_seeds:cfg.seeds.filter(s=>runs.find(r=>r.seed===s).qualifies),summary,paired,runs};
}
const mode=process.argv[2]||'report';
if(!['report','export-train'].includes(mode))throw Error('unknown mode');
const result=bpdLoopPilot(mode);
if(mode==='report')console.log(JSON.stringify(result,null,2));else for(const row of result)console.log(JSON.stringify(row));
