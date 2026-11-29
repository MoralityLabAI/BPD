// SDA-BPD-04 development registration (frozen before scoring).
// 64 new synthetic roots, nine nested regimes, 64 unseen clean queries each.
// Teacher A has Frobenius squared norm d=32, so expected squared query error
// under isotropic unit inputs equals normalized squared Frobenius error.
// Primary raw continuous NMSE: rank2_hybrid vs learned8 at 288 logical words.
// EvalMath planning transform: average over all nine regimes of 1/(1+NMSE),
// effect hybrid minus learned8; minimum .03, hypothetical target .08.
// Four rank-two wrong-orientation controls relative to learned8; they are
// matched-budget negative controls, not a physically calibrated placebo null.
// No sealed confirmation cohort. All comparisons exploratory apart from
// frozen primary descriptive contrast. No native BPD/LM evidence.
// Dense ridge fit from same observations for every arm; compression of fit.
// Moving uses 128 prior examples to infer frozen topology, then 96 current
// examples for all current weights and adaptive topology. Nonmoving same
// calibration fit serves both. No unseen query used in routing or fitting.
// True hidden block geometry used only by oracle and floor diagnostics.
// Hybrid: three alternating mask and approximate rank fit passes, rank2,
// overlap uses one learned extra matching plus rank1. Fixed/learned butterfly
// four actual composed 2x2 stages, ten basis sweeps fitting the same ridge map;
// separate optimization/cost, not equal training FLOPs. Logical parameters
// plus explicit routing words (not RAM), all sparse arms <=288.
// 16 arms, all losses retained; no paid compute, no previous protected roots.
// Node >=18; node frontier.mjs > full_receipt.json
function frontierCampaign(){
  const D=32,R=64,Q=64,BUDGET=288,ids=Array.from({length:D},(_,i)=>i);
  function rng(seed){let x=seed>>>0||1;return()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return(x>>>0)/4294967296;};}
  const dot=(a,b)=>{let s=0;for(let i=0;i<a.length;i++)s+=a[i]*b[i];return s;};
  const unit=x=>{const n=Math.sqrt(dot(x,x));return x.map(z=>z/Math.max(n,1e-15));};
  const vec=r=>unit(ids.map(()=>2*r()-1));
  const zeros=()=>ids.map(()=>Array(D).fill(0));
  const frob=A=>A.reduce((s,row)=>s+dot(row,row),0);
  const mul=(A,x)=>A.map(row=>dot(row,x));
  const diff=(A,B)=>A.map((row,i)=>row.map((v,j)=>v-B[i][j]));
  const plus=(A,B)=>A.map((row,i)=>row.map((v,j)=>v+B[i][j]));
  const scale=(A,k)=>A.map(row=>row.map(v=>k*v));
  const err=(A,B)=>frob(diff(A,B))/D;
  function shuffle(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]];}return a;}
  const split=(order,b)=>Array.from({length:D/b},(_,i)=>order.slice(i*b,(i+1)*b));
  const labels=groups=>{let out=Array(D);groups.forEach((g,i)=>g.forEach(j=>out[j]=i));return out;};
  const mask=groups=>{const g=labels(groups);return ids.map(i=>ids.map(j=>g[i]===g[j]));};
  const masked=(A,M)=>A.map((row,i)=>row.map((v,j)=>M[i][j]?v:0));
  const normalize=A=>scale(A,Math.sqrt(D/Math.max(frob(A),1e-15)));
  function blockTarget(groups,r){
    const A=zeros();
    for(const g of groups){
      const rows=[];
      for(let i=0;i<g.length;i++){
        let a=g.map(()=>2*r()-1);
        for(const z of rows){const v=dot(a,z);a=a.map((x,j)=>x-v*z[j]);}
        rows.push(unit(a));
      }
      for(let i=0;i<g.length;i++)for(let j=0;j<g.length;j++)A[g[i]][g[j]]=rows[i][j];
    }
    return A;
  }
  function lowrankTarget(r){
    const A=zeros();
    for(let q=0;q<2;q++){const u=vec(r),v=vec(r);for(const i of ids)for(const j of ids)A[i][j]+=u[i]*v[j];}
    return normalize(A);
  }
  function target(r,kind,alpha){
    const groups=split(shuffle(ids,r),4),local=blockTarget(groups,r);
    if(kind==="perm"){const A=zeros(),p=shuffle(ids,r);for(const i of ids)A[i][p[i]]=r()<.5?-1:1;return{A,groups:null};}
    const cross=kind==="overlap"?blockTarget(split(shuffle(ids,r),4),r):lowrankTarget(r);
    return{A:normalize(plus(scale(local,Math.sqrt(1-alpha*alpha)),scale(cross,alpha))),groups};
  }
  function samples(A,n,noise,r){
    return Array.from({length:n},()=>{const x=vec(r);let y=mul(A,x);if(r()<noise)y=vec(r);return[x,y];});
  }
  // Closed-form ridge: same dense estimate supplies all compression arms.
  function fit(data){
    const gram=zeros(),yx=zeros();
    for(const [x,y] of data)for(const i of ids)for(const j of ids){gram[i][j]+=x[i]*x[j];yx[i][j]+=y[i]*x[j];}
    const L=zeros();
    for(const i of ids)for(let j=0;j<=i;j++){let s=gram[i][j]+(i===j?.04:0);for(let k=0;k<j;k++)s-=L[i][k]*L[j][k];L[i][j]=i===j?Math.sqrt(s):s/L[j][j];}
    return ids.map(i=>{const z=Array(D).fill(0),x=Array(D).fill(0);for(const j of ids){let s=yx[i][j];for(let k=0;k<j;k++)s-=L[j][k]*z[k];z[j]=s/L[j][j];}for(let j=D-1;j>=0;j--){let s=z[j];for(let k=j+1;k<D;k++)s-=L[k][j]*x[k];x[j]=s/L[j][j];}return x;});
  }
  // Merge equal-size groups via greedy maximum symmetric cross-energy.
  function merge(A,groups){
    let remaining=groups.slice(),out=[];
    const affinity=(g,h)=>g.reduce((s,i)=>s+h.reduce((t,j)=>t+A[i][j]**2+A[j][i]**2,0),0);
    while(remaining.length){let best=-Infinity,bi=0,bj=1;for(let i=0;i<remaining.length;i++)for(let j=i+1;j<remaining.length;j++){const w=affinity(remaining[i],remaining[j]);if(w>best){best=w;bi=i;bj=j;}}out.push(remaining[bi].concat(remaining[bj]));remaining.splice(bj,1);remaining.splice(bi,1);}
    return out;
  }
  function partition(A){const p=merge(A,ids.map(i=>[i])),q=merge(A,p);return{q,o:merge(A,q)};}
  function overlapMask(A,q){
    const M=mask(q),g=labels(q),left=ids.slice();
    while(left.length){let bi=0,bj=1,best=-Infinity;for(let i=0;i<left.length;i++)for(let j=i+1;j<left.length;j++){const a=left[i],b=left[j],w=(g[a]===g[b]?-1:0)+A[a][b]**2+A[b][a]**2;if(w>best){best=w;bi=i;bj=j;}}const a=left[bi],b=left[bj];M[a][b]=M[b][a]=true;left.splice(bj,1);left.splice(bi,1);}
    return M;
  }
  function lowrank(A,k,seed){
    const r=rng(seed),res=A.map(row=>row.slice()),out=zeros();
    for(let c=0;c<k;c++){
      let v=vec(r);
      for(let t=0;t<18;t++){const u=unit(mul(res,v));v=unit(ids.map(j=>res.reduce((s,row,i)=>s+row[j]*u[i],0)));}
      const u=mul(res,v);
      for(const i of ids)for(const j of ids){const z=u[i]*v[j];res[i][j]-=z;out[i][j]+=z;}
    }
    return out;
  }
  function hybrid(A,M,k,seed,sham){
    let L=zeros(),B=masked(A,M);
    for(let t=0;t<3;t++){
      const res=diff(A,B);
      if(sham){const p=sham;L=lowrank(res.map(row=>p.map(j=>row[j])),k,seed+t);}
      else L=lowrank(res,k,seed+t);
      B=masked(diff(A,L),M);
    }
    return plus(B,L);
  }
  function topRows(A,k){
    return A.map(row=>{const top=ids.slice().sort((a,b)=>Math.abs(row[b])-Math.abs(row[a])||a-b).slice(0,k);const set=new Set(top);return row.map((v,j)=>set.has(j)?v:0);});
  }
  // True composition of four 2x2 stages, fit to ridge matrix columns.
  function butterfly(A,order,seed){
    const r=rng(seed),stages=[1,2,4,8].map(bit=>ids.filter(i=>(i&bit)===0).map(i=>[order[i],order[i^bit]]));
    const W=stages.map(gs=>gs.map(()=>[1,0,0,1]));
    function forward(x){const xs=[x];for(let l=0;l<4;l++){const v=xs[l],y=Array(D).fill(0);stages[l].forEach(([i,j],h)=>{const [a,b,c,d]=W[l][h];y[i]=a*v[i]+b*v[j];y[j]=c*v[i]+d*v[j];});xs.push(y);}return xs;}
    function train(j){
      const x=ids.map(i=>+(i===j)),y=A.map(row=>row[j]),xs=forward(x);
      let delta=xs[4].map((v,i)=>v-y[i]);const gradients=[];let g2=0;
      for(let l=3;l>=0;l--){const z=xs[l],dprev=Array(D).fill(0),gr=[];stages[l].forEach(([i,j],h)=>{const [a,b,c,d]=W[l][h],g=[delta[i]*z[i],delta[i]*z[j],delta[j]*z[i],delta[j]*z[j]];gr.push(g);g2+=dot(g,g);dprev[i]=a*delta[i]+c*delta[j];dprev[j]=b*delta[i]+d*delta[j];});gradients[l]=gr;delta=dprev;}
      const step=.16/Math.max(1,Math.sqrt(g2));
      for(let l=0;l<4;l++)for(let h=0;h<16;h++)for(let i=0;i<4;i++)W[l][h][i]-=step*gradients[l][h][i];
    }
    for(let ep=0;ep<10;ep++)for(const j of shuffle(ids,r))train(j);
    const cols=ids.map(j=>forward(ids.map(i=>+(i===j)))[4]);return ids.map(i=>ids.map(j=>cols[j][i]));
  }
  const regimes=[
    {n:"local",kind:"lowrank",a:0,ncal:128,noise:.10},
    {n:"lowrank_035",kind:"lowrank",a:.35,ncal:128,noise:.10},
    {n:"lowrank_080",kind:"lowrank",a:.80,ncal:128,noise:.10},
    {n:"overlap_035",kind:"overlap",a:.35,ncal:128,noise:.10},
    {n:"overlap_080",kind:"overlap",a:.80,ncal:128,noise:.10},
    {n:"scarce_noisy",kind:"lowrank",a:.80,ncal:48,noise:.25},
    {n:"ample",kind:"lowrank",a:.80,ncal:256,noise:.10},
    {n:"moving",kind:"lowrank",a:.35,ncal:128,noise:.10,moving:true},
    {n:"permutation",kind:"perm",a:1,ncal:128,noise:.10}
  ];
  const armsInfo={dense:1024,fixed8:256,learned4:160,learned8:288,frozen4:160,rank2_hybrid:288,overlap_rank1:288,row_top4:256,butterfly_fixed:256,butterfly_learned:288,lowrank4:256,oracle4:160,sham0:288,sham1:288,sham2:288,sham3:288};
  function one(reg,seed){
    const r=rng(seed),prior=target(r,reg.kind,reg.a),truth=reg.moving?target(r,reg.kind,reg.a):prior;
    const cal=samples(prior.A,reg.ncal,reg.noise,r),old=fit(cal),A=reg.moving?fit(samples(truth.A,96,reg.noise,r)):old;
    const learned=partition(A),frozen=partition(old),M=mask(learned.q),M8=mask(learned.o),OM=overlapMask(A,learned.q);
    const seed2=(seed^0x53fa91e7)>>>0;
    const ops={dense:A,fixed8:masked(A,mask(split(ids,8))),learned4:masked(A,M),learned8:masked(A,M8),frozen4:masked(A,mask(frozen.q)),rank2_hybrid:hybrid(A,M,2,seed2,null),overlap_rank1:hybrid(A,OM,1,seed2,null),row_top4:topRows(A,4),butterfly_fixed:butterfly(A,ids,seed2),butterfly_learned:butterfly(A,learned.o.flat(),seed2),lowrank4:lowrank(A,4,seed2),oracle4:masked(A,mask(truth.groups||split(ids,4)))};
    for(let i=0;i<4;i++)ops["sham"+i]=hybrid(A,M,2,seed2,shuffle(ids,r));
    const test=Array.from({length:Q},()=>{const x=vec(r);return[x,mul(truth.A,x)];});
    const out={};
    for(const [name,op] of Object.entries(ops)){
      const losses=test.map(([x,y])=>{const z=mul(op,x).map((v,i)=>v-y[i]);return dot(z,z);});
      if(losses.some(x=>!Number.isFinite(x)))throw Error("nonfinite "+name);
      out[name]={nmse:losses.reduce((s,x)=>s+x,0)/Q,exact_risk:err(op,truth.A),losses};
    }
    const off4=err(masked(truth.A,M),truth.A),off8=err(masked(truth.A,M8),truth.A),oracle=truth.groups?err(masked(truth.A,mask(truth.groups)),truth.A):null;
    if(out.learned4.exact_risk+1e-10<off4||out.learned8.exact_risk+1e-10<off8)throw Error("off-block lower bound");
    return{q:learned.q,o:learned.o,prior_q:frozen.q,truth_q:truth.groups,off4,off8,oracle,arms:out};
  }
  const roots=[];
  for(let i=0;i<R;i++){const row={id:"sda04-dev-"+i,regimes:{}};for(let j=0;j<regimes.length;j++){const reg=regimes[j];row.regimes[reg.n]=one(reg,(0xd924c5b1+i*15485863+j*32452843)>>>0);}roots.push(row);}
  const summary={};
  for(const reg of regimes){
    const rows=roots.map(r=>r.regimes[reg.n]);summary[reg.n]={off4:rows.reduce((s,x)=>s+x.off4,0)/R,off8:rows.reduce((s,x)=>s+x.off8,0)/R,oracle4_floor:reg.kind==="perm"?null:rows.reduce((s,x)=>s+x.oracle,0)/R,arms:{}};
    for(const [name,words] of Object.entries(armsInfo)){const x=rows.map(r=>r.arms[name]);summary[reg.n].arms[name]={nmse:x.reduce((s,z)=>s+z.nmse,0)/R,exact_risk:x.reduce((s,z)=>s+z.exact_risk,0)/R,logical_words:words};}
  }
  // Bounded continuous score for the EvalMath planner, primary across all regimes.
  const pilot=roots.map(r=>{
    const score=a=>regimes.reduce((s,g)=>s+1/(1+r.regimes[g.n].arms[a].nmse),0)/regimes.length;
    const b=score("learned8");return{unit_id:r.id,paired_effect:String(score("rank2_hybrid")-b),sham_effects:[0,1,2,3].map(i=>String(score("sham"+i)-b))};
  });
  return{schema:"sda-bpd-04-dev-v1",constants:{D,R,Q,BUDGET},regimes,armsInfo,summary,pilot,roots};
}
console.log(JSON.stringify(frontierCampaign(),null,2));
