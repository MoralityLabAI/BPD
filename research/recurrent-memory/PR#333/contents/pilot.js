function run() {
  const N=12,C=4,R=64,D=32,K=4;
  const assert=(v,m)=>{if(!v)throw Error(m)};
  const rng=seed=>{let x=seed>>>0;return n=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)%n}};
  const seq=n=>Array.from({length:n},(_,i)=>i);
  const perm=(n,r)=>{const a=seq(n);for(let i=n-1;i>0;i--){const j=r(i+1);[a[i],a[j]]=[a[j],a[i]]}return a};
  const sparse=r=>perm(D,r).slice(0,K).sort((a,b)=>a-b);
  const noise=(code,p,q)=>{const rest=seq(D).filter(x=>!code.includes(x));const out=code.slice();out[p]=rest[q];return out};
  const overlap=(a,b)=>a.reduce((s,x)=>s+Number(b.includes(x)),0);
  const frac=(n,d)=>`${n}/${d}`;
  const roots=[],cases=[],pilot=[];
  for(let root=0;root<R;root++){
    const seed=20261209+root*104729,r=rng(seed);
    const codes=[seq(N).map(()=>sparse(r)),seq(N).map(()=>sparse(r))];
    const A=seq(C).map(()=>perm(N,r)),B=seq(C).map(()=>perm(N,r));
    const records=[];
    for(let c=0;c<C;c++)for(let t=0;t<2;t++)for(let i=0;i<N;i++)
      records.push({c,t,i,y:(t?B:A)[c][i],code:codes[t][i]});
    const latest=new Map();records.forEach(e=>latest.set(`${e.t}:${e.i}`,e));
    const reused=Array(2*C*N).fill(null);[...latest.values()].forEach((e,i)=>reused[i]=e);
    const recall=(arm,c,t,x,transform)=>{
      const cue=transform?noise(codes[t][x],...transform):codes[t][x];
      let best=-1,y=-1;
      for(const e of arm==="reuse"?reused:records){
        if(!e||e.t!==t||(arm==="append"&&e.c!==c))continue;
        const s=overlap(cue,e.code);
        if(s>=best){best=s;y=e.y}
      }
      assert(y>=0,"missing candidate");
      return y
    };
    const graph=(c,x)=>B[c][A[c][x]];
    const result={root,seed,arms:{},delivery:0,donor_hits:0,sham_hits:[0,0,0,0],recipient_clean:0,recipient_after_donor:0,recipient_corruptions:0,graph_swap_hits:0};
    for(const arm of ["append","pooled","reuse","graph"])result.arms[arm]={clean:0,noisy:0,old_clean:0,old_noisy:0,new_clean:0,new_noisy:0};
    for(let c=0;c<C;c++)for(let x=0;x<N;x++){
      const donor=(x+1)%N,target=graph(c,x),donorTarget=graph(c,donor);
      const n1=[r(K),r(D-K)],n2=[r(K),r(D-K)],nd=[r(K),r(D-K)];
      const outputs={};
      for(const arm of Object.keys(result.arms)){
        const clean=arm==="graph"?target:recall(arm,c,1,recall(arm,c,0,x,null),null);
        const noisy=arm==="graph"?target:recall(arm,c,1,recall(arm,c,0,x,n1),n2);
        outputs[arm]=[clean,noisy];
        const a=result.arms[arm],part=c===C-1?"new":"old";
        a.clean+=Number(clean===target);a.noisy+=Number(noisy===target);
        a[part+"_clean"]+=Number(clean===target);a[part+"_noisy"]+=Number(noisy===target);
      }
      const orig=recall("append",c,0,x,n1),d=recall("append",c,0,donor,nd);
      const delivered=orig!==d;
      const candidates=seq(N).filter(j=>j!==orig&&j!==d);
      const sham=seq(4).map(()=>delivered?candidates[r(candidates.length)]:orig);
      const dstate=delivered?d:orig;
      const dose=[dstate,...sham].map(z=>2*Number(z!==orig));
      assert(dose.every(v=>v===(delivered?2:0)),"unmatched dose");
      const read=z=>recall("append",c,1,z,n2);
      const dh=read(dstate),sh=sham.map(read),native=read(orig);
      assert(native===outputs.append[1],"read parity");
      assert(graph(c,x)!==donorTarget,"donor target collision");
      const gs=B[c][A[c][donor]];
      result.graph_swap_hits+=Number(gs===donorTarget);
      result.delivery+=Number(delivered);
      result.donor_hits+=Number(dh===donorTarget);
      sh.forEach((v,j)=>result.sham_hits[j]+=Number(v===donorTarget));
      result.recipient_clean+=Number(native===target);
      result.recipient_after_donor+=Number(dh===target);
      result.recipient_corruptions+=Number(native===target&&dh!==target);
      cases.push({root,c,x,donor,target,donorTarget,outputs,n1,n2,nd,orig,d,dstate,sham,dose,native,dh,sh,gs});
    }
    const n=N*C;
    const effectNum=4*result.donor_hits-result.sham_hits.reduce((a,b)=>a+b,0);
    const diffs=[];for(let i=0;i<4;i++)for(let j=i+1;j<4;j++)diffs.push(frac(result.sham_hits[i]-result.sham_hits[j],n));
    pilot.push({unit_id:`ram-dev-${root}`,paired_effect:frac(effectNum,4*n),sham_effects:diffs});
    roots.push(result);
  }
  const totals={arms:{},delivery:0,donor_hits:0,sham_hits:[0,0,0,0],recipient_clean:0,recipient_after_donor:0,recipient_corruptions:0,graph_swap_hits:0};
  for(const arm of ["append","pooled","reuse","graph"]){totals.arms[arm]={};for(const key of Object.keys(roots[0].arms[arm]))totals.arms[arm][key]=roots.reduce((s,x)=>s+x.arms[arm][key],0)}
  for(const key of Object.keys(totals).filter(k=>!["arms","sham_hits"].includes(k)))totals[key]=roots.reduce((s,x)=>s+x[key],0);
  totals.sham_hits=seq(4).map(j=>roots.reduce((s,x)=>s+x.sham_hits[j],0));
  assert(cases.length===R*C*N&&roots.length===R&&totals.graph_swap_hits===cases.length,"coverage/ceiling");
  assert(totals.arms.graph.clean===cases.length&&totals.arms.graph.noisy===cases.length,"graph parity");
  const spec={schema_version:1,experiment_id:"RAM-BPD-01",independent_unit:"synthetic pseudorandom world",alpha:"0.05",scientific_min_effect:"0.08",target_effect:"0.20",measurement_resolution:"1/48",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:1,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:true,pilot};
  return {receipt:{evidence:"SYNTHETIC_DEVELOPMENT_ONLY",worlds:R,queries:cases.length,slots_allocated:96,slots_occupied:{append:96,pooled:96,reuse:24,graph:96},totals,roots,cases},spec};
}
const a=run(),b=run();
if(JSON.stringify(a)!==JSON.stringify(b))throw Error("deterministic replay failed");
console.log(JSON.stringify(a));
