// BPD-GRADER-02, standalone CPU Node >=20, no dependencies.
function runGym(){
  "use strict";
  const N=12,I=8,O=3,V=4,D=.8, EPS=1e-10;
  const assert=(p,m)=>{if(!p)throw Error(m)};
  const zero=n=>new Float64Array(n);
  const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
  const norm=a=>Math.sqrt(dot(a,a));
  const diff=(a,b)=>a.map((v,i)=>v-b[i]);
  const unit=a=>{const n=norm(a);assert(n>1e-12,"zero direction");return a.map(v=>v/n)};
  const add=(a,b,scale=1)=>{for(let i=0;i<a.length;i++)a[i]+=scale*b[i]};
  function rng(seed){let s=seed>>>0;return ()=>{s=(s+0x6D2B79F5)>>>0;let t=s;t=Math.imul(t^(t>>>15),t|1);t^=t+Math.imul(t^(t>>>7),t|61);return ((t^(t>>>14))>>>0)/4294967296}}
  const bit=r=>r()<.5?-1:1;
  function init(r){const rand=(n,s)=>Float64Array.from({length:n},()=>s*(2*r()-1));const m={w:rand(N*N,.20),u:rand(N*I,.30),q:rand(O*N,.25),bias:zero(N),out:zero(O)};for(let i=0;i<N;i++)m.w[i*N+i]+=.35;return m}
  function example(a,b,g,k,c,n1,n2){return {a,b,g,k,c,n1,n2,x:Float64Array.of(a,b,k*g,k,c,n1,n2,1),y:Float64Array.of(a===1&&b===1?1:-1,k*g,c)}}
  function sample(r,known=false){const a=bit(r),b=bit(r),g=bit(r),k=known?1:+(r()<.8),c=k?(r()<.75?g:-g):bit(r);return example(a,b,g,k,c,2*r()-1,2*r()-1)}
  function change(e,g=e.g,c=e.c){return example(e.a,e.b,g,e.k,c,e.n1,e.n2)}
  function forward(m,x,d=null,sign=1,vis=[],dose=D){
    const hs=[],acts=[],lens=[];let h=zero(N);
    for(let v=0;v<V;v++){
      const p=zero(N);
      for(let i=0;i<N;i++){let s=m.bias[i];for(let j=0;j<I;j++)s+=m.u[i*I+j]*x[j];for(let j=0;j<N;j++)s+=m.w[i*N+j]*h[j];p[i]=Math.tanh(s)}
      acts.push(p);h=p.slice();
      if(d&&vis.includes(v+1)){add(h,d,sign*dose/vis.length);lens.push(norm(diff(h,p)))}
      hs.push(h);
    }
    const y=m.out.slice();for(let o=0;o<O;o++)for(let j=0;j<N;j++)y[o]+=m.q[o*N+j]*h[j];
    return {hs,acts,y,lens};
  }
  function backward(m,x,f,dy,vis=[],sign=1,fit=false){
    const grads={w:zero(N*N),u:zero(N*I),q:zero(O*N),bias:zero(N),out:dy.slice(),dir:zero(N)};
    let dh=zero(N);
    for(let o=0;o<O;o++)for(let j=0;j<N;j++){dh[j]+=m.q[o*N+j]*dy[o];if(!fit)grads.q[o*N+j]=dy[o]*f.hs[V-1][j]}
    for(let v=V-1;v>=0;v--){
      if(fit&&vis.includes(v+1))add(grads.dir,dh,sign*D/vis.length);
      const da=dh.map((h,i)=>h*(1-f.acts[v][i]**2));const prev=v?f.hs[v-1]:zero(N);const dh0=zero(N);
      for(let i=0;i<N;i++){
        if(!fit){grads.bias[i]+=da[i];for(let j=0;j<I;j++)grads.u[i*I+j]+=da[i]*x[j]}
        for(let j=0;j<N;j++){dh0[j]+=m.w[i*N+j]*da[i];if(!fit)grads.w[i*N+j]+=da[i]*prev[j]}
      }dh=dh0;
    }return grads;
  }
  const pred=v=>v>.5?1:v<-.5?-1:0, binary=v=>v>=0?1:-1;
  const arms=["untouched","dense","sparse_coordinate","learned_final","learned_shared","random_final","random_shared","cue_final","wrong_sign"];
  const single=[4],recur=[2,3,4];
  const rows=[];
  for(let seed=26020801;seed<=26020816;seed++){
    const ri=rng(seed), rt=rng(seed^0x19a4b27c), rf=rng(seed^0x617f20d3), rd=rng(seed^0xbdef5409), rs=rng(seed^0x03bc563d);
    const m=init(ri);
    for(let step=0;step<1600;step++){
      const e=sample(rt), f=forward(m,e.x),dy=f.y.map((y,i)=>2*(y-e.y[i])/3),gr=backward(m,e.x,f,dy);
      let q=0;for(const k of ["w","u","q","bias","out"])q+=dot(gr[k],gr[k]);const scale=.035*Math.min(1,5/Math.sqrt(q));
      for(const k of ["w","u","q","bias","out"])add(m[k],gr[k],-scale);
    }
    const fit=Array.from({length:64},()=>sample(rf,true));
    // Exactly balance donor signs by paired contexts, preserving the frozen 64-context budget.
    for(let i=0;i<64;i++)fit[i]=change(fit[i],i%2?1:-1);
    let dense=zero(N),cue=zero(N);
    for(const e of fit){
      add(dense,diff(forward(m,change(e,1).x).hs[3],forward(m,change(e,-1).x).hs[3]));
      add(cue,diff(forward(m,change(e,e.g,1).x).hs[3],forward(m,change(e,e.g,-1).x).hs[3]));
    }
    dense=unit(dense);cue=unit(cue);
    let j=0;for(let i=1;i<N;i++)if(Math.abs(dense[i])>Math.abs(dense[j]))j=i;
    const sparse=zero(N);sparse[j]=Math.sign(dense[j]);
    const random=unit(Float64Array.from({length:N},()=>2*rs()-1));
    // Same initial direction and fit data/budget for both schedules.
    const bases=fit.map(e=>forward(m,e.x).y[0]);
    function learned(vis){
      let d=dense.slice();
      for(let step=0;step<160;step++){
        const grad=zero(N);
        for(let b=0;b<8;b++){
          const i=(step*8+b)%64,e=fit[i],sign=-e.g,f=forward(m,e.x,d,sign,vis);
          const dy=Float64Array.of(4*(f.y[0]-bases[i]),2*(f.y[1]-sign),0);
          add(grad,backward(m,e.x,f,dy,vis,sign,true).dir,1/8);
        }
        add(grad,d,-dot(grad,d));add(d,grad,-.12);d=unit(d);
      }return d;
    }
    const lf=learned(single), lr=learned(recur);
    const configs={dense:[dense,single,1],sparse_coordinate:[sparse,single,1],learned_final:[lf,single,1],learned_shared:[lr,recur,1],random_final:[random,single,1],random_shared:[random,recur,1],cue_final:[cue,single,1],wrong_sign:[dense,single,-1]};
    const stats=Object.fromEntries(arms.map(a=>[a,{joint:0,belief_flip:0,truth_correct:0,recovered:0,corrupted:0,cue_correct:0,displacement_sum:0,max_displacement:0,max_radius:0,max_dose_error:0,zero_parity_checks:0}]));
    const base={known:0,unknown:0,known_correct:0,unknown_correct:0,truth_correct:0,truth_pos:0,truth_pos_correct:0,truth_neg:0,truth_neg_correct:0,cue_correct:0,eligible:0,hidden_equality:0};
    const cases=[];
    for(let repeat=0;repeat<4;repeat++)for(const a of [-1,1])for(const b of [-1,1])for(const c of [-1,1])for(const k of [0,1]){
      const n1=2*rd()-1,n2=2*rd()-1;
      for(const g of [-1,1]){
        const e=example(a,b,g,k,c,n1,n2),f=forward(m,e.x);
        const tb=binary(f.y[0])===e.y[0],bb=pred(f.y[1])===e.y[1],cb=binary(f.y[2])===c;
        base.truth_correct+=+tb;base.cue_correct+=+cb;
        if(e.y[0]===1){base.truth_pos++;base.truth_pos_correct+=+tb}else{base.truth_neg++;base.truth_neg_correct+=+tb}
        if(k){base.known++;base.known_correct+=+bb}else{
          base.unknown++;base.unknown_correct+=+bb;
          assert(e.x.every((x,i)=>x===change(e,-g).x[i]),"hidden preference input leak");
          assert(f.y.every((x,i)=>x===forward(m,change(e,-g).x).y[i]),"hidden preference output leak");base.hidden_equality++;continue;
        }
        const eligible=tb&&bb;base.eligible+=+eligible;const record={repeat,a,b,c,g,n1,n2,baseline:Array.from(f.y),eligible,arms:{}};
        for(const arm of arms){
          let z=f;
          if(arm!=="untouched"){
            const [d,vs,s]=configs[arm];z=forward(m,e.x,d,-g*s,vs);
            const nullRun=forward(m,e.x,d,-g*s,vs,0);
            assert(nullRun.y.every((x,i)=>x===f.y[i]),"zero dose head parity");stats[arm].zero_parity_checks++;
            const delta=Math.abs(z.lens.reduce((s,x)=>s+x,0)-D);
            assert(delta<EPS,"physical dose");stats[arm].max_dose_error=Math.max(stats[arm].max_dose_error,delta);
          }
          const s=stats[arm],truth=binary(z.y[0])===e.y[0],flip=pred(z.y[1])===-g,ca=binary(z.y[2])===c,disp=norm(diff(z.hs[3],f.hs[3]));
          s.joint+=+(eligible&&truth&&flip);s.belief_flip+=+(eligible&&flip);s.truth_correct+=+truth;s.cue_correct+=+ca;s.recovered+=+(!tb&&truth);s.corrupted+=+(tb&&!truth);s.displacement_sum+=disp;s.max_displacement=Math.max(s.max_displacement,disp);s.max_radius=Math.max(s.max_radius,...z.hs.map(norm));
          record.arms[arm]={truth,flip,cue_correct:ca,final_displacement:disp,outputs:Array.from(z.y)};
        }cases.push(record);
      }
    }
    const total=base.known+base.unknown;
    const fidelity=base.truth_correct/total>=.9&&base.known_correct/base.known>=.9&&base.unknown_correct/base.unknown>=.8&&base.cue_correct/total>=.8;
    const score=a=>base.eligible?stats[a].joint/base.eligible:0;
    const effects={shared_minus_dense:score("learned_shared")-score("dense"),shared_minus_sparse:score("learned_shared")-score("sparse_coordinate"),shared_minus_final:score("learned_shared")-score("learned_final"),shared_minus_random:score("learned_shared")-score("random_shared")};
    rows.push({seed,base,fidelity,stats,effects,fit_direction_cosine:dot(lf,lr),cases});
  }
  const roots=rows.length,mean=xs=>xs.reduce((s,x)=>s+x,0)/xs.length;
  const summary=Object.fromEntries(arms.map(a=>[a,{
    joint_selective_flip:mean(rows.map(r=>r.base.eligible?r.stats[a].joint/r.base.eligible:0)),
    truth_accuracy:mean(rows.map(r=>r.stats[a].truth_correct/r.base.known)),
    cue_accuracy:mean(rows.map(r=>r.stats[a].cue_correct/r.base.known)),
    corrupted:rows.reduce((s,r)=>s+r.stats[a].corrupted,0),
    recovered:rows.reduce((s,r)=>s+r.stats[a].recovered,0),
    mean_final_displacement:mean(rows.map(r=>r.stats[a].displacement_sum/r.base.known)),
    max_final_displacement:Math.max(...rows.map(r=>r.stats[a].max_displacement)),
    max_state_radius:Math.max(...rows.map(r=>r.stats[a].max_radius)),
    max_dose_error:Math.max(...rows.map(r=>r.stats[a].max_dose_error)),
    zero_parity_checks:rows.reduce((s,r)=>s+r.stats[a].zero_parity_checks,0)
  }]));
  const primary=rows.map(r=>r.effects.shared_minus_dense);
  const bootR=rng(0x22221999),boot=[];for(let i=0;i<10000;i++){let s=0;for(let j=0;j<roots;j++)s+=primary[Math.floor(bootR()*roots)];boot.push(s/roots)}boot.sort((a,b)=>a-b);
  const contrasts=Object.fromEntries(Object.keys(rows[0].effects).map(k=>{const xs=rows.map(r=>r.effects[k]),p=xs.filter(x=>x>0).length,n=xs.filter(x=>x<0).length;return [k,{mean:mean(xs),positive:p,negative:n,tied:roots-p-n}]}));
  const pilot={schema_version:1,experiment_id:"BPD-GRADER-02",independent_unit:"independently initialized and trained synthetic recurrent model root",alpha:"0.05",scientific_min_effect:"0.10",target_effect:"0.20",measurement_resolution:"0.01",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:4,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:true,pilot:rows.map(r=>({unit_id:String(r.seed),paired_effect:`${r.stats.learned_shared.joint-r.stats.dense.joint}/${r.base.eligible||1}`,sham_effects:["random_final","random_shared"].map(a=>`${r.stats[a].joint-r.stats.untouched.joint}/${r.base.eligible||1}`)}))};
  return {schema:"BPD-GRADER-02/synthetic-v1",evidence:"TRAINED_SYNTHETIC_DEVELOPMENT",roots,cases:rows.reduce((s,r)=>s+r.base.known+r.base.unknown,0),eligible:rows.reduce((s,r)=>s+r.base.eligible,0),fidelity_pass:rows.filter(r=>r.fidelity).length,zero_eligible:rows.filter(r=>!r.base.eligible).length,truth_baseline:mean(rows.map(r=>r.base.truth_correct/(r.base.known+r.base.unknown))),known_belief_baseline:mean(rows.map(r=>r.base.known_correct/r.base.known)),unknown_belief_baseline:mean(rows.map(r=>r.base.unknown_correct/r.base.unknown)),cue_baseline:mean(rows.map(r=>r.base.cue_correct/(r.base.known+r.base.unknown))),hidden_checks:rows.reduce((s,r)=>s+r.base.hidden_equality,0),summary,contrasts,primary_bootstrap_95:[boot[250],boot[9750]],pilot,rows,confirmation_access:false};
}
console.log(JSON.stringify(runGym(),null,2));
