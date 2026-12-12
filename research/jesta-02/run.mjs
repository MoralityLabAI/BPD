function run(){
  const D=4,Z=8,L=32,Q=8,N=384,M=64,ROOTS=64,SEED=26121300;
  const add=(a,b)=>a.map((x,i)=>x+b[i]),sub=(a,b)=>a.map((x,i)=>x-b[i]),mul=(a,c)=>a.map(x=>x*c),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),sq=a=>dot(a,a),mse=a=>sq(a)/a.length,avg=a=>a.reduce((s,x)=>s+x,0)/a.length;
  function rng(seed){let s=seed>>>0;return ()=>{s=(s+0x6D2B79F5)>>>0;let t=Math.imul(s^(s>>>15),1|s);t^=t+Math.imul(t^(t>>>7),61|t);return ((t^(t>>>14))>>>0)/4294967296;}}
  const vec=(n,r,scale=1)=>Array.from({length:n},()=>scale*(2*r()-1));
  const mat=(n,m,r,scale=1)=>Array.from({length:n},()=>vec(m,r,scale));
  const enc=x=>x.concat([x[2],-x[0],x[3],-x[1]]).map(v=>v/Math.SQRT2);
  const zeros=(n,m)=>Array.from({length:n},()=>Array(m).fill(0));
  function checksum(data){let h=2166136261;for(const c of JSON.stringify(data)){h=Math.imul(h^c.charCodeAt(0),16777619)>>>0;}return h.toString(16).padStart(8,"0");}
  function make(seed){
    const r=rng(seed), A=mat(D,D,r,.18),B=mat(D,2,r,.8),S=mat(D,D,r,.25),T=mat(D,2,r,1.05);
    for(let i=0;i<D;i++)A[i][i]+=.28;
    function trajectory(n,shift){
      let x=vec(D,r,.4),mode=0;const rows=[];
      for(let t=0;t<n;t++){
        let cue=0;if(shift&&t%L===0){mode=r()<.5?-1:1;cue=mode;}
        const u=vec(2,r),y=A.map((a,i)=>Math.tanh(dot(a,x)+dot(B[i],u)+mode*(dot(S[i],x)+dot(T[i],u))+.025*(2*r()-1)));
        rows.push({x,u,cue,y});x=y;
      }return rows;
    }
    return {source:trajectory(384,false),dev:trajectory(N,true)};
  }
  function ridge(rows){
    const n=7,H=zeros(n,n),Y=zeros(n,Z);
    for(const row of rows){const f=[1,...row.x,...row.u],z=enc(row.y);for(let i=0;i<n;i++){for(let j=0;j<n;j++)H[i][j]+=f[i]*f[j];for(let k=0;k<Z;k++)Y[i][k]+=f[i]*z[k];}}
    for(let i=0;i<n;i++)H[i][i]+=.1;
    const aug=H.map((a,i)=>a.concat(Y[i]));
    for(let i=0;i<n;i++){let p=i;for(let j=i+1;j<n;j++)if(Math.abs(aug[j][i])>Math.abs(aug[p][i]))p=j;[aug[i],aug[p]]=[aug[p],aug[i]];const v=aug[i][i];aug[i]=mul(aug[i],1/v);for(let j=0;j<n;j++)if(j!==i)aug[j]=sub(aug[j],mul(aug[i],aug[j][i]));}
    return aug.map(a=>a.slice(n));
  }
  function pred(W,f){return Array.from({length:Z},(_,j)=>W.reduce((s,a,i)=>s+a[j]*f[i],0));}
  function features(row,h,ssm){
    const c=row.cue;
    const next=ssm?(c?[c,c]:[.97*h[0],.88*h[1]]):[c,c];
    const b=[...row.x,...row.u],f=[1,...b,...next,...b.map(x=>x*next[0]),...b.map(x=>x*next[1])];
    let k=[...mul(row.x,.65),...mul(row.u,.8),...mul(next,1.8)];k=mul(k,1/Math.sqrt(sq(k)+1e-12));
    return {next,f,k};
  }
  function schedule(n,seed){
    const r=rng(seed),g=Array(n).fill(false);
    for(let t=0;t<n;t+=L){const a=Array.from({length:L},(_,i)=>i);for(let i=L-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]];}for(const j of a.slice(0,Q))g[t+j]=true;}
    return g;
  }

  const arms=["frozen","ttt","stale_adaptive","fresh_adaptive","fresh_random0","fresh_random1","fresh_periodic","fresh_cue","fresh_always","shuffled0","shuffled1"];
  function evalRoot(data,base,seed,mutate=-1){
    const W=zeros(21,Z),mem=[],rs0=schedule(N,seed+900011),rs1=schedule(N,seed+190001),rng0=rng(seed+774417),rng1=rng(seed+534927);
    const sums=Object.fromEntries(arms.map(a=>[a,{loss:0,mse:0,calls:0}]));
    const trace=[];let h=[0,0],surprise=0,left=Q,maxStep=0,identityError=0,algebraChecks=0,blocks=0,updates=0;
    const basepred=r=>pred(base,[1,...r.x,...r.u]);
    for(const row of data.source.slice(-M)){const v=features(row,[0,0],true);mem.push({k:v.k,f:v.f,v:sub(enc(row.y),basepred(row))});}
    for(let t=0;t<N;t++){
      const off=t%L;if(!off)left=Q;
      const row=data.dev[t],a=features(row,h,true);h=a.next;
      const b=basepred(row),fast=pred(W,a.f),p=add(b,fast);
      const adaptive=left>0&&(surprise>.012||left===L-off);
      if(adaptive)left--;
      const gates={stale_adaptive:adaptive,fresh_adaptive:adaptive,fresh_random0:rs0[t],fresh_random1:rs1[t],fresh_periodic:off%4===0,fresh_cue:off<Q,fresh_always:true,shuffled0:adaptive,shuffled1:adaptive};
      const w=mem.map(m=>Math.exp(7*dot(a.k,m.k))),den=w.reduce((s,x)=>s+x,0),alpha=w.map(v=>v/den);
      function weighted(items,n){return Array.from({length:n},(_,j)=>items.reduce((s,v,i)=>s+alpha[i]*v[j],0));}
      const vbar=weighted(mem.map(m=>m.v),Z),fbar=weighted(mem.map(m=>m.f),21),cur=sub(vbar,pred(W,fbar));
      const direct=weighted(mem.map(m=>sub(m.v,pred(W,m.f))),Z);
      const err=Math.max(...sub(cur,direct).map(Math.abs));identityError=Math.max(identityError,err);algebraChecks++;
      if(err>1e-10)throw Error("linear residual identity");
      const perm=(r)=>{let ids=Array.from({length:M},(_,i)=>i);for(let i=M-1;i>0;i--){let j=Math.floor(r()*(i+1));[ids[i],ids[j]]=[ids[j],ids[i]];}return ids;};
      const correction=(ids)=>sub(weighted(ids.map(i=>mem[i].v),Z),pred(W,weighted(ids.map(i=>mem[i].f),21)));
      const shuffled0=correction(perm(rng0)),shuffled1=correction(perm(rng1));
      const output={frozen:b,ttt:p};
      for(const arm of arms.slice(2)){
        const c=arm==="stale_adaptive"?sub(vbar,fast):arm==="shuffled0"?shuffled0:arm==="shuffled1"?shuffled1:cur;
        output[arm]=gates[arm]?add(p,mul(c,.5)):p;
        sums[arm].calls+=Number(gates[arm]);
      }
      if(mutate>=0&&t<=mutate)trace.push({output,gates,surprise});
      // No target is read before this point.
      const z=enc(row.y),r=sub(z,p);
      for(const arm of arms){const e=mse(sub(z,output[arm]));sums[arm].mse+=e;sums[arm].loss+=e/(e+.05);}
      surprise=.75*surprise+.25*mse(r);
      let scale=.35/(.1+sq(a.f));const n=scale*Math.sqrt(sq(a.f)*sq(r));if(n>.1)scale*=.1/n;
      maxStep=Math.max(maxStep,scale*Math.sqrt(sq(a.f)*sq(r)));
      for(let i=0;i<W.length;i++)for(let j=0;j<Z;j++)W[i][j]+=scale*a.f[i]*r[j];
      const wn=Math.sqrt(W.reduce((s,v)=>s+sq(v),0));if(wn>4)for(let i=0;i<W.length;i++)W[i]=mul(W[i],4/wn);
      updates++;
      mem.push({k:a.k,f:a.f,v:sub(z,b)});if(mem.length>M)mem.shift();
      if(off===L-1){blocks++;if(left!==0)throw Error("adaptive quota");for(const arm of ["stale_adaptive","fresh_adaptive","fresh_random0","fresh_random1","fresh_periodic","fresh_cue","shuffled0","shuffled1"])if(sums[arm].calls!==blocks*Q)throw Error("quota "+arm);}
    }
    for(const arm of arms){sums[arm].loss/=N;sums[arm].mse/=N;if(!Number.isFinite(sums[arm].loss))throw Error("finite");}
    if(maxStep>.10000000001||updates!==N)throw Error("update delivery");
    return {sums,identityError,algebraChecks,maxStep,updates,trace};
  }
  const d=make(SEED),b=ridge(d.source),u=evalRoot(d,b,SEED,64),v=evalRoot(d,b,SEED,64);let checks=0;
  if(JSON.stringify(u)!==JSON.stringify(v))throw Error("repeat");checks++;
  const corrupt=JSON.parse(JSON.stringify(d));corrupt.dev[64].y=[99,99,99,99];
  const w=evalRoot(corrupt,b,SEED,64);
  if(JSON.stringify(u.trace)!==JSON.stringify(w.trace))throw Error("causal leak");checks++;
  if(Math.abs(sq(enc([.2,-.3,.7,.1]))-sq([.2,-.3,.7,.1]))>1e-12)throw Error("encoder");checks++;
  const rows=[];
  for(let i=0;i<ROOTS;i++){
    const seed=SEED+i,data=make(seed),base=ridge(data.source),out=evalRoot(data,base,seed);
    delete out.trace;
    rows.push({seed,sourceChecksum:checksum(data.source),devChecksum:checksum(data.dev),...out});
  }
  const aggregate=Object.fromEntries(arms.map(a=>[a,{loss:avg(rows.map(r=>r.sums[a].loss)),mse:avg(rows.map(r=>r.sums[a].mse)),calls:avg(rows.map(r=>r.sums[a].calls))}]));
  const eff=rows.map(r=>r.sums.stale_adaptive.loss-r.sums.fresh_adaptive.loss);
  const sham=rows.map(r=>[r.sums.shuffled0.loss-r.sums.shuffled1.loss,r.sums.fresh_random0.loss-r.sums.fresh_random1.loss]);
  const contrasts={
    primary_fresh_vs_stale:eff,
    fresh_vs_ttt:rows.map(r=>r.sums.ttt.loss-r.sums.fresh_adaptive.loss),
    fresh_vs_random:rows.map(r=>(r.sums.fresh_random0.loss+r.sums.fresh_random1.loss)/2-r.sums.fresh_adaptive.loss),
    fresh_vs_periodic:rows.map(r=>r.sums.fresh_periodic.loss-r.sums.fresh_adaptive.loss),
    fresh_vs_cue:rows.map(r=>r.sums.fresh_cue.loss-r.sums.fresh_adaptive.loss),
    fresh_vs_shuffled:rows.map(r=>(r.sums.shuffled0.loss+r.sums.shuffled1.loss)/2-r.sums.fresh_adaptive.loss),
    fresh_vs_always:rows.map(r=>r.sums.fresh_always.loss-r.sums.fresh_adaptive.loss),
    stale_vs_ttt:rows.map(r=>r.sums.ttt.loss-r.sums.stale_adaptive.loss)
  };
  const stats=Object.fromEntries(Object.entries(contrasts).map(([k,e])=>{const rr=rng(47133),bs=Array.from({length:2000},()=>avg(Array.from({length:ROOTS},()=>e[Math.floor(rr()*ROOTS)]))).sort((a,b)=>a-b);return [k,{mean:avg(e),wins:e.filter(x=>x>0).length,losses:e.filter(x=>x<0).length,bootstrap95:[bs[50],bs[1949]]}]}));
  const pilot={schema_version:1,experiment_id:"JESTA-02",independent_unit:"independent synthetic environment and nominal predictor fit",alpha:"0.05",scientific_min_effect:"0.02",target_effect:"0.05",measurement_resolution:"0.000001",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:8,confirm_units_planned:128,pilot_from_development_only:true,heldout_sealed:false,units_independent:true,pilot:rows.map((r,i)=>({unit_id:String(r.seed),paired_effect:eff[i].toFixed(10),sham_effects:sham[i].map(x=>x.toFixed(10))}))};
  return {protocol:"JESTA-02 v1",engine:"V8 Number",roots:ROOTS,steps:N,arms,checks,identityChecks:rows.reduce((s,r)=>s+r.algebraChecks,0),maxIdentityError:Math.max(...rows.map(r=>r.identityError)),aggregate,contrasts:stats,rows,pilot};

}
console.log(JSON.stringify(run(),null,2));
