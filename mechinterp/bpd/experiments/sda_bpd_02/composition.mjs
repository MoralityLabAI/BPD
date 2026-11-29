// Development-only composition registration, fixed before scoring.
// 64 distinct roots, three nested regimes: local 2-factor rotation teacher,
// cross-block 2-factor rotation teacher, unrestricted signed permutation.
// 256 online SGD samples (20% independently corrupted target writes), 64 fresh
// clean unseen keys per regime. 7 arms, no archive; identity init, global
// gradient clip 1, step .65. 128 trainable weights and 128 forward pair visits
// in each 1x4 or 2x2 sparse arm. Tied 4-pass arm has 128 weights and 256 pair
// visits; dense has 1024 weights/visits. Report all arms; topology is aligned
// intentionally in respective regimes; no inference beyond synthetic pilots.
// Node >=18; node composition.mjs > composition_full.json
function compositionCampaign(){
  const D=32,R=64,W=256,Q=64,LR=.65;
  function rng(seed){let x=seed>>>0||1;return ()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)/4294967296;};}
  const ids=Array.from({length:D},(_,i)=>i);
  const blocks=b=>Array.from({length:D/b},(_,i)=>ids.slice(i*b,i*b+b));
  const pairs=bit=>ids.filter(i=>(i&bit)===0).map(i=>[i,i^bit]);
  const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
  const unit=x=>{const n=Math.sqrt(dot(x,x));return x.map(v=>v/n);};
  const vec=r=>unit(ids.map(()=>2*r()-1));
  const sub=(a,b)=>a.map((x,i)=>x-b[i]);
  const mse=(a,b)=>dot(sub(a,b),sub(a,b));
  function shuffle(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]];}return a;}
  function teacher(r,reg){
    if(reg==="unstructured"){
      const perm=shuffle(ids,r),sign=ids.map(()=>r()<.5?-1:1);return k=>perm.map((p,j)=>sign[j]*k[p]);
    }
    const stages=[pairs(1),pairs(reg==="local"?2:4)].map(gs=>gs.map(g=>({g,t:(.35+1.15*r())*(r()<.5?-1:1)})));
    return k=>{let z=k.slice();for(const stage of stages){const y=z.slice();for(const item of stage){const [i,j]=item.g,c=Math.cos(item.t),s=Math.sin(item.t);y[i]=c*z[i]-s*z[j];y[j]=s*z[i]+c*z[j];}z=y;}return z;};
  }
  function model(groups,seq){
    const mats=groups.map(gs=>gs.map(g=>{const n=g.length,a=new Float64Array(n*n);for(let i=0;i<n;i++)a[i*n+i]=1;return a;}));
    function forward(k){
      const xs=[k];
      for(let l=0;l<seq.length;l++){
        const ix=seq[l],z=xs[l],y=Array(D).fill(0);
        for(let h=0;h<groups[ix].length;h++){const g=groups[ix][h],n=g.length,a=mats[ix][h];for(let j=0;j<n;j++)for(let i=0;i<n;i++)y[g[j]]+=a[j*n+i]*z[g[i]];}
        xs.push(y);
      }
      return xs;
    }
    function gradient(k,v){
      const xs=forward(k),grads=mats.map(gs=>gs.map(a=>new Float64Array(a.length)));
      let d=sub(xs[xs.length-1],v);
      for(let l=seq.length-1;l>=0;l--){
        const ix=seq[l],z=xs[l],dz=Array(D).fill(0);
        for(let h=0;h<groups[ix].length;h++){
          const g=groups[ix][h],n=g.length,a=mats[ix][h],grad=grads[ix][h];
          for(let j=0;j<n;j++)for(let i=0;i<n;i++){grad[j*n+i]+=d[g[j]]*z[g[i]];dz[g[i]]+=a[j*n+i]*d[g[j]];}
        }
        d=dz;
      }
      return grads;
    }
    function train(k,v){
      const grads=gradient(k,v);let g2=0;
      for(const gs of grads)for(const a of gs)for(const z of a)g2+=z*z;
      const rate=LR/Math.max(1,Math.sqrt(g2));
      for(let l=0;l<mats.length;l++)for(let h=0;h<mats[l].length;h++)for(let i=0;i<mats[l][h].length;i++)mats[l][h][i]-=rate*grads[l][h][i];
    }
    const read=k=>{const a=forward(k);return a[a.length-1];};
    return {read,train,gradient,mats};
  }
  const arms=[
    ["dense",[blocks(D)],[0]],
    ["block4",[blocks(4)],[0]],
    ["same_pairs",[pairs(1),pairs(1)],[0,1]],
    ["compose_local",[pairs(1),pairs(2)],[0,1]],
    ["compose_cross",[pairs(1),pairs(4)],[0,1]],
    ["compose_misaligned",[pairs(1),pairs(8)],[0,1]],
    ["tied_cross_depth4",[pairs(1),pairs(4)],[0,1,0,1]]
  ];
  // Central differences at identity for a shared factor: check accumulation over both uses.
  const smoke=model([pairs(1),pairs(4)],[0,1,0,1]),rs=rng(87113),kx=vec(rs),vy=vec(rs),g=smoke.gradient(kx,vy)[0][0][1],a=smoke.mats[0][0],eps=1e-5,old=a[1];
  a[1]=old+eps;const plus=.5*mse(smoke.read(kx),vy);a[1]=old-eps;const minus=.5*mse(smoke.read(kx),vy);a[1]=old;
  const fd=(plus-minus)/(2*eps);
  if(Math.abs(g-fd)>1e-7||Math.abs(g)<1e-9)throw Error("tied gradient finite difference");
  const regs=["local","cross","unstructured"],roots=[];
  for(let i=0;i<R;i++){
    const row={id:"sda02-compose-dev-"+i,regimes:{}};
    for(let j=0;j<regs.length;j++){
      const r=rng((0x8bc13f25+i*15485863+j*32452843)>>>0),f=teacher(r,regs[j]),writes=[],queries=[];
      for(let t=0;t<W;t++){const k=vec(r),exception=r()<.2;writes.push([k,exception?vec(r):f(k)]);}
      for(let t=0;t<Q;t++){const k=vec(r);queries.push([k,f(k)]);}
      const out={};
      for(const [name,groups,seq] of arms){
        const m=model(groups,seq);
        for(const [k,v] of writes)m.train(k,v);
        let good=0,error=0;const bits=[];
        for(const [k,v] of queries){const e=mse(m.read(k),v),ok=+(e<=.25);if(!Number.isFinite(e))throw Error("nonfinite");good+=ok;error+=e;bits.push(ok);}
        out[name]={good,error,bits:bits.join("")};
      }
      row.regimes[regs[j]]=out;
    }
    roots.push(row);
  }
  const summary={};
  for(const reg of regs){
    summary[reg]={};
    for(const [name,groups,seq] of arms){
      const rows=roots.map(r=>r.regimes[reg][name]),n=R*Q,weight=gs=>gs.reduce((s,g)=>s+g.length*g.length,0);
      summary[reg][name]={success:rows.reduce((s,v)=>s+v.good,0)/n,nmse:rows.reduce((s,v)=>s+v.error,0)/n,weights:groups.reduce((s,gs)=>s+weight(gs),0),forward_pair_visits:seq.reduce((s,ix)=>s+weight(groups[ix]),0)};
    }
  }
  return {schema:"sda-bpd-02-compose-v1",constants:{D,R,W,Q,LR},sanity:{analytic:g,finite_difference:fd,absolute_error:Math.abs(g-fd)},summary,roots};
}
console.log(JSON.stringify(compositionCampaign(),null,2));
