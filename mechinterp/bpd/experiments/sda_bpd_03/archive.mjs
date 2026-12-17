// SDA-BPD-03 archive DEVELOPMENT registration; fixed before scoring.
// 64 fresh roots x stable(local teacher), abrupt(global teacher), cyclic(global teacher).
// 64 initial keys, 96 overwrite events, two reads/event; keys in near-collision pairs.
// 16 arms. Access features from 128 historical tags then only previous read tags.
// Primary drift_reserve minus ema_reserve, +8pp floor, +15pp target, one contrast.
// Four causal detector delays (4/8/16/32 accesses) vs same EMA-reserve baseline:
// timing controls, not independent placebo mechanisms or physically equal doses.
// 95/95 root-level tolerance; confirmation unsealed and prohibited.
// All hybrids 12 slots, 3 residual reserve when indicated; 13 archive-only.
// Shared predictor budget 61 logical scalar slots (3x8 + 33 delay ring + 4 metadata);
// archive records 69 (2*32 + id/group/time/tie/loss); dense 1024.
// All cores use online delta; known-ID overwrite invalidates stale archive entry.
// Gate uses observable group tag and .025 top-two cosine margin, no target ID.
// Oracle uses true current weights on write only; not available to actual policies.
// Predictors only see tags after reads; no cache refill from evicted values.
// Float64 logical budget, no measured heap/CPU equality. No native BPD claim.
// Node >=18: node archive.mjs > archive_full.json
function archiveCampaign(){
  const D=32,G=8,B=4,N=64,R=64,T=96,Q=2,H=128,C=12,CO=13,RES=3;
  function rng(seed){let x=seed>>>0||1;return()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return(x>>>0)/4294967296;};}
  function dot(a,b){let s=0;for(let i=0;i<a.length;i++)s+=a[i]*b[i];return s;}
  const norm=x=>{const n=Math.sqrt(dot(x,x));return x.map(z=>z/n);};
  const vec=r=>norm(Array.from({length:D},()=>2*r()-1));
  const sub=(a,b)=>a.map((x,i)=>x-b[i]);
  const error=(a,b)=>{const d=sub(a,b);return dot(d,d);};
  function shuffle(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]];}return a;}
  function sample(weights,r){let x=r()*weights.reduce((a,b)=>a+b,0);for(let i=0;i<weights.length;i++){x-=weights[i];if(x<0)return i;}return weights.length-1;}
  const ids=Array.from({length:D},(_,i)=>i),groups=Array.from({length:G},(_,i)=>i);
  function world(seed,reg){
    const r=rng(seed),perm=reg==="stable"?Array.from({length:D/B},(_,i)=>shuffle(ids.slice(i*B,i*B+B),r)).flat():shuffle(ids,r),sign=ids.map(()=>r()<.5?-1:1);
    const hot=shuffle(groups,r),weights=t=>{let p=Array(G).fill(1),phase=reg==="stable"?0:reg==="abrupt"?(t>=T/2?1:0):Math.floor(t/(T/4))%4;for(const g of hot.slice(phase*2,phase*2+2))p[g]=8;return p;};
    const keys=[],tags=[];
    for(let i=0;i<N;i+=2){const a=vec(r),n=vec(r);keys.push(a,norm(a.map((x,j)=>x+.22*n[j])));const g=(i/2)%G;tags.push(g,i%4===0?g:(g+1)%G);}
    const init=[],events=[],active=[];
    function write(id,t){const k=keys[id],v=r()<.25?vec(r):perm.map((p,j)=>sign[j]*k[p]);const a={id,g:tags[id],k,v,t,tie:r()};active[id]=a;return a;}
    for(const id of shuffle(Array.from({length:N},(_,i)=>i),r))init.push(write(id,-1));
    const past=Array.from({length:H},()=>sample(weights(0),r));
    for(let t=0;t<T;t++){
      const id=Math.floor(r()*N),a=write(id,t),p=weights(t),qq=[];
      for(let j=0;j<Q;j++){const g=sample(p,r),candidate=active.filter(x=>x.g===g),v=candidate[Math.floor(r()*candidate.length)],exact=r()<.5,n=vec(r);qq.push({id:v.id,g:v.g,k:exact?v.k:norm(v.k.map((x,k)=>x+.08*n[k])),v:v.v,t,exact});}
      events.push({write:a,queries:qq,p});
    }
    return{init,past,events};
  }
  // The feature schedule uses only previously observed access tags.
  function features(w){
    let fast=Array(G).fill(1/G),slow=fast.slice(),hist=[];
    function obs(g){for(let i=0;i<G;i++){fast[i]=.90*fast[i]+.10*+(i===g);slow[i]=.985*slow[i]+.015*+(i===g);}
      hist.push(Math.max(0,Math.min(1,(.5*fast.reduce((s,x,i)=>s+Math.abs(x-slow[i]),0)-.08)/.30)));if(hist.length>33)hist.shift();}
    for(const g of w.past)obs(g);
    const frozen=slow.slice();
    const snapshot=()=>({fast:fast.slice(),frozen,lambda:hist[hist.length-1]||0,delays:[4,8,16,32].map(k=>hist[Math.max(0,hist.length-1-k)]||0)});
    const initial=snapshot(),steps=[];
    for(const e of w.events){steps.push(snapshot());for(const q of e.queries)obs(q.g);}
    return{initial,steps};
  }
  function core(dense,none){
    const b=none?0:dense?D:B,a=new Float64Array(D*b);
    function read(k){const y=Array(D).fill(0);if(!b)return y;for(let j=0;j<D;j++){const start=Math.floor(j/b)*b;let s=0;for(let i=0;i<b;i++)s+=a[j*b+i]*k[start+i];y[j]=s;}return y;}
    function write(k,v){const e=sub(v,read(k));if(!b)return dot(e,e);for(let start=0;start<D;start+=b){let den=1e-12;for(let i=0;i<b;i++)den+=k[start+i]**2;for(let j=start;j<start+b;j++)for(let i=0;i<b;i++)a[j*b+i]+=.8*e[j]*k[start+i]/den;}return dot(e,e);}
    return{read,write};
  }
  const arms=[
    {n:"dense",m:"none",cap:0,res:0,dense:true},
    {n:"residual",m:"residual",cap:C,res:0},
    {n:"uniform",m:"uniform",cap:C,res:0},
    {n:"recency",m:"recency",cap:C,res:0},
    {n:"frozen",m:"frozen",cap:C,res:0},
    {n:"ema",m:"ema",cap:C,res:0},
    {n:"ema_reserve",m:"ema",cap:C,res:RES},
    {n:"drift",m:"drift",cap:C,res:0},
    {n:"drift_reserve",m:"drift",cap:C,res:RES},
    {n:"drift_reserve_ungated",m:"drift",cap:C,res:RES,ungated:true},
    {n:"archive_only",m:"drift",cap:CO,res:RES,none:true},
    {n:"oracle_reserve",m:"oracle",cap:C,res:RES},
    ...[0,1,2,3].map(i=>({n:"delay"+i,m:"delay"+i,cap:C,res:RES}))
  ];
  function run(w,f,a){
    const c=core(a.dense,a.none);let cache=[];
    function admit(entry,feat,p){
      const loss=c.write(entry.k,entry.v);if(!a.cap)return;
      const cand=cache.filter(x=>x.id!==entry.id);cand.push({...entry,loss});
      function score(x){
        if(a.m==="residual")return x.loss;
        if(a.m==="uniform")return x.tie;
        if(a.m==="recency")return x.t;
        if(a.m==="frozen")return feat.frozen[x.g]*x.loss;
        if(a.m==="oracle")return p[x.g]*x.loss;
        const l=a.m==="drift"?feat.lambda:a.m.startsWith("delay")?feat.delays[+a.m.slice(5)]:0;
        return ((1-l)*feat.fast[x.g]+l/G)*x.loss;
      }
      const reserve=cand.slice().sort((x,y)=>y.loss-x.loss||y.tie-x.tie).slice(0,a.res);
      const seen=new Set(reserve.map(x=>x.id));
      cache=reserve.concat(cand.filter(x=>!seen.has(x.id)).sort((x,y)=>score(y)-score(x)||y.tie-x.tie).slice(0,a.cap-reserve.length));
      if(cache.length>a.cap||new Set(cache.map(x=>x.id)).size!==cache.length)throw Error("cache invariant");
    }
    for(const entry of w.init)admit(entry,f.initial,w.events[0].p);
    let good=0,err=0,hit=0,wrong=0,miss=0,gateReject=0;const byPhase=Array.from({length:4},()=>({n:0,good:0,hit:0,wrong:0})),bits=[],retrieved=[];
    for(let t=0;t<T;t++){
      const e=w.events[t];admit(e.write,f.steps[t],e.p);
      for(const q of e.queries){
        let best=null,bestSim=.85,second=-1;
        for(const x of cache){
          if(!a.ungated&&x.g!==q.g)continue;
          const s=dot(x.k,q.k);
          if(s>bestSim){second=bestSim;bestSim=s;best=x;}else if(s>second)second=s;
        }
        if(best&&!a.ungated&&second>.85&&bestSim-second<.025){best=null;gateReject++;}
        const y=best?c.read(sub(q.k,best.k)).map((z,j)=>z+best.v[j]):c.read(q.k),loss=error(y,q.v),ok=+(loss<=.25),h=+(best?.id===q.id),bad=+(!!best&&best.id!==q.id);
        if(!Number.isFinite(loss))throw Error("nonfinite");
        good+=ok;err+=loss;hit+=h;wrong+=bad;miss+=+!best;bits.push(ok);retrieved.push(best?.id??-1);
        const ph=byPhase[Math.floor(t/(T/4))];ph.n++;ph.good+=ok;ph.hit+=h;ph.wrong+=bad;
      }
    }
    return{good,err,hit,wrong,miss,gateReject,byPhase,bits:bits.join(""),retrieved};
  }
  const regimes=["stable","abrupt","cyclic"],roots=[];
  for(let i=0;i<R;i++){
    const row={id:"sda03-archive-dev-"+i,regimes:{}};
    for(let j=0;j<regimes.length;j++){
      const w=world((0x6197ac53+i*15485863+j*32452843)>>>0,regimes[j]),f=features(w),results={};
      for(const a of arms)results[a.n]=run(w,f,a);
      row.regimes[regimes[j]]={queryIds:w.events.flatMap(e=>e.queries.map(q=>q.id)),queryTags:w.events.flatMap(e=>e.queries.map(q=>q.g)),lambda:f.steps.map(x=>x.lambda),arms:results};
    }
    roots.push(row);
  }
  const summary={};
  for(const reg of regimes){summary[reg]={};for(const a of arms){const rows=roots.map(r=>r.regimes[reg].arms[a.n]),n=R*T*Q,s=k=>rows.reduce((z,x)=>z+x[k],0);
    summary[reg][a.n]={success:s("good")/n,nmse:s("err")/n,hit:s("hit")/n,wrong:s("wrong")/n,gateReject:s("gateReject")/n,phases:Array.from({length:4},(_,i)=>rows.reduce((z,x)=>z+x.byPhase[i].good,0)/(n/4)),logical_words:a.dense?D*D:(a.none?0:D*B)+61+a.cap*69};}}
  const pilot=roots.map(r=>{const score=a=>regimes.reduce((s,k)=>s+r.regimes[k].arms[a].good,0)/(regimes.length*T*Q);return{unit_id:r.id,paired_effect:String(score("drift_reserve")-score("ema_reserve")),sham_effects:Array.from({length:4},(_,i)=>String(score("delay"+i)-score("ema_reserve")))};});
  return{schema:"sda-bpd-03-archive-v1",constants:{D,G,B,N,R,T,Q,H,C,CO,RES},summary,pilot,roots};
}
console.log(JSON.stringify(archiveCampaign(),null,2));
