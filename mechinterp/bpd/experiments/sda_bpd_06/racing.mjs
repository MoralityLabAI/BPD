// SDA-BPD-06 prospective DEVELOPMENT registration. Derived from SDA05 pinned blob ed82ba381f65d2bd74ac83ffe43742e31f2d9900.
// 8 independent selector fits, each 16 distinct training roots and 8 distinct evaluation roots (128 train,64 dev).
// Four training families, four distinct evaluation mixtures, balanced within each fit.
// Primary feature2 vs training-fixed2, same two-candidate/48 validation example budget.
// Frozen bounded validation per-example loss l/(1+l); lower is better; primary test gain fixed2 minus feature2.
// Root-cluster unit is independent fit + its 8 nested evaluation roots; min .02, target .05, 4 shared-fit shuffled controls.
// Operational gate feature2 vs full: raw mean error gap <= .02, validation <= 72 and <=3 candidates; descriptive, no noninferiority claim.
// Full 6x24=144, full8=48, top2 2x24=48, feature3 halving 3x8+2x12=48, confidence top2 8/16/24 paired bounded Hoeffding looks.
// Confidence bound applies only within the shortlist and noisy validation distribution, not clean error or unseen menu; uncertified at cap.
// Dense escape compares bounded full-24 validation gap >.03, charged 1088 words if selected, separate max-budget diagnostic.
// Fixed selector reserve 64 words for all methods for consistent accounting, not actual RAM. All compact <=352 words.
// Candidate construction truly lazy per policy, common ridge/route/features prepared once and separately timed; audit separately builds all seven.
// Shared fit/route/features can be skipped by some baselines in future; timings include only post-preparation decision; Date.now coarse.
// Factor component fits, validation MACs and observations as deterministic costs; actual heap and end-to-end hardware not qualified.
// 32/64/128/256 parity benchmark of equivalent packed block4+rank2 vs dense matrix, one synthetic operator/dimension, hot timing only.
// No sealed confirmation set, no native BPD/LM claims or paid compute. All outcomes retained. Node >=18.
function racingCampaign(){
  const D=32,F=8,FITS=8,TRAIN_PER=16,DEV_PER=8,V=24,Q=64,BUDGET=352,SELECTOR_WORDS=64;
  const ids=Array.from({length:D},(_,i)=>i);
  const roster=["block4","block8","block4_rank2","overlap_rank1","row4","lowrank4"];
  const trainFamilies=["local","rank2","overlap","permutation"],evalFamilies=["rank4_local","overlap_rank2","permutation_rank3","dense_tail_heavy"];
  function rng(seed){let x=seed>>>0||1;return()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return(x>>>0)/4294967296;};}
  function shuffle(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]];}return a;}
  function dot(a,b){let s=0;for(let i=0;i<a.length;i++)s+=a[i]*b[i];return s;}
  function unit(a){const n=Math.max(Math.sqrt(dot(a,a)),1e-15);return Float64Array.from(a,x=>x/n);}
  const vec=r=>unit(Float64Array.from(ids,()=>2*r()-1));
  const mat=()=>new Float64Array(D*D);
  const sq=a=>dot(a,a);
  const mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
  function matvec(A,x,y=new Float64Array(D)){for(let i=0;i<D;i++){let s=0;for(let j=0;j<D;j++)s+=A[i*D+j]*x[j];y[i]=s;}return y;}
  function transposeVec(A,x){const y=new Float64Array(D);for(let i=0;i<D;i++)for(let j=0;j<D;j++)y[j]+=A[i*D+j]*x[i];return y;}
  function add(A,B,alpha=1){return Float64Array.from(A,(x,i)=>x+alpha*B[i]);}
  function normMat(A){const n=Math.sqrt(D/Math.max(sq(A),1e-15));return Float64Array.from(A,x=>x*n);}
  function mix(A,B,a){return normMat(Float64Array.from(A,(x,i)=>Math.sqrt(1-a*a)*x+a*B[i]));}
  function split(a,b){return Array.from({length:a.length/b},(_,i)=>a.slice(b*i,b*i+b));}
  function blockTarget(r,b=4){const A=mat(),groups=split(shuffle(ids,r),b);
    for(const g of groups){
      const rows=[];
      for(let i=0;i<b;i++){let a=Float64Array.from(g,()=>2*r()-1);for(const z of rows){let t=dot(a,z);a=Float64Array.from(a,(x,j)=>x-t*z[j]);}rows.push(unit(a));}
      for(let i=0;i<b;i++)for(let j=0;j<b;j++)A[g[i]*D+g[j]]=rows[i][j];
    }
    return A;
  }
  function lowTarget(r,k){const A=mat();for(let c=0;c<k;c++){const u=vec(r),v=vec(r);for(let i=0;i<D;i++)for(let j=0;j<D;j++)A[i*D+j]+=u[i]*v[j];}return normMat(A);}
  function permutation(r){const A=mat(),p=shuffle(ids,r);for(let i=0;i<D;i++)A[i*D+p[i]]=r()<.5?-1:1;return A;}
  function target(f,r){
    const a=.15+.75*r();
    if(f==="local")return blockTarget(r);
    if(f==="rank2")return mix(blockTarget(r),lowTarget(r,2),a);
    if(f==="overlap")return mix(blockTarget(r),blockTarget(r),a);
    if(f==="permutation")return permutation(r);
    if(f==="rank3_local")return mix(blockTarget(r),lowTarget(r,3),a);
    if(f==="overlap_rank1")return mix(mix(blockTarget(r),blockTarget(r),.55),lowTarget(r,1),a);
    if(f==="permutation_rank2")return mix(permutation(r),lowTarget(r,2),a);
    if(f==="dense_tail")return mix(blockTarget(r),normMat(Float64Array.from(mat(),()=>2*r()-1)),a);
    if(f==="rank4_local")return mix(blockTarget(r),lowTarget(r,4),a);
    if(f==="overlap_rank2")return mix(mix(blockTarget(r),blockTarget(r),.55),lowTarget(r,2),a);
    if(f==="permutation_rank3")return mix(permutation(r),lowTarget(r,3),a);
    if(f==="dense_tail_heavy")return mix(blockTarget(r),normMat(Float64Array.from(mat(),()=>2*r()-1)),.45+.5*r());
    throw Error("family");
  }
  function samples(A,n,noise,r){return Array.from({length:n},()=>{const x=vec(r),y=r()<noise?vec(r):matvec(A,x);return[x,y];});}
  function ridge(data,p,out,lambda){
    const G=new Float64Array(p*p),Y=new Float64Array(out*p);
    for(const [x,y] of data){for(let i=0;i<p;i++)for(let j=0;j<p;j++)G[i*p+j]+=x[i]*x[j];for(let i=0;i<out;i++)for(let j=0;j<p;j++)Y[i*p+j]+=y[i]*x[j];}
    const L=new Float64Array(p*p);
    for(let i=0;i<p;i++)for(let j=0;j<=i;j++){let s=G[i*p+j]+(i===j?lambda:0);for(let k=0;k<j;k++)s-=L[i*p+k]*L[j*p+k];L[i*p+j]=i===j?Math.sqrt(s):s/L[j*p+j];}
    const B=new Float64Array(out*p);
    for(let i=0;i<out;i++){const z=new Float64Array(p);for(let j=0;j<p;j++){let s=Y[i*p+j];for(let k=0;k<j;k++)s-=L[j*p+k]*z[k];z[j]=s/L[j*p+j];}for(let j=p-1;j>=0;j--){let s=z[j];for(let k=j+1;k<p;k++)s-=L[k*p+j]*B[i*p+k];B[i*p+j]=s/L[j*p+j];}}
    return B;
  }
  function merge(A,groups){
    const left=groups.slice(),out=[];
    while(left.length){let best=-Infinity,bi=0,bj=1;
      for(let i=0;i<left.length;i++)for(let j=i+1;j<left.length;j++){let w=0;for(const a of left[i])for(const b of left[j])w+=A[a*D+b]**2+A[b*D+a]**2;if(w>best){best=w;bi=i;bj=j;}}
      out.push(left[bi].concat(left[bj]));left.splice(bj,1);left.splice(bi,1);
    }
    return out;
  }
  function partition(A){const q=merge(A,merge(A,ids.map(i=>[i])));return{q,o:merge(A,q)};}
  function mask(groups){const M=new Uint8Array(D*D);for(const g of groups)for(const i of g)for(const j of g)M[i*D+j]=1;return M;}
  function extraPairs(A,M){
    const left=ids.slice(),p=[];
    while(left.length){let bi=0,bj=1,best=-Infinity;
      for(let i=0;i<left.length;i++)for(let j=i+1;j<left.length;j++){const a=left[i],b=left[j],w=M[a*D+b]?-1:A[a*D+b]**2+A[b*D+a]**2;if(w>best){best=w;bi=i;bj=j;}}
      p.push([left[bi],left[bj]]);left.splice(bj,1);left.splice(bi,1);
    }
    return p;
  }
  function masked(A,M){return Float64Array.from(A,(x,i)=>M[i]?x:0);}
  function factor(A,k,seed){
    const r=rng(seed),res=Float64Array.from(A),U=new Float64Array(k*D),Vv=new Float64Array(k*D),L=mat();
    for(let c=0;c<k;c++){
      let v=vec(r);for(let t=0;t<9;t++)v=unit(transposeVec(res,unit(matvec(res,v))));
      const u=matvec(res,v);U.set(u,c*D);Vv.set(v,c*D);
      for(let i=0;i<D;i++)for(let j=0;j<D;j++){const z=u[i]*v[j];res[i*D+j]-=z;L[i*D+j]+=z;}
    }
    return{part:{kind:"rank",U,V:Vv,k},L};
  }
  function blockPack(A,groups){
    const b=groups[0].length,order=Uint16Array.from(groups.flat()),w=new Float64Array(D*b);let t=0;
    for(const g of groups)for(const i of g)for(const j of g)w[t++]=A[i*D+j];
    return{kind:"block",b,order,w};
  }
  function pairPack(A,p,M){const order=Uint16Array.from(p.flat()),w=new Float64Array(D);for(let h=0;h<p.length;h++){const [i,j]=p[h];w[2*h]=M[i*D+j]?0:A[i*D+j];w[2*h+1]=M[j*D+i]?0:A[j*D+i];}return{kind:"pair",order,w};}
  function rowPack(A){const ix=new Uint16Array(D*4),w=new Float64Array(D*4);for(let i=0;i<D;i++){const top=ids.slice().sort((a,b)=>Math.abs(A[i*D+b])-Math.abs(A[i*D+a])||a-b).slice(0,4);for(let k=0;k<4;k++){ix[i*4+k]=top[k];w[i*4+k]=A[i*D+top[k]];}}return{kind:"row",ix,w};}
  function hybrid(A,q,p,k,seed){
    const M=mask(q),N=Uint8Array.from(M);
    if(p)for(const [i,j] of p)N[i*D+j]=N[j*D+i]=1;
    let B=masked(A,N),L;
    for(let t=0;t<3;t++){L=factor(add(A,B,-1),k,seed+t);B=masked(add(A,L.L,-1),N);}
    return[blockPack(B,q),...(p?[pairPack(B,p,M)]:[]),L.part];
  }
  function apply(parts,x,y){
    y.fill(0);
    for(const p of parts){
      if(p.kind==="block"){const {b,order,w}=p;let t=0;for(let h=0;h<D;h+=b)for(let i=0;i<b;i++){let s=0;for(let j=0;j<b;j++)s+=w[t++]*x[order[h+j]];y[order[h+i]]+=s;}}
      else if(p.kind==="pair"){for(let i=0;i<D;i+=2){const a=p.order[i],b=p.order[i+1];y[a]+=p.w[i]*x[b];y[b]+=p.w[i+1]*x[a];}}
      else if(p.kind==="rank"){for(let c=0;c<p.k;c++){let s=0;for(let j=0;j<D;j++)s+=p.V[c*D+j]*x[j];for(let i=0;i<D;i++)y[i]+=p.U[c*D+i]*s;}}
      else if(p.kind==="row"){for(let i=0;i<D;i++)for(let j=0;j<4;j++)y[i]+=p.w[i*4+j]*x[p.ix[i*4+j]];}
      else if(p.kind==="dense")matvec(p.A,x,y);
      else throw Error("part");
    }
    return y;
  }
  function storage(parts){let words=0,bytes=0,macs=0;for(const p of parts){for(const v of Object.values(p))if(ArrayBuffer.isView(v)){words+=v.length;bytes+=v.byteLength;}if(p.kind==="block"||p.kind==="pair"||p.kind==="row")macs+=p.w.length;else if(p.kind==="rank")macs+=2*D*p.k;else macs+=D*D;}return{words,bytes,macs};}
  function loss(parts,examples){
    const y=new Float64Array(D);return examples.map(([x,v])=>{apply(parts,x,y);let s=0;for(let i=0;i<D;i++)s+=(y[i]-v[i])**2;if(!Number.isFinite(s))throw Error("nonfinite");return s;});
  }
  function exact(A,parts){const x=new Float64Array(D),y=new Float64Array(D);let s=0;for(let j=0;j<D;j++){x.fill(0);x[j]=1;apply(parts,x,y);for(let i=0;i<D;i++)s+=(y[i]-A[i*D+j])**2;}return s/D;}

  const bounded=l=>l/(1+l);
  const bmean=x=>mean(x.map(bounded));
  const argmin=(a,fn)=>a.reduce((u,v)=>fn(v)<fn(u)?v:u);
  const order=(a,fn)=>a.slice().sort((u,v)=>fn(u)-fn(v)||roster.indexOf(u)-roster.indexOf(v));
  function prepare(seed,f){
    const t=Date.now(),r=rng(seed),truth=target(f,r),n=[48,96,192][Math.floor(r()*3)],noise=[.05,.20,.35][Math.floor(r()*3)];
    const cal=samples(truth,n,noise,r),val=samples(truth,V,noise,r),test=samples(truth,Q,0,r),A=ridge(cal,D,D,.04);
    const ridgeMs=Date.now()-t,rt=Date.now(),route=partition(A),routeMs=Date.now()-rt;
    const M=mask(route.q),M8=mask(route.o),res=add(A,masked(A,M),-1),den=Math.max(sq(A),1e-12);
    const ft=Date.now(),calLoss=mean(loss([{kind:"dense",A}],cal));
    let rowConcentration=0,diag=0,maxRow=0;
    for(let i=0;i<D;i++){
      const r=Array.from(A.subarray(i*D,(i+1)*D),x=>x*x).sort((a,b)=>b-a);
      rowConcentration+=r.slice(0,4).reduce((s,x)=>s+x,0);maxRow=Math.max(maxRow,r.reduce((s,x)=>s+x,0));diag+=A[i*D+i]**2;
    }
    const features=[1,n/(n+64),calLoss/(1+calLoss),sq(res)/den,sq(add(A,masked(A,M8),-1))/den,rowConcentration/den,diag/den,maxRow/den];
    const featureMs=Date.now()-ft;
    return {seed,f,n,noise,truth,val,test,A,route,M,features,ridgeMs,routeMs,featureMs};
  }
  // Every policy constructs its own candidates, without the audit cache.
  // Construction is lazy: overlap matching and low rank fitting occur only
  // if requested. Factor component count is a deterministic work proxy.
  function factory(w,name){
    const {A,route,M,seed}=w;
    if(name==="block4")return{op:[blockPack(A,route.q)],components:0};
    if(name==="block8")return{op:[blockPack(A,route.o)],components:0};
    if(name==="block4_rank2")return{op:hybrid(A,route.q,null,2,seed^4567),components:6};
    if(name==="overlap_rank1")return{op:hybrid(A,route.q,extraPairs(A,M),1,seed^4567),components:3};
    if(name==="row4")return{op:[rowPack(A)],components:0};
    if(name==="lowrank4")return{op:[factor(A,4,seed^4567).part],components:4};
    if(name==="dense")return{op:[{kind:"dense",A}],components:0};
    throw Error("unknown candidate");
  }
  function meter(w){
    const cache=new Map(),records={},start=Date.now();let buildMs=0,validateMs=0,components=0,observations=0,macs=0;
    function get(name){
      if(!cache.has(name)){const t=Date.now(),x=factory(w,name);buildMs+=Date.now()-t;components+=x.components;cache.set(name,x.op);records[name]=[];}
      return cache.get(name);
    }
    function upto(name,n){
      const op=get(name),a=records[name],t=Date.now(),st=storage(op);
      if(n>V)throw Error("validation overrun");
      if(n>a.length){const z=loss(op,w.val.slice(a.length,n));observations+=z.length;macs+=z.length*st.macs;a.push(...z);}
      validateMs+=Date.now()-t;return bmean(a.slice(0,n));
    }
    function finish(name,extra={}){
      const op=get(name),st=storage(op),elapsedMs=Date.now()-start;
      // Selection is complete before clean evaluation; evaluation not timed.
      const test=loss(op,w.test);
      return {name,...extra,...st,budget_words:st.words+64,budget_bytes:st.bytes+512,built:[...cache.keys()],buildMs,validateMs,elapsedMs,components,observations,validation_macs:macs,validation_seen:records,test:mean(test),bounded_test:bmean(test),test_losses:test,exact:exact(w.truth,op)};
    }
    return{get,upto,finish,records};
  }
  function choose(w,method,ranked,randomOrder,fixedOrder){
    const m=meter(w);let name,certified=false,cert_margin=null,looks=0;
    if(method==="fixed"){
      name=fixedOrder[0];return m.finish(name,{looks});
    }
    if(method==="full"||method==="full8"){
      const n=method==="full"?24:8;
      name=argmin(roster,k=>m.upto(k,n));return m.finish(name,{looks:1});
    }
    const list=method.startsWith("random")?randomOrder:method.startsWith("fixed")?fixedOrder:ranked;
    if(method==="feature3_halving"){
      const top=list.slice(0,3);top.forEach(k=>m.upto(k,8));
      const finalists=order(top,k=>m.upto(k,8)).slice(0,2);
      finalists.forEach(k=>m.upto(k,20));
      name=argmin(finalists,k=>m.upto(k,20));
      return m.finish(name,{looks:2,certified:false});
    }
    const top=list.slice(0,2);
    if(method==="feature2_bound"){
      // Paired differences in [-1,1], conditional on the calibration-only shortlist.
      // Three fixed looks; two-sided Hoeffding union bound for these looks only.
      for(const n of [8,16,24]){
        top.forEach(k=>m.upto(k,n));looks++;
        const a=m.upto(top[0],n),b=m.upto(top[1],n),radius=Math.sqrt(2*Math.log(2*3/.05)/n);
        name=a<=b?top[0]:top[1];cert_margin=Math.abs(a-b)-radius;
        if(cert_margin>0){certified=true;break;}
      }
      return m.finish(name,{looks,certified,cert_margin});
    }
    top.forEach(k=>m.upto(k,24));name=argmin(top,k=>m.upto(k,24));
    if(method==="feature2_dense"){
      const d=m.upto("dense",24),c=m.upto(name,24);
      if(c-d>.03)name="dense";
    }
    return m.finish(name,{looks:1});
  }
  function trainOne(seed,f){
    const w=prepare(seed,f),m=meter(w);
    const target=roster.map(k=>1-m.upto(k,24));
    return{family:f,n:w.n,noise:w.noise,features:w.features,target};
  }
  const train=[],rows=[],fitReceipts=[];
  for(let g=0;g<FITS;g++){
    const training=[];
    for(let i=0;i<TRAIN_PER;i++){
      const idx=g*TRAIN_PER+i,z=trainOne((0x5d27ab19+idx*15485863)>>>0,trainFamilies[i%4]);
      const row={id:"sda06-train-"+idx,fit:g,...z};training.push(row);train.push(row);
    }
    const pairs=training.map(x=>[x.features,x.target]),coef=ridge(pairs,F,roster.length,.08);
    const fixedOrder=order(roster,k=>-mean(training.map(x=>x.target[roster.indexOf(k)])));
    const controls=[];
    for(let s=0;s<4;s++){
      const rr=rng((0x41a7c591+g*104729+s*719)>>>0),z=shuffle(pairs.map(p=>p[1]),rr);
      controls.push(ridge(pairs.map((x,i)=>[x[0],z[i]]),F,roster.length,.08));
    }
    fitReceipts.push({fit:g,coef:Array.from(coef),controls:controls.map(x=>Array.from(x)),fixedOrder,trainingIds:training.map(x=>x.id)});
    for(let i=0;i<DEV_PER;i++){
      const idx=g*DEV_PER+i,seed=(0xb72c9317+idx*32452843)>>>0,f=evalFamilies[i%4],w=prepare(seed,f);
      const ranked=c=>order(roster,k=>-dot(c.subarray(roster.indexOf(k)*F,(roster.indexOf(k)+1)*F),w.features));
      const ranking=ranked(coef),randomOrder=shuffle(roster,rng(seed^0x7c61d4));
      const methods=["fixed","full","full8","fixed2","random2","feature2","feature3_halving","feature2_bound","feature2_dense"];
      const results={};
      // Rotate execution order by root to mitigate timing-order artifacts.
      for(const method of shuffle(methods,rng(seed^0x21765)))results[method]=choose(w,method,ranking,randomOrder,fixedOrder);
      for(let s=0;s<4;s++)results["sham"+s]=choose(w,"feature2",ranked(controls[s]),randomOrder,fixedOrder);
      // Audit is deliberately separate from operational candidate construction.
      const audit={};
      for(const k of [...roster,"dense"]){const m=meter(w);m.upto(k,24);audit[k]=m.finish(k);}
      const oracle=argmin(roster,k=>audit[k].test);
      for(const z of Object.values(results)){
        if(Math.abs(z.test-audit[z.name].test)>1e-12)throw Error("lazy candidate parity");
        if(z.name!=="dense"&&z.budget_words>BUDGET)throw Error("compact budget");
      }
      rows.push({id:"sda06-dev-"+idx,fit:g,family:f,n:w.n,noise:w.noise,features:w.features,ranked:ranking,randomOrder,fixedOrder,ridgeMs:w.ridgeMs,routeMs:w.routeMs,featureMs:w.featureMs,oracle,audit,results});
    }
  }
  const names=["fixed","full","full8","fixed2","random2","feature2","feature3_halving","feature2_bound","feature2_dense","sham0","sham1","sham2","sham3"];
  function summary(rr){
    const out={};
    for(const k of names){const z=rr.map(x=>x.results[k]),avg=f=>mean(z.map(f));
      out[k]={nmse:avg(x=>x.test),bounded:avg(x=>x.bounded_test),regret:mean(rr.map(x=>x.results[k].test-x.audit[x.oracle].test)),mean_words:avg(x=>x.budget_words),max_words:Math.max(...z.map(x=>x.budget_words)),mean_bytes:avg(x=>x.budget_bytes),built:avg(x=>x.built.length),factor_components:avg(x=>x.components),validation_obs:avg(x=>x.observations),validation_macs:avg(x=>x.validation_macs),build_ms:avg(x=>x.buildMs),validation_ms:avg(x=>x.validateMs),decision_ms:avg(x=>x.elapsedMs),dense_rate:avg(x=>+(x.name==="dense")),certified:avg(x=>+(x.certified===true)),counts:Object.fromEntries([...roster,"dense"].map(a=>[a,z.filter(x=>x.name===a).length]))};
    }return out;
  }
  const summaryAll=summary(rows),families=Object.fromEntries(evalFamilies.map(f=>[f,summary(rows.filter(x=>x.family===f))]));
  const cluster=Array.from({length:FITS},(_,g)=>{
    const rr=rows.filter(x=>x.fit===g),effect=(a,b)=>mean(rr.map(x=>x.results[b].bounded_test-x.results[a].bounded_test));
    return{unit_id:"sda06-fit-"+g,paired_effect:String(effect("feature2","fixed2")),sham_effects:[0,1,2,3].map(s=>String(effect("sham"+s,"fixed2"))),raw_gap_vs_full:mean(rr.map(x=>x.results.feature2.test-x.results.full.test))};
  });
  // True packed and dense equivalent operators; separate synthetic kernel smoke.
  function scaling(){
    const out={};
    for(const n of [32,64,128,256]){
      const r=rng(0x2a9123+n),order=Uint16Array.from(shuffle(Array.from({length:n},(_,i)=>i),r)),w=Float64Array.from({length:n*4},()=>2*r()-1),u=Float64Array.from({length:2*n},()=>.1*(2*r()-1)),v=Float64Array.from({length:2*n},()=>.1*(2*r()-1)),A=new Float64Array(n*n);
      let t=0;for(let h=0;h<n;h+=4)for(let i=0;i<4;i++)for(let j=0;j<4;j++)A[order[h+i]*n+order[h+j]]+=w[t++];
      for(let k=0;k<2;k++)for(let i=0;i<n;i++)for(let j=0;j<n;j++)A[i*n+j]+=u[k*n+i]*v[k*n+j];
      function packed(x,y){y.fill(0);let t=0;for(let h=0;h<n;h+=4)for(let i=0;i<4;i++){let s=0;for(let j=0;j<4;j++)s+=w[t++]*x[order[h+j]];y[order[h+i]]+=s;}for(let k=0;k<2;k++){let s=0;for(let j=0;j<n;j++)s+=v[k*n+j]*x[j];for(let i=0;i<n;i++)y[i]+=u[k*n+i]*s;}}
      function dense(x,y){for(let i=0;i<n;i++){let s=0;for(let j=0;j<n;j++)s+=A[i*n+j]*x[j];y[i]=s;}}
      const xs=Array.from({length:16},()=>unit(Float64Array.from({length:n},()=>2*r()-1))),a=new Float64Array(n),b=new Float64Array(n);
      let parity=0;for(const x of xs){packed(x,a);dense(x,b);for(let j=0;j<n;j++)parity=Math.max(parity,Math.abs(a[j]-b[j]));}
      if(parity>1e-10)throw Error("scaling parity");
      const iters=Math.max(64,Math.floor(2097152/(n*n))),times={packed:[],dense:[]};let checksum=0;
      for(const f of [packed,dense])for(let i=0;i<128;i++)f(xs[i%16],a);
      for(let rep=0;rep<5;rep++)for(const name of rep%2===0?["packed","dense"]:["dense","packed"]){const f=name==="packed"?packed:dense,t=Date.now();for(let i=0;i<iters;i++){f(xs[i%16],a);checksum+=a[i%n];}times[name].push(Date.now()-t);}
      const med=a=>a.slice().sort((x,y)=>x-y)[2];
      out[n]={iters,parity,packed_bytes:order.byteLength+w.byteLength+u.byteLength+v.byteLength,dense_bytes:A.byteLength,packed_macs:8*n,dense_macs:n*n,elapsed_ms:times,median_packed_us:med(times.packed)*1000/iters,median_dense_us:med(times.dense)*1000/iters,checksum};
    }return out;
  }
  return{schema:"sda-bpd-06-dev-v1",constants:{D,F,FITS,TRAIN_PER,DEV_PER,V,Q,BUDGET,SELECTOR_WORDS},roster,trainFamilies,evalFamilies,fitReceipts,summary:summaryAll,families,cluster,scaling:scaling(),train,rows};
}
console.log(JSON.stringify(racingCampaign(),null,2));
