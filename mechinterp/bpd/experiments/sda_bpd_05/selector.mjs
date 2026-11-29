// SDA-BPD-05 DEVELOPMENT registration, frozen before execution.
// 64 training roots, four familiar generator families; 64 fresh development
// evaluation roots, four distinct held-out generator families (16 each).
// Each root: independent calibration (48/96/192), noisy validation (24),
// clean test (64); noise .05/.20/.35. All families normalized target energy.
// No teacher, generator label, corruption rate, or test loss in selector.
// Six candidates from one common ridge fit, 288 logical-word candidate cap;
// reserve 64 words for selector (6x8 ridge coefficients=48, 16 allowance).
// Total <=352 words incl route metadata, actual typed-array buffer bytes
// reported separately, object overhead/temporary/calibration storage excluded.
// Compact matvec uses only packed values, indices, low-rank factors; audit
// evaluates every candidate, no deployment claim about calibration time.
// Meta training target is bounded noisy validation score 1/(1+MSE), eight
// observable fit features, ridge .08; validation-only baseline same validation.
// Primary blend (fixed 50/50 meta and validation scores) vs validation-only
// on unseen clean keys, bounded per-root score gain; min .02, target .05.
// Four shuffled meta-training target controls preserve feature and validation
// budgets, label permutation shared across evaluation roots; conditional on
// trained selector, root-level controls descriptive, not native causal sham.
// Oracle is retrospective best same-menu clean loss; fixed arm chosen solely
// by mean training validation loss. Dense separate 1024-word diagnostic.
// All evaluation family results exposed development only, no confirmation.
// Timing: representative root, hot typed-array inference, five repeats,
// coarse host timer; actual RAM/target-device speed not claimed.
// Node >=18: node selector.mjs > full_receipt.json
function selectorCampaign(){
  const D=32,F=8,TRAIN=64,EVAL=64,V=24,Q=64,BUDGET=352,SELECTOR_WORDS=64;
  const ids=Array.from({length:D},(_,i)=>i);
  const roster=["block4","block8","block4_rank2","overlap_rank1","row4","lowrank4"];
  const trainFamilies=["local","rank2","overlap","permutation"],evalFamilies=["rank3_local","overlap_rank1","permutation_rank2","dense_tail"];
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
  function world(seed,f,keepOps=false){
    const r=rng(seed),truth=target(f,r),n=[48,96,192][Math.floor(r()*3)],noise=[.05,.20,.35][Math.floor(r()*3)];
    const cal=samples(truth,n,noise,r),val=samples(truth,V,noise,r),test=samples(truth,Q,0,r),A=ridge(cal,D,D,.04),route=partition(A),M=mask(route.q),M8=mask(route.o),res=add(A,masked(A,M),-1),p=extraPairs(A,M),s2=factor(res,2,seed^193871);
    const ops={block4:[blockPack(A,route.q)],block8:[blockPack(A,route.o)],block4_rank2:hybrid(A,route.q,null,2,seed^4567),overlap_rank1:hybrid(A,route.q,p,1,seed^4567),row4:[rowPack(A)],lowrank4:[factor(A,4,seed^4567).part],dense:[{kind:"dense",A}]};
    const den=Math.max(sq(A),1e-12),rowLoss=exact(A,ops.row4)*D;
    const calLoss=mean(loss(ops.dense,cal));
    const features=[1,n/(n+64),calLoss/(1+calLoss),sq(res)/den,sq(add(A,masked(A,M8),-1))/den,1-rowLoss/den,1-sq(add(res,s2.L,-1))/Math.max(sq(res),1e-12),den/(den+D)];
    const metrics={};
    for(const name of [...roster,"dense"]){const op=ops[name],st=storage(op);if(name!=="dense"&&st.words+SELECTOR_WORDS>BUDGET)throw Error("budget "+name);const vl=loss(op,val),tl=loss(op,test);metrics[name]={...st,val:mean(vl),test:mean(tl),exact:exact(truth,op),proxy:exact(A,op),val_losses:vl,test_losses:tl};}
    // Independent dense reconstruction of block pack agrees with analytic mask.
    if(Math.abs(metrics.block4.proxy-sq(res)/D)>1e-10)throw Error("block packing parity");
    const row={family:f,n,noise,features,metrics};
    if(keepOps)return{row,ops,test};
    return row;
  }
  const train=[];
  for(let i=0;i<TRAIN;i++){const family=trainFamilies[i%4],seed=(0x273ad519+i*15485863)>>>0;train.push({id:"sda05-train-"+i,...world(seed,family)});}
  const score=l=>1/(1+l),targets=row=>roster.map(k=>score(row.metrics[k].val));
  const training=train.map(row=>[row.features,targets(row)]),coef=ridge(training,F,roster.length,.08);
  const fixed=roster.reduce((a,b)=>mean(train.map(r=>r.metrics[b].val))<mean(train.map(r=>r.metrics[a].val))?b:a);
  const shams=[];
  for(let s=0;s<4;s++){const rr=rng(0x9812391+s*719),per=shuffle(training.map(x=>x[1]),rr);shams.push(ridge(training.map((x,i)=>[x[0],per[i]]),F,roster.length,.08));}
  const predict=(c,x)=>roster.map((k,i)=>Math.max(0,Math.min(1,dot(c.subarray(i*F,i*F+F),x))));
  const best=(a,largest=true)=>roster[a.reduce((b,x,i)=>largest?x>a[b]?i:b:x<a[b]?i:b,0)];
  const rows=[];
  let benchData=null;
  for(let i=0;i<EVAL;i++){
    const f=evalFamilies[i%4],seed=(0xc73f5129+i*32452843)>>>0;
    const w=world(seed,f,i===0);
    const row=i===0?w.row:w;
    if(i===0)benchData=w;
    const v=targets(row),m=predict(coef,row.features);
    const choice={fixed,validation:best(v),feature:best(m),blend:best(m.map((x,j)=>.5*x+.5*v[j])),proxy:best(roster.map(k=>row.metrics[k].proxy),false),oracle:best(roster.map(k=>row.metrics[k].test),false),dense:"dense"};
    for(let s=0;s<4;s++){const p=predict(shams[s],row.features);choice["sham"+s]=best(p.map((x,j)=>.5*x+.5*v[j]));}
    rows.push({id:"sda05-dev-"+i,...row,choice,predicted:m});
  }
  const names=Object.keys(rows[0].choice);
  function summarize(rr){const out={};for(const name of names){const chosen=rr.map(r=>r.metrics[r.choice[name]]);out[name]={nmse:mean(chosen.map(x=>x.test)),exact:mean(chosen.map(x=>x.exact)),regret:mean(rr.map((r,i)=>chosen[i].test-r.metrics[r.choice.oracle].test)),candidate_words:mean(chosen.map(x=>x.words)),candidate_bytes:mean(chosen.map(x=>x.bytes)),budget_words:mean(chosen.map(x=>x.words+(name==="dense"?0:SELECTOR_WORDS))),counts:Object.fromEntries([...roster,"dense"].map(k=>[k,rr.filter(r=>r.choice[name]===k).length]))};}return out;}
  const summary={all:summarize(rows),families:Object.fromEntries(evalFamilies.map(f=>[f,summarize(rows.filter(r=>r.family===f))])),fixedCandidates:Object.fromEntries(roster.map(k=>[k,{trainVal:mean(train.map(r=>r.metrics[k].val)),evalNmse:mean(rows.map(r=>r.metrics[k].test)),evalExact:mean(rows.map(r=>r.metrics[k].exact)),words:rows[0].metrics[k].words,bytes:rows[0].metrics[k].bytes,macs:rows[0].metrics[k].macs}]))};
  const pilot=rows.map(r=>{const s=a=>score(r.metrics[r.choice[a]].test),b=s("validation");return{unit_id:r.id,paired_effect:String(s("blend")-b),sham_effects:[0,1,2,3].map(i=>String(s("sham"+i)-b))};});
  const bench={note:"Representative first evaluation root, hot reused input vectors, typed-array apply only, Date.now wall timer; excludes selection, fit, allocation, compilation, actual process memory, and target-device overhead.",rows:{}};
  const y=new Float64Array(D),xs=benchData.test.map(z=>z[0]);
  for(const name of [...roster,"dense"]){
    const op=benchData.ops[name];let chk=0;
    for(let i=0;i<2048;i++)apply(op,xs[i%Q],y);
    const runs=[];
    for(let rep=0;rep<5;rep++){const t=Date.now();for(let i=0;i<8192;i++){apply(op,xs[i%Q],y);chk+=y[i%D];}runs.push(Date.now()-t);}
    bench.rows[name]={...storage(op),elapsed_ms:runs,median_us:runs.slice().sort((a,b)=>a-b)[2]*1000/8192,checksum:chk};
  }
  return{schema:"sda-bpd-05-dev-v1",constants:{D,F,TRAIN,EVAL,V,Q,BUDGET,SELECTOR_WORDS},trainFamilies,evalFamilies,roster,fixed,coef:Array.from(coef),shamCoef:shams.map(x=>Array.from(x)),summary,pilot,bench,train,rows};
}
console.log(JSON.stringify(selectorCampaign(),null,2));
