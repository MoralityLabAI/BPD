import fs from 'node:fs';
function directAudit(data){
  const C=data.cfg,H=C.width,B=H*H+H,head=6*B;
  const ck=(v,m)=>{if(!v)throw Error(m)};
  function rng(seed){let s=seed>>>0;return ()=>{s=(s+0x6D2B79F5)>>>0;let t=s;t=Math.imul(t^(t>>>15),t|1);t^=t+Math.imul(t^(t>>>7),t|61);return ((t^(t>>>14))>>>0)/4294967296}}
  function tr(s,o){if(o===0)return s;if(o===1)return s^2;if(o===2)return s^1;if(o===3)return ((s&1)<<1)|(s>>1);if(o===4)return s&1;return s&2}
  function bank(seed,n,lo,hi,tag,balanced,excluded){
    const r=rng(seed),rows=[],seen=new Set();
    for(let i=0;i<n;i++){
      let accepted=false;
      for(let j=0;j<4096;j++){
        const len=lo+Math.floor(r()*(hi-lo+1)),word=Array.from({length:len},()=>Math.floor(r()*6)),key=word.join("");
        if(excluded&&(excluded.has(key)||seen.has(key)))continue;
        const state=word.reduce(tr,0);
        if((balanced?state:state>>1)!==i%(balanced?4:2))continue;
        r();rows.push({id:tag+":"+i,word,state});seen.add(key);accepted=true;break;
      }ck(accepted,"generation bound");
    }
    if(excluded)for(const k of seen)excluded.add(k);
    return {rows,seen}
  }
  const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),bit=x=>+(x>=0);
  function step(w,h,o){const a=Array(H).fill(0),off=o*B;for(let j=0;j<H;j++){let z=w[off+H*H+j];for(let k=0;k<H;k++)z+=w[off+j*H+k]*h[k];a[j]=Math.tanh(z)}return a}
  function logit(w,h){let z=w[head+H];for(let j=0;j<H;j++)z+=w[head+j]*h[j];return z}
  function state(w,word){let h=Array(H).fill(0);for(const o of word)h=step(w,h,o);return h}
  function ridge(features,labels,lambda=.001){
    const n=features[0].length,A=Array.from({length:n},()=>Array(n+1).fill(0));
    for(let r=0;r<features.length;r++){const x=features[r];for(let i=0;i<n;i++){for(let j=0;j<n;j++)A[i][j]+=x[i]*x[j];A[i][n]+=x[i]*(2*labels[r]-1)}}
    for(let i=0;i<n-1;i++)A[i][i]+=lambda;
    for(let i=0;i<n;i++){
      let k=i;for(let j=i+1;j<n;j++)if(Math.abs(A[j][i])>Math.abs(A[k][i]))k=j;
      [A[k],A[i]]=[A[i],A[k]];ck(Math.abs(A[i][i])>1e-12,"singular regression");
      const d=A[i][i];for(let j=i;j<=n;j++)A[i][j]/=d;
      for(let k=0;k<n;k++)if(k!==i){const f=A[k][i];for(let j=i;j<=n;j++)A[k][j]-=f*A[i][j]}
    }return A.map(x=>x[n]);
  }
  function mode(counts){return [...counts].sort((a,b)=>b[1]-a[1]||(a[0]<b[0]?-1:a[0]>b[0]?1:0))[0][0]}
  function fitTables(w,rows,q){
    const d=new Map(),t=new Map();
    function inc(m,k,v){if(!m.has(k))m.set(k,new Map());const z=m.get(k);z.set(v,(z.get(v)||0)+1)}
    for(const r of rows){const h=state(w,r.word),k=q(h);inc(d,k,r.state);for(let o=0;o<6;o++)inc(t,k+":"+o,q(step(w,h,o)))}
    return {dec:new Map([...d].map(([k,v])=>[k,mode(v)])),tab:new Map([...t].map(([k,v])=>[k,mode(v)]))}
  }
  function score(w,rows,q,tables,look){
    let sem=0,cl=0,coverage=0,succ=0,fid=0;const bits=[];
    for(const r of rows){const h=state(w,r.word),k=q(h),s=+(tables.dec.get(k)===r.state),f=+(q(h)===look(h));sem+=s;fid+=f;let outcomes="";
      for(let o=0;o<6;o++){const pred=tables.tab.get(k+":"+o),known=+(pred!==undefined),closed=+(pred===q(step(w,h,o))),correct=+(known&&tables.dec.get(pred)===tr(r.state,o));coverage+=known;cl+=closed;succ+=correct;outcomes+=""+known+closed+correct}
      bits.push([r.id,r.state,k,s,f,outcomes]);
    }const n=rows.length;return {semantic:sem/n,closure:cl/(6*n),coverage:coverage/(6*n),successor:succ/(6*n),lookaheadFidelity:fid/n,bits}
  }
  ck(data.schema==="catloop.quotient.pilot.v1","receipt schema");
  const results=[];
  for(const seed of C.seeds){
    const train=bank(seed+100000,C.updates*C.batch,3,12,seed+":train",false,null),used=new Set(train.seen);
    const f=bank(seed+200000,C.fit,6,16,seed+":fit",true,used).rows;
    bank(seed+300000,C.dev,6,16,seed+":dev",true,used);
    const t=bank(seed+400000,C.test,6,16,seed+":test",true,used).rows;
    const l=bank(seed+500000,C.test,24,40,seed+":long",true,used).rows;
    ck(used.size===train.seen.size+C.fit+C.dev+2*C.test,"split overlap");
    for(const model of data.results.filter(x=>x.seed===seed)){
      const w=model.weights;ck(model.ref.cols.length===2&&model.ref.cols[0]===0&&model.ref.cols[1]===4,"refinement contract");
      ck(w.length===head+H+1,"weight shape");
      const axis=w.slice(head,head+H),n2=dot(axis,axis);
      ck(n2>1e-12,"head norm");
      const project=h=>{const a=dot(h,axis)/n2;return h.map((x,i)=>x-a*axis[i])};
      const features=h=>h.concat(1),nullFeatures=h=>project(h).concat(1);
      const look=h=>""+bit(logit(w,h))+bit(logit(w,step(w,h,3)));
      const hs=f.map(r=>state(w,r.word)),labels=hs.map(h=>bit(logit(w,step(w,h,3))));
      const full=ridge(hs.map(features),labels),nul=ridge(hs.map(nullFeatures),labels);
      const rand=rng(seed+800000),direction=project(Array.from({length:H},()=>rand()-.5)),dn=Math.sqrt(dot(direction,direction));
      ck(dn>1e-12,"random norm");
      const randomFeatures=h=>[dot(h,direction)/dn,1],random=ridge(hs.map(randomFeatures),labels);
      const shuffled=labels.slice();for(let i=shuffled.length-1;i>0;i--){const j=Math.floor(rand()*(i+1));[shuffled[i],shuffled[j]]=[shuffled[j],shuffled[i]]}
      const nullShuffled=ridge(hs.map(nullFeatures),shuffled);
      const sig=(a,b)=>h=>""+bit(logit(w,h))+bit(dot(a,b(h)));
      const variants=[["lookahead",look],["full_linear",sig(full,features)],["head_null_linear",sig(nul,nullFeatures)],["random_null",sig(random,randomFeatures)],["shuffled_null",sig(nullShuffled,nullFeatures)]];
      const rows=[];
      for(const [arm,q] of variants){const table=fitTables(w,f,q);rows.push({arm,test:score(w,t,q,table,look),long:score(w,l,q,table,look),decoder:[...table.dec],table:[...table.tab]})}
      const first=rows[0];
      ck(first.test.semantic===model.refined.semantic&&first.test.closure===model.refined.closure&&first.long.semantic===model.longRefined.semantic&&first.long.closure===model.longRefined.closure,"upstream metric mismatch");
      ck(JSON.stringify(first.test.bits.map(r=>r[2]))===JSON.stringify(model.refined.outcomes.map(r=>r[2])),"upstream root signature mismatch");
      const projected=project(nul.slice(0,H));ck(Math.abs(dot(projected,axis))<1e-9,"nullspace orthogonality");
      results.push({seed,trainingArm:model.arm,fitRoots:f.length,full,headNull:projected.concat(nul[H]),random,shuffled:nullShuffled,rows})
    }
  }
  ck(results.length===18,"model count");
  const means=[];
  for(const train of C.arms)for(const arm of ["lookahead","full_linear","head_null_linear","random_null","shuffled_null"]){
    const a=results.filter(x=>x.trainingArm===train).map(x=>x.rows.find(y=>y.arm===arm)),avg=f=>a.reduce((s,x)=>s+f(x),0)/a.length;
    means.push({trainingArm:train,arm,semantic:avg(x=>x.test.semantic),closure:avg(x=>x.test.closure),fidelity:avg(x=>x.test.lookaheadFidelity),longSemantic:avg(x=>x.long.semantic),longClosure:avg(x=>x.long.closure),longFidelity:avg(x=>x.long.lookaheadFidelity)})
  }
  return {schema:"bpd.catloop.direct_readout.v1",models:18,fitRootsPerModel:C.fit,testRootsPerModel:C.test,means,results,modelCalls:0,nativeRuns:0,evidence:"Public synthetic post-hoc diagnostic. Frozen upstream weights and development-selected suffix. Fit-only regression targets are actual model lookahead bits; semantic decoder uses fit oracle labels. Ordinary/long banks were already exposed in upstream study, so direct-readout evaluation is not sealed confirmation. Orthogonality applies to the scalar linear head only."}
}
if(process.argv.length!==3)throw Error('usage: node direct_readout.mjs quotient_summary.json');
console.log(JSON.stringify(directAudit(JSON.parse(fs.readFileSync(process.argv[2],'utf8')))));
