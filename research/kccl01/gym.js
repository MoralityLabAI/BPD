"use strict";
function runKCCL() {
  const N=12,D=24,C=4,ROOTS=64,STEPS=10000,TOL=1e-8;
  function rng(seed){let s=seed>>>0;return ()=>{s^=s<<13;s^=s>>>17;s^=s<<5;return (s>>>0)/4294967296}}
  const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
  const norm=a=>Math.sqrt(dot(a,a));
  const scale=(a,s)=>a.map(x=>x*s);
  const sub=(a,b)=>a.map((x,i)=>x-b[i]);
  const unit=a=>scale(a,1/norm(a));
  const argmax=a=>a.indexOf(Math.max(...a));
  const zeros=()=>Array.from({length:C},()=>Array(D).fill(0));
  const clone=w=>w.map(a=>a.slice());
  const logits=(w,x)=>w.map(a=>dot(a,x));
  const check=(ok,msg)=>{if(!ok)throw Error(msg)};
  const onehot=y=>Array.from({length:C},(_,i)=>+(i===y));
  function residual(x,keys){
    let q=[];
    for(const k of keys){let v=k.slice();for(const u of q)v=sub(v,scale(u,dot(v,u)));check(norm(v)>TOL,"dependent key");q.push(unit(v))}
    let v=x.slice();for(const u of q)v=sub(v,scale(u,dot(v,u)));return v;
  }
  function direction(x,others){
    const p=residual(x,others);check(dot(x,p)>TOL,"singular projection");
    return scale(p,1/dot(x,p));
  }
  function update(w,x,y,v){
    const delta=sub(onehot(y),logits(w,x));
    for(let j=0;j<C;j++)for(let k=0;k<D;k++)w[j][k]+=delta[j]*v[k];
  }
  function sham(x,v,random){
    const z=unit(residual(Array.from({length:D},()=>2*random()-1),[x]));
    return x.map((a,i)=>a+z[i]*Math.sqrt(Math.max(0,dot(v,v)-1)));
  }
  function permutation(random){
    const p=[0,1,2,3];for(let i=C-1;i>0;i--){let j=Math.floor(random()*(i+1));[p[i],p[j]]=[p[j],p[i]]}return p;
  }
  let rows=[],maxDose=0,maxDelivery=0,maxProtected=0,weightsOnlyCompositions=0,assertions=0;
  for(let root=0;root<ROOTS;root++){
    const seed=(Math.imul(root+1,0x9e3779b9)^0x4b43434c)>>>0;
    const random=rng(seed), keys=Array.from({length:N},()=>[.8,...scale(unit(Array.from({length:D-1},()=>2*random()-1)),.6)]);
    const truth=Array.from({length:N},()=>Math.floor(random()*C));
    const rule=permutation(random), ruleW=Array.from({length:C},()=>Array(C).fill(0));
    // Rule episodes are label -> action only; never train on entity -> action.
    for(let j=0;j<C;j++)ruleW[rule[j]][j]=1;
    const action=w=>argmax(ruleW.map(a=>dot(a,w)));
    const w=zeros(), naive=zeros();
    for(let i=0;i<N;i++){
      update(w,keys[i],truth[i],direction(keys[i],keys.slice(0,i)));
      update(naive,keys[i],truth[i],keys[i]);
    }
    for(let i=0;i<N;i++){
      check(norm(sub(logits(w,keys[i]),onehot(truth[i])))<TOL,"acquisition");
      check(action(logits(w,keys[i]))===rule[truth[i]],"weight-only composition");
      weightsOnlyCompositions++;assertions+=2;
    }
    const directions=keys.map((x,i)=>direction(x,keys.filter((_,j)=>i!==j)));
    const i=Math.floor(random()*N), y=(truth[i]+1+Math.floor(random()*(C-1)))%C;
    const x=keys[i], v=directions[i], checkpoint=clone(w);
    const oldScore=a=>keys.reduce((s,k,j)=>s+ +(j!==i&&argmax(logits(a,k))===truth[j]),0);
    update(w,x,y,v);
    const preserved=oldScore(w), shams=[];
    for(let k=0;k<4;k++){
      const u=sham(x,v,random), a=clone(checkpoint);
      update(a,x,y,u);
      const actualDose=Math.sqrt(a.reduce((s,row,j)=>s+dot(sub(row,checkpoint[j]),sub(row,checkpoint[j])),0));
      const protectedDose=Math.sqrt(w.reduce((s,row,j)=>s+dot(sub(row,checkpoint[j]),sub(row,checkpoint[j])),0));
      maxDose=Math.max(maxDose,Math.abs(actualDose-protectedDose));
      maxDelivery=Math.max(maxDelivery,norm(sub(logits(a,x),onehot(y))));
      check(Math.abs(actualDose-protectedDose)<TOL,"dose mismatch");
      check(norm(sub(logits(a,x),onehot(y)))<TOL,"sham delivery");
      shams.push(oldScore(a));assertions+=2;
    }
    check(preserved===N-1,"protected old recall");assertions++;
    update(naive,x,y,x);truth[i]=y;
    let pCorrect=0,nCorrect=0,pCompose=0,nCompose=0,measurements=0,naiveFinal=0;
    for(let t=1;t<=STEPS;t++){
      const j=Math.floor(random()*N), next=(truth[j]+1+Math.floor(random()*(C-1)))%C;
      update(w,keys[j],next,directions[j]);update(naive,keys[j],next,keys[j]);truth[j]=next;
      if(t%100===0){
        let nc=0;
        for(let k=0;k<N;k++){
          const p=logits(w,keys[k]),n=logits(naive,keys[k]);
          maxProtected=Math.max(maxProtected,norm(sub(p,onehot(truth[k]))));
          pCorrect+= +(argmax(p)===truth[k]);nc+= +(argmax(n)===truth[k]);
          pCompose+= +(action(p)===rule[truth[k]]);nCompose+= +(action(n)===rule[truth[k]]);
          check(norm(sub(p,onehot(truth[k])))<TOL,"stream drift");assertions++;
        }
        nCorrect+=nc;naiveFinal=nc;measurements+=N;
      }
    }
    rows.push({root,seed,protected_old:preserved,sham_old:shams,measurements,protected_correct:pCorrect,naive_correct:nCorrect,protected_composition:pCompose,naive_composition:nCompose,naive_final:naiveFinal});
  }
  const sum=(f)=>rows.reduce((s,r)=>s+f(r),0);
  const obs=sum(r=>r.measurements);
  return {schema:"KCCL-01/development-v1",roots:ROOTS,keys:N,dimension:D,classes:C,steps_per_root:STEPS,model:"linear weight matrix; known key schema; exact projected delta; independently taught permutation",primary_effect:(sum(r=>r.protected_old-r.sham_old[0]))/(ROOTS*(N-1)),matched_sham_max:Math.max(...rows.map(r=>Math.max(...r.sham_old.slice(1).map(k=>Math.abs(k-r.sham_old[0])))/(N-1))),weights_only_initial_compositions:weightsOnlyCompositions,stream_observations:obs,protected_accuracy:sum(r=>r.protected_correct)/obs,naive_accuracy:sum(r=>r.naive_correct)/obs,protected_composition_accuracy:sum(r=>r.protected_composition)/obs,naive_composition_accuracy:sum(r=>r.naive_composition)/obs,naive_final_accuracy:sum(r=>r.naive_final)/(ROOTS*N),max_dose_error:maxDose,max_sham_target_error:maxDelivery,max_protected_logit_error:maxProtected,assertions,rows};
}
console.log(JSON.stringify(runKCCL(),null,2));
