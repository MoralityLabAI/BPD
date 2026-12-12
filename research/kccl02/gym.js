"use strict";
function runKCCL02(){
  const R=64,P=40,D=16,C=4,N=24,V=4,H=4,TRIALS=24,STEPS=256,SHAMS=4,LAMBDA=.15;
  const arms=["learned_projected","learned_delta","random_projected","random_delta","learned_retrieval","random_retrieval","learned_refit"];
  function rng(seed){let s=seed>>>0;return ()=>{s^=s<<13;s^=s>>>17;s^=s<<5;return(s>>>0)/4294967296}}
  const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0), norm=x=>Math.sqrt(dot(x,x)), mul=(a,s)=>a.map(v=>v*s), add=(a,b)=>a.map((v,i)=>v+b[i]), sub=(a,b)=>a.map((v,i)=>v-b[i]), unit=x=>mul(x,1/norm(x)), argmax=x=>x.indexOf(Math.max(...x)), zeros=n=>Array(n).fill(0), mean=xs=>mul(xs.reduce(add,zeros(xs[0].length)),1/xs.length), mat=(n,m)=>Array.from({length:n},()=>zeros(m)), clone=w=>w.map(a=>a.slice()), hot=y=>Array.from({length:C},(_,i)=>+(i===y)), logits=(w,x)=>w.map(a=>dot(a,x)), pred=(w,x)=>argmax(logits(w,x)), randomVec=(n,r)=>unit(Array.from({length:n},()=>2*r()-1));
  let checks=0;
  function check(b,m){if(!b)throw Error(m);checks++}
  function orth(xs){let out=[];for(let x of xs){for(const q of out)x=sub(x,mul(q,dot(q,x)));check(norm(x)>1e-10,"rank");out.push(unit(x))}return out}
  function basis(r){return orth(Array.from({length:D},()=>randomVec(P,r)))}
  function solve(A,b){let a=A.map((v,i)=>[...v,b[i]]);for(let i=0;i<b.length;i++){let j=i;for(let k=i+1;k<b.length;k++)if(Math.abs(a[k][i])>Math.abs(a[j][i]))j=k;[a[i],a[j]]=[a[j],a[i]];let q=a[i][i];if(Math.abs(q)<1e-12)throw Error("singular");for(let k=i;k<=b.length;k++)a[i][k]/=q;for(let k=0;k<b.length;k++)if(k!==i){q=a[k][i];for(let h=i;h<=b.length;h++)a[k][h]-=q*a[i][h]}}return a.map(v=>v[b.length])}
  function gram(xs,lambda){let A=mat(D,D);for(let i=0;i<D;i++)A[i][i]=lambda;for(const x of xs)for(let i=0;i<D;i++)for(let j=0;j<D;j++)A[i][j]+=x[i]*x[j];return A}
  function fit(xs,ys){let A=gram(xs,.03);return Array.from({length:C},(_,c)=>solve(A,Array.from({length:D},(_,j)=>xs.reduce((s,x,i)=>s+(ys[i]===c?x[j]:0),0))))}
  function dir(x,other){let v=solve(gram(other,LAMBDA),x);return mul(v,1/dot(v,x))}
  function edit(w,x,y,v){let delta=sub(hot(y),logits(w,x));for(let j=0;j<C;j++)for(let k=0;k<D;k++)w[j][k]+=delta[j]*v[k];return norm(delta)*norm(v)}
  function sham(x,v,r){let z=randomVec(D,r);z=unit(sub(z,mul(x,dot(z,x))));return add(x,mul(z,Math.sqrt(Math.max(0,dot(v,v)-1))))}
  function dose(a,b){return Math.sqrt(a.reduce((s,row,j)=>s+dot(sub(row,b[j]),sub(row,b[j])),0))}
  let rows=[],maxDose=0,maxDelivery=0;
  for(let root=0;root<R;root++){
    const seed=(Math.imul(root+1,0x85ebca6b)^0x4b433032)>>>0,r=rng(seed),fitR=rng(seed^0xaabbddee),evalR=rng(seed^0x3412f092),editR=rng(seed^0xdd11a8c7),shamR=rng(seed^0x09876543),gen=basis(r);
    function entity(q){return [.75,...mul(randomVec(D-1,q),Math.sqrt(1-.75*.75))]}
    function view(z,q){return unit(add(gen.reduce((s,g,i)=>add(s,mul(g,z[i])),zeros(P)),mul(randomVec(P,q),.55)))}
    let cross=mat(P,P);
    for(let t=0;t<256;t++){let z=entity(fitR),a=view(z,fitR),b=view(z,fitR);for(let i=0;i<P;i++)for(let j=0;j<P;j++)cross[i][j]+=(a[i]*b[j]+b[i]*a[j])/512}
    let learned=basis(fitR),random=clone(learned);
    // Shift keeps all eigenvalues positive; orthogonal iteration learns the paired-view subspace.
    for(let i=0;i<P;i++)cross[i][i]+=.035;
    for(let k=0;k<20;k++)learned=orth(learned.map(x=>cross.map(a=>dot(a,x))));
    const enc=(B,x)=>unit(B.map(a=>dot(a,x))), subspace=B=>gen.reduce((s,g)=>s+B.reduce((z,b)=>z+dot(g,b)**2,0),0)/D;
    const entities=Array.from({length:N},()=>entity(r)),initial=entities.map(()=>Math.floor(r()*C));
    // Acquisition and held-out query views are disjoint random streams.
    const acquire=entities.map(z=>Array.from({length:V},()=>view(z,r)));
    const queries=entities.map(z=>Array.from({length:H},()=>view(z,evalR)));
    const A=[learned,random].map(B=>acquire.map(xs=>unit(mean(xs.map(x=>enc(B,x))))));
    const Q=[learned,random].map(B=>queries.map(xs=>xs.map(x=>enc(B,x))));
    const baseline=fit(A[0].slice(0,8),initial.slice(0,8));
    let primary={den:TRIALS*7*H,baseline:0,protected:0,shams:zeros(SHAMS),protected_corrupt:0,protected_recover:0,sham_corrupt:zeros(SHAMS),sham_recover:zeros(SHAMS),norm:0};
    for(let t=0;t<TRIALS;t++){
      const i=t%8,y=(initial[i]+1+Math.floor(editR()*(C-1)))%C,x=enc(learned,view(entities[i],editR)),v=dir(x,A[0].slice(0,8).filter((_,j)=>i!==j));
      const w=clone(baseline);let d=edit(w,x,y,v);primary.norm+=d;
      const candidates=[w,...Array.from({length:SHAMS},()=>{let a=clone(baseline);edit(a,x,y,sham(x,v,shamR));return a})];
      for(const a of candidates){const dd=Math.abs(dose(a,baseline)-d),err=norm(sub(logits(a,x),hot(y)));maxDose=Math.max(maxDose,dd);maxDelivery=Math.max(maxDelivery,err);check(dd<1e-8,"dose");check(err<1e-8,"delivery")}
      for(let j=0;j<8;j++)if(j!==i)for(const q of Q[0][j]){let before=+(pred(baseline,q)===initial[j]);primary.baseline+=before;candidates.forEach((a,k)=>{let after=+(pred(a,q)===initial[j]);if(k===0){primary.protected+=after;primary.protected_corrupt+=before&&!after?1:0;primary.protected_recover+=!before&&after?1:0}else{primary.shams[k-1]+=after;primary.sham_corrupt[k-1]+=before&&!after?1:0;primary.sham_recover[k-1]+=!before&&after?1:0}})}
    }
    const ys=initial.slice(),weights=arms.map(a=>fit(A[a.startsWith("random")?1:0].slice(0,8),ys.slice(0,8))), counts=[];
    let rule=Array.from({length:C*C},()=>Math.floor(r()*C));
    let live=8;
    const isRandom=a=>a.startsWith("random")?1:0;
    function predict(k,q){let a=arms[k],g=isRandom(a);if(a.endsWith("retrieval")){let i=argmax(A[g].slice(0,live).map(x=>dot(x,q)));return ys[i]}return pred(weights[k],q)}
    // Retrieval and refit have access to latest-label cache; projected writers do not.
    function write(i,y,raw,newFact){
      for(let k=0;k<arms.length;k++){
        const a=arms[k],g=isRandom(a);
        if(a.endsWith("retrieval"))continue;
        if(a.endsWith("refit")){weights[k]=fit(A[g].slice(0,live),ys.slice(0,live));continue}
        let x=newFact?A[g][i]:enc(g?random:learned,raw);
        let v=a.endsWith("projected")?dir(x,A[g].slice(0,live).filter((_,j)=>j!==i)):x;
        edit(weights[k],x,y,v);
      }
    }
    for(let phase=0;phase<3;phase++){
      let target=8*(phase+1);while(live<target){let i=live++;write(i,ys[i],null,true)}
      let scores=arms.map(a=>({arm:a,correct:0,pairs:0})),den=0,pairDen=0;
      for(let t=1;t<=STEPS;t++){
        let i=Math.floor(editR()*live),y=(ys[i]+1+Math.floor(editR()*(C-1)))%C,raw=view(entities[i],editR);ys[i]=y;write(i,y,raw,false);
        if(t===128)rule=Array.from({length:C*C},()=>Math.floor(editR()*C));
        if(t%16===0){
          den+=live*H;pairDen+=8;
          for(let j=0;j<live;j++)for(let h=0;h<H;h++)for(let k=0;k<arms.length;k++)scores[k].correct+=+(predict(k,Q[isRandom(arms[k])][j][h])===ys[j]);
          for(let h=0;h<8;h++){let i1=(h+t)%live,i2=(i1+1+h)%live;for(let k=0;k<arms.length;k++){let g=isRandom(arms[k]),a=predict(k,Q[g][i1][h%H]),b=predict(k,Q[g][i2][(h+1)%H]);scores[k].pairs+=+(rule[C*a+b]===rule[C*ys[i1]+ys[i2]])}}
        }
      }
      counts.push({live,den,pairDen,scores});
    }
    rows.push({root,seed,learned_overlap:subspace(learned),random_overlap:subspace(random),primary,counts});
  }
  const sum=f=>rows.reduce((s,r)=>s+f(r),0), den=sum(r=>r.primary.den);
  const phases=[0,1,2].map(i=>({live:8*(i+1),den:sum(r=>r.counts[i].den),pairDen:sum(r=>r.counts[i].pairDen),scores:arms.map((arm,k)=>({arm,correct:sum(r=>r.counts[i].scores[k].correct),pairs:sum(r=>r.counts[i].scores[k].pairs)}))}));
  return {schema:"KCCL-02/development-v1",roots:R,raw_dim:P,latent_dim:D,pretraining_pairs_per_root:256,stream_revisions_per_root:3*STEPS,learned_overlap:sum(r=>r.learned_overlap)/R,random_overlap:sum(r=>r.random_overlap)/R,primary:{den,baseline:sum(r=>r.primary.baseline),protected:sum(r=>r.primary.protected),shams:Array.from({length:SHAMS},(_,k)=>sum(r=>r.primary.shams[k])),protected_corrupt:sum(r=>r.primary.protected_corrupt),protected_recover:sum(r=>r.primary.protected_recover),sham_corrupt:Array.from({length:SHAMS},(_,k)=>sum(r=>r.primary.sham_corrupt[k])),sham_recover:Array.from({length:SHAMS},(_,k)=>sum(r=>r.primary.sham_recover[k])),mean_edit_norm:sum(r=>r.primary.norm)/(R*TRIALS)},phases,maxDose,maxDelivery,checks,rows};
}
console.log(JSON.stringify(runKCCL02(),null,2));
