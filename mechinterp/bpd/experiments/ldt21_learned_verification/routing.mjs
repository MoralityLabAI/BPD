/* LDT21D: exact partial-contract routing and priced learned fallback selection. */
export function routingCampaign(){
  const assert=(p,m="assertion")=>{if(!p)throw Error(m)},sum=a=>a.reduce((s,x)=>s+x,0),mean=a=>sum(a)/a.length;
  function rng(seed){let x=seed>>>0;return n=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)%n}}
  function fit(rows,lambda=.03){const d=rows[0].x.length,m=Array.from({length:d},(_,i)=>mean(rows.map(r=>r.x[i]))),sd=m.map((a,i)=>Math.max(1e-6,Math.sqrt(mean(rows.map(r=>(r.x[i]-a)**2))))),X=x=>[1,...x.map((v,i)=>(v-m[i])/sd[i])],n=d+1,A=Array.from({length:n},()=>Array(n+1).fill(0));
    for(const r of rows){assert(r.x.every(Number.isFinite)&&Number.isFinite(r.y),"nonfinite training feature");const x=X(r.x);for(let i=0;i<n;i++){for(let j=0;j<n;j++)A[i][j]+=x[i]*x[j]/rows.length;A[i][n]+=x[i]*r.y/rows.length}}for(let i=1;i<n;i++)A[i][i]+=lambda;
    for(let i=0;i<n;i++){let p=i;for(let j=i+1;j<n;j++)if(Math.abs(A[j][i])>Math.abs(A[p][i]))p=j;[A[i],A[p]]=[A[p],A[i]];let v=A[i][i];assert(Math.abs(v)>1e-12);A[i]=A[i].map(x=>x/v);for(let j=0;j<n;j++)if(j!==i){v=A[j][i];A[j]=A[j].map((x,k)=>x-v*A[i][k])}}
    const beta=A.map(r=>r[n]);return {m,sd,beta,predict:x=>sum(X(x).map((v,i)=>v*beta[i]))}}
  const T=[[0,1,1,0,0,3,3,0,0],[0,1,0,1,1,2,2,1,0],[3,2,3,2,1,2,1,2,0],[3,2,2,3,0,3,0,3,0]],Y=[0,0,1,0];
  const cert=mask=>mask===1?0:mask===2?1:-1;
  function world(root,split){const R=rng(root*8191+20261130),pilot=split==="pilot",m=pilot?8+R(5):3+R(6),family=pilot?["uniform","repeated","reset","repeat_reset"][root%4]:["uniform","repeated","reset"][root%3],cells=[],used=new Set();while(cells.length<m){const i=R(32);if(used.has(i))continue;used.add(i);const s=i>>3,a=i%8,v=T[s][a];let b=R(3);if(b>=v)b++;cells.push({s,a,options:R(2)?[v,b]:[b,v]})}
    const map=Array.from({length:4},()=>Array(9).fill(-1));cells.forEach((c,i)=>map[c.s][c.a]=i);const words=[];
    for(let j=0;j<32;j++){const L=pilot?12+R(17):6+R(13),a=R(8);let w=Array.from({length:L},()=>R(8));if(family.includes("repeat"))w=w.map((v,i)=>i%3===0?v:a);if(family.includes("reset"))w[L-1-R(Math.min(L,8))]=8;words.push(w)}
    return {root,m,family,cells,map,words}
  }
  function trueOutput(w,x,word){let s=0;for(const a of word){let j=w.map[s][a];s=j<0?T[s][a]:w.cells[j].options[x>>j&1]}return Y[s]}
  function setRoute(w,word){let S=1,work=0;for(const a of word){let next=0;for(let s=0;s<4;s++)if(S>>s&1){let j=w.map[s][a];if(j<0){work++;next|=1<<T[s][a]}else{work+=2;for(const v of w.cells[j].options)next|=1<<v}}S=next}let z=0;for(let s=0;s<4;s++)if(S>>s&1)z|=1<<Y[s];return {certificate:cert(z),work}}
  function stationary(w,word,cap=Infinity){let work=0,aborted=false;const memo=new Map();function go(t,s,known,bits){if(aborted)return 3;if(t===word.length)return 1<<Y[s];const k=[t,s,known,bits].join(",");if(memo.has(k))return memo.get(k);const a=word[t],j=w.map[s][a];function next(v,kn=known,bi=bits){if(work>=cap){aborted=true;return 3}work++;return go(t+1,v,kn,bi)}
      let z;if(j<0)z=next(T[s][a]);else if(known>>j&1)z=next(w.cells[j].options[bits>>j&1]);else{const b=1<<j;z=next(w.cells[j].options[0],known|b,bits);if(z!==3)z|=next(w.cells[j].options[1],known|b,bits|b)}
      memo.set(k,z);return z}
    const z=go(0,0,0,0);return {certificate:aborted?-1:cert(z),work,aborted}}
  function features(w,word){const hist=Array(9).fill(0);for(const a of word)hist[a]++;const active=w.cells.filter(c=>hist[c.a]>0).length,visits=sum(w.cells.map(c=>hist[c.a])),den=Math.max(1,word.length);return [word.length,w.m,active,visits/den,Math.max(...hist)/den,hist.filter(v=>v>0).length,hist[8],word.length?word.filter(a=>a===word[0]).length/den:0]}
  let exactChecks=0,soundChecks=0,emptySuffixChecks=0;
  const baseArms=["fallback","set","stationary","cascade"];
  function evaluateWord(w,word){const reset=word.lastIndexOf(8),suffix=word.slice(reset+1),scan=word.length,truth=w.cells.reduce((s,c,i)=>s|(c.options.indexOf(T[c.s][c.a])<<i),0),gold=trueOutput(w,truth,word);
    const S=setRoute(w,suffix),E=stationary(w,suffix);assert(!E.aborted);if(S.certificate>=0)assert(E.certificate===S.certificate);for(const a of [S,E]){if(a.certificate>=0){assert(a.certificate===gold);soundChecks++}}
    const x=features(w,suffix);assert(x.every(Number.isFinite));if(!suffix.length){assert(S.certificate===0&&E.certificate===0&&S.work===0&&E.work===0);emptySuffixChecks++}
    if(w.root<23107){let mask=0;for(let x=0;x<2**w.m;x++){mask|=1<<trueOutput(w,x,word);exactChecks++}assert(E.certificate===cert(mask))}
    const cascade=S.certificate>=0?{...S}:{certificate:E.certificate,work:S.work+E.work};
    return {x,scan,suffixLength:suffix.length,arms:{fallback:{certificate:-1,work:0},set:{...S,work:S.work+scan},stationary:{...E,work:E.work+scan},cascade:{...cascade,work:cascade.work+scan}},word,gold,truth}
  }
  function collect(split,start,n){return Array.from({length:n},(_,i)=>{const w=world(start+i,split);return {w,rows:w.words.map(word=>evaluateWord(w,word))}})}
  const train=collect("train",23101,48),dev=collect("dev",23201,24),pilot=collect("pilot",23301,48);
  const model={};
  for(const a of baseArms.slice(1)){const rows=train.flatMap(r=>r.rows);model[a]={success:fit(rows.map(r=>({x:r.x,y:Number(r.arms[a].certificate>=0)}))),logWork:fit(rows.map(r=>({x:r.x,y:Math.log1p(r.arms[a].work)})))}}
  const priceList=[16,64,256,1024],clamp=x=>Math.max(0,Math.min(1,x));
  function choose(row,F){let best="fallback",v=F;for(const a of baseArms.slice(1)){const p=clamp(model[a].success.predict(row.x)),c=Math.max(0,Math.expm1(model[a].logWork.predict(row.x))),score=c+(1-p)*F;if(score<v){v=score;best=a}}return best}
  function cost(a,F){return a.work+(a.certificate<0?F:0)}
  function evaluate(panel,F){
    const arms=[...baseArms,"cheap_gate","cap_stationary","learned","gated_learned","oracle"],rows=[];
    for(const {w,rows:items} of panel){const metrics=Object.fromEntries(arms.map(a=>[a,{totalCost:0,certified:0,wrongCertificates:0,fallbacks:0,selected:{}}]));
      for(const row of items){const update=(a,v,extra=0,choice=a)=>{const r=metrics[a];r.totalCost+=cost(v,F)+extra;r.certified+=Number(v.certificate>=0);r.wrongCertificates+=Number(v.certificate>=0&&v.certificate!==row.gold);r.fallbacks+=Number(v.certificate<0);r.selected[choice]=(r.selected[choice]||0)+1};
        for(const a of baseArms)update(a,row.arms[a]);
        const gate=row.word.length*9<F?"set":"fallback";update("cheap_gate",row.arms[gate],1,gate);
        const suffix=row.word.slice(row.word.lastIndexOf(8)+1),cap=Math.floor(F/2),z=stationary(w,suffix,cap);assert(z.work<=cap);if(z.certificate>=0){assert(z.certificate===row.gold);soundChecks++}
        update("cap_stationary",{...z,work:z.work+row.scan},1);
        const extra=row.scan+6*(row.x.length+1),a=choose(row,F);update("learned",row.arms[a],extra,a);
        if(extra>=F)update("gated_learned",row.arms.fallback,1,"fallback");else update("gated_learned",row.arms[a],extra+1,a);
        const oracle=baseArms.reduce((a,b)=>cost(row.arms[b],F)<cost(row.arms[a],F)?b:a);update("oracle",row.arms[oracle],0,oracle)
      }
      for(const r of Object.values(metrics))assert(r.wrongCertificates===0);
      rows.push({root:w.root,family:w.family,m:w.m,metrics});
    }
    const summary=Object.fromEntries(arms.map(a=>{const z=rows.map(r=>r.metrics[a]);return [a,{meanCost:mean(z.map(v=>v.totalCost))/32,coverage:mean(z.map(v=>v.certified))/32,fallbacks:mean(z.map(v=>v.fallbacks))/32,wrongCertificates:sum(z.map(v=>v.wrongCertificates)),chosen:Object.fromEntries(baseArms.map(b=>[b,sum(z.map(v=>v.selected[b]||0))]))}]}));return {summary,rows}
  }
  const panels={};for(const F of priceList){const d=evaluate(dev,F),p=evaluate(pilot,F),best=baseArms.reduce((a,b)=>d.summary[b].meanCost<d.summary[a].meanCost?b:a);panels[F]={bestDevFixed:best,dev:d.summary,pilot:p.summary,rows:p.rows}}
  return {evidence:"exact synthetic routing cost simulation; no actual neural fallback execution, accuracy or measured latency",roots:{train:train.length,dev:dev.length,pilot:pilot.length},trainingWords:train.length*32,exactChecks,soundChecks,emptySuffixChecks,models:Object.fromEntries(Object.entries(model).map(([a,m])=>[a,Object.fromEntries(Object.entries(m).map(([k,v])=>[k,{m:v.m,sd:v.sd,beta:v.beta}]))])),panels,
    limits:"work units count attempted transition branches, suffix scans, and specified linear prediction terms; symbolic preprocessing/map construction, actual memory/cache overhead, feature arithmetic beyond counted scan, and training uncharged. F is a hypothetical fallback cost, not measured neural latency. Oracle chooses cheapest arm with hindsight. Known reset semantics supplied by valid contract. All certificates conditional on true table in version space."}
}
