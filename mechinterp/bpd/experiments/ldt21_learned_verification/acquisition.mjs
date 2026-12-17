/* LDT21B/C: exact acquisition supervision and cost-aware portfolio. */
export function acquisitionCampaign(){
  const assert=(p,m="assertion")=>{if(!p)throw Error(m)},sum=a=>a.reduce((s,x)=>s+x,0),mean=a=>sum(a)/a.length;
  const pop=x=>{let n=0;while(x){x&=x-1n;n++}return n};
  function rng(seed){let x=seed>>>0;return n=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)%n}}
  function fit(rows,lambda=.03){const d=rows[0].x.length,m=Array.from({length:d},(_,i)=>mean(rows.map(r=>r.x[i]))),sd=m.map((a,i)=>Math.max(1e-6,Math.sqrt(mean(rows.map(r=>(r.x[i]-a)**2))))),X=x=>[1,...x.map((v,i)=>(v-m[i])/sd[i])],n=d+1,A=Array.from({length:n},()=>Array(n+1).fill(0));
    for(const r of rows){const x=X(r.x);for(let i=0;i<n;i++){for(let j=0;j<n;j++)A[i][j]+=x[i]*x[j]/rows.length;A[i][n]+=x[i]*r.y/rows.length}}for(let i=1;i<n;i++)A[i][i]+=lambda;
    for(let i=0;i<n;i++){let p=i;for(let j=i+1;j<n;j++)if(Math.abs(A[j][i])>Math.abs(A[p][i]))p=j;[A[i],A[p]]=[A[p],A[i]];let v=A[i][i];assert(Math.abs(v)>1e-12);A[i]=A[i].map(x=>x/v);for(let j=0;j<n;j++)if(j!==i){v=A[j][i];A[j]=A[j].map((x,k)=>x-v*A[i][k])}}
    const beta=A.map(r=>r[n]);return {m,sd,beta,predict:x=>sum(X(x).map((v,i)=>v*beta[i]))}}
  const serial=m=>({m:m.m,sd:m.sd,beta:m.beta});
  const T=[[0,1,1,0,0,3,3,0],[0,1,0,1,1,2,2,1],[3,2,3,2,1,2,1,2],[3,2,2,3,0,3,0,3]],Y=[0,0,1,0];
  function world(root,split){
    const R=rng(root*8191+20261130),pilot=split==="pilot",m=pilot?6+R(2):4+R(2),N=2**m,all=(1n<<BigInt(N))-1n,family=pilot?["machine","parity","mux"][root%3]:["machine","parity"][root%2],cost=Array.from({length:m},()=>1+R(2)),qs=Array.from({length:m},(_,j)=>{let b=0n;for(let x=0;x<N;x++)if(x>>j&1)b|=1n<<BigInt(x);return b});
    const cells=[],used=new Set();while(cells.length<m){const i=R(32);if(used.has(i))continue;used.add(i);const a=T[i>>3][i%8];let b=R(3);if(b>=a)b++;cells.push({i,options:R(2)?[a,b]:[b,a]})}
    const L=5+R(10);
    function sampleWord(){if(family==="machine"){const w=Array.from({length:L},()=>R(8));return x=>{let s=0;for(const a of w){const j=cells.findIndex(c=>c.i===s*8+a);s=j<0?T[s][a]:cells[j].options[x>>j&1]}return Y[s]}}
      if(family==="parity"){const k=1+R(Math.min(m,4)),vars=[];while(vars.length<k){const j=R(m);if(!vars.includes(j))vars.push(j)}const b=R(2);return x=>vars.reduce((a,j)=>a^(x>>j&1),b)}
      const v=[];while(v.length<3){const j=R(m);if(!v.includes(j))v.push(j)}const b=R(2);return x=>((x>>v[(x>>v[0]&1)?2:1])&1)^b;
    }
    function masks(n){return Array.from({length:n},()=>{const f=sampleWord();let out=0n;for(let x=0;x<N;x++)if(f(x))out|=1n<<BigInt(x);return out})}
    return {root,m,N,all,qs,cost,family,plan:masks(32),test:masks(64),h:3}
  }
  function engine(w){
    const {all,qs,plan,cost,N,m}=w;let work={cert:0,feature:0,arcs:0,score:0},cov=new Map(),mass=new Map(),dp=new Map(),fcache=new Map();
    const size=S=>{if(!mass.has(S))mass.set(S,pop(S));return mass.get(S)};
    function coverage(S){if(!cov.has(S)){let c=0;for(const f of plan){work.cert++;c+=Number((S&f)===0n||(S&f)===S)}cov.set(S,c)}return cov.get(S)}
    function splits(S){let z=[];for(let j=0;j<m;j++){const a=S&~qs[j],b=S&qs[j];if(a&&b)z.push({j,a,b})}return z}
    function v(S,h){const key=`${S}:${h}`;if(dp.has(key))return dp.get(key);let best={v:size(S)*coverage(S),a:-1};
      if(h)for(const q of splits(S)){work.arcs++;const z=v(q.a,h-1).v+v(q.b,h-1).v-cost[q.j]*size(S);if(z>best.v)best={v:z,a:q.j}}dp.set(key,best);return best}
    function opts(S,h){const key=`${S}:${h}`;if(fcache.has(key))return fcache.get(key);const n=size(S),base=coverage(S),z=[];
      for(const q of splits(S)){const na=size(q.a),nb=size(q.b),ca=coverage(q.a),cb=coverage(q.b),gross=(ca*na+cb*nb)/n-base;let influence=0,active=0,unresolvedInfluence=0,entropy=0;
        for(const f of plan){work.feature++;if((S&f)===0n||(S&f)===S)continue;const diff=pop((f^(f>>BigInt(2**q.j)))&q.a)/na;influence+=diff;active+=Number(diff>0);unresolvedInfluence+=diff*Number((q.a&f)!==0n&&(q.a&f)!==q.a&&(q.b&f)!==0n&&(q.b&f)!==q.b);entropy+=Math.abs(pop(q.a&f)/na-pop(q.b&f)/nb)}
        const x=[gross,gross-cost[q.j],base/32,h/3,splits(S).length/m,m/7,cost[q.j],influence/32,active/32,unresolvedInfluence/32,entropy/32,(ca-cb)**2/1024];
        z.push({...q,gross,net:gross-cost[q.j],x})
      }fcache.set(key,z);return z}
    function training(){v(all,w.h);const examples=[];for(const key of [...dp.keys()]){const [s,h0]=key.split(":"),S=BigInt(s),h=+h0;if(!h)continue;const n=size(S),base=coverage(S);for(const q of opts(S,h)){const target=(v(q.a,h-1).v+v(q.b,h-1).v)/n-cost[q.j]-base;examples.push({x:q.x,y:target-q.net})}}return examples}
    function rootFeatures(){const z=opts(all,3),a=k=>mean(z.map(q=>q.x[k]));return [m,coverage(all)/32,Math.max(...z.map(q=>q.net)),mean(z.map(q=>q.net)),a(7),a(8),a(9),a(10),mean(cost)]}
    function compile(arm,model,bias=0){const policy=new Map();
      function visit(S,h){const key=`${S}:${h}`;if(policy.has(key))return;let j=-1;
        if(h&&arm!=="stop"){
          if(arm==="exact")j=v(S,h).a;
          else if(arm==="two_step")j=v(S,Math.min(2,h)).a;
          else if(arm==="greedy"||arm==="forced"){const n=size(S),base=coverage(S);let best=arm==="forced"?-Infinity:0;for(const q of splits(S)){work.arcs++;const val=(size(q.a)*coverage(q.a)+size(q.b)*coverage(q.b))/n-base-cost[q.j];if(val>best){best=val;j=q.j}}}
          else if(arm==="learned"){let best=bias;for(const q of opts(S,h)){work.score+=q.x.length+1;const score=q.net+model.predict(q.x);if(score>best){best=score;j=q.j}}}
        }
        policy.set(key,j);if(j>=0){const a=S&~qs[j],b=S&qs[j];assert(a&&b);visit(a,h-1);visit(b,h-1)}
      }
      visit(all,w.h);
      let planNet=0,testNet=0,calls=0,cert=0;
      for(let t=0;t<N;t++){let S=all,h=w.h,c=0,k=0;while(h){const j=policy.get(`${S}:${h}`);if(j<0)break;S=t>>j&1?S&qs[j]:S&~qs[j];c+=cost[j];k++;h--}assert(S&(1n<<BigInt(t)));
        planNet+=coverage(S)-c;let z=0;for(const f of w.test){const a=(S&f)===0n?0:(S&f)===S?1:-1;if(a>=0){assert(a===Number(!!(f&(1n<<BigInt(t)))));z++}}
        testNet+=z/2-c;cert+=z/2;calls+=k;
      }
      if(arm==="exact")assert(planNet===v(all,w.h).v);
      const units=sum(Object.values(work));return {plan:planNet/N,test:testNet/N,calls:calls/N,certified:cert/N,units,work:{...work},policyStates:policy.size}
    }
    return {training,rootFeatures,compile,work,oracle:()=>v(all,w.h)}
  }
  const make=(split,start,n)=>Array.from({length:n},(_,i)=>world(start+i,split));
  const train=make("train",22101,48),meta=make("meta",22201,32),dev=make("dev",22301,20),pilot=make("pilot",22401,48),arms=["stop","greedy","forced","two_step","learned","exact"];
  const trainRows=train.flatMap(w=>engine(w).training()),model=fit(trainRows,.03);
  const biases=[-1,-.5,0,.5,1],devBias=biases.map(b=>({b,net:mean(dev.map(w=>engine(w).compile("learned",model,b).test))})),bias=devBias.reduce((a,b)=>b.net>a.net?b:a).b;
  function collect(ws){return ws.map(w=>{const e=engine(w),x=e.rootFeatures(),featureUnits=sum(Object.values(e.work));return {root:w.root,family:w.family,m:w.m,x,featureUnits,arms:Object.fromEntries(arms.map(a=>[a,engine(w).compile(a,model,bias)]))}})}
  const mr=collect(meta),dr=collect(dev),pr=collect(pilot),metaModels={};
  for(const a of arms){metaModels[a]={net:fit(mr.map(r=>({x:r.x,y:r.arms[a].plan})),.1),logWork:fit(mr.map(r=>({x:r.x,y:Math.log1p(r.arms[a].units)})),.1)}}
  const lambdas=[0,.0001,.001,.005,.02];
  function metrics(rows){return Object.fromEntries(arms.map(a=>[a,{net:mean(rows.map(r=>r.arms[a].test)),planningNet:mean(rows.map(r=>r.arms[a].plan)),calls:mean(rows.map(r=>r.arms[a].calls)),units:mean(rows.map(r=>r.arms[a].units)),cert:mean(rows.map(r=>r.arms[a].certified)),meanRegretToExactPlan:mean(rows.map(r=>r.arms.exact.plan-r.arms[a].plan))}]))}
  const metarows=[];
  for(const l of lambdas){const fixed=arms.reduce((a,b)=>mean(dr.map(r=>r.arms[b].test-l*r.arms[b].units))>mean(dr.map(r=>r.arms[a].test-l*r.arms[a].units))?b:a),score=(r,a)=>r.arms[a].test-l*r.arms[a].units;
    function select(r){let a=arms[0],best=-Infinity;for(const b of arms){const z=metaModels[b].net.predict(r.x)-l*Math.max(0,Math.expm1(metaModels[b].logWork.predict(r.x)));if(z>best){best=z;a=b}}return a}
    // Charge root feature extraction and 2 linear predictions per candidate (including the intercept).
    const decisions=pr.map(r=>{const a=select(r),overhead=r.featureUnits+2*arms.length*(r.x.length+1);return {root:r.root,chosen:a,net:score(r,a)-l*overhead,units:r.arms[a].units+overhead,fixedNet:score(r,fixed),oracleNet:Math.max(...arms.map(a=>score(r,a)))}});
    metarows.push({lambda:l,fixed,learnedNet:mean(decisions.map(r=>r.net)),fixedNet:mean(decisions.map(r=>r.fixedNet)),portfolioOracle:mean(decisions.map(r=>r.oracleNet)),learnedUnits:mean(decisions.map(r=>r.units)),chosen:Object.fromEntries(arms.map(a=>[a,decisions.filter(r=>r.chosen===a).length])),decisions});
  }
  return {evidence:"executed synthetic exact masks and trained ridge residual/meta portfolio selectors; abstract operation costs, no latency or pretrained neural claim",roots:{train:train.length,meta:meta.length,dev:dev.length,pilot:pilot.length},trainingExamples:trainRows.length,model:serial(model),devBias,bias,metaModels:Object.fromEntries(arms.map(a=>[a,{net:serial(metaModels[a].net),logWork:serial(metaModels[a].logWork)}])),dev:metrics(dr),pilot:metrics(pr),byFamily:Object.fromEntries([...new Set(pr.map(r=>r.family))].map(f=>[f,metrics(pr.filter(r=>r.family===f))])),metaResults:metarows,rows:{meta:mr,dev:dr,pilot:pr},limits:"work counts actual uncached planning certificate inspections (including terminal coverage scoring on planning sample), per-query feature word scans, DP/greedy candidate arcs and learned linear score terms. Masks/contract construction, BigInt bit lengths, popcounts, cache/hash overhead, final evaluation and training are outside unit model. Meta selection separately charges feature pass and score terms; online measured time not inferred. Pilot is exposed development."}
}
