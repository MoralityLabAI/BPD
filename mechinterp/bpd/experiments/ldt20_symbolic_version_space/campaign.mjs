/* LDT20: exact BDD version-space compilation and acquisition. */
export function ldt20(){
  const assert=(p,m="assertion failed")=>{if(!p)throw Error(m)};
  class BDD{
    constructor(n){this.n=n;this.nodes=[{v:n},{v:n}];this.unique=new Map();this.memo=new Map();this.neg=new Map([[0,1],[1,0]]);this.satMemo=new Map();this.countMemo=new Map();this.lits=Array.from({length:n},(_,v)=>this.mk(v,0,1))}
    mk(v,l,h){if(l===h)return l;assert(v<this.nodes[l].v&&v<this.nodes[h].v,"order");const k=`${v},${l},${h}`;if(this.unique.has(k))return this.unique.get(k);const id=this.nodes.length;this.nodes.push({v,l,h});this.unique.set(k,id);return id}
    not(a){if(this.neg.has(a))return this.neg.get(a);const {v,l,h}=this.nodes[a],z=this.mk(v,this.not(l),this.not(h));this.neg.set(a,z);this.neg.set(z,a);return z}
    apply(op,a,b){if(a>b)[a,b]=[b,a];if(a===b)return op==="xor"?0:a;if(op==="and"){if(!a)return 0;if(a===1)return b}else if(op==="or"){if(!a)return b;if(a===1)return 1}else{if(!a)return b;if(a===1)return this.not(b)}
      const key=`${op},${a},${b}`;if(this.memo.has(key))return this.memo.get(key);const A=this.nodes[a],B=this.nodes[b],v=Math.min(A.v,B.v);const z=this.mk(v,this.apply(op,A.v===v?A.l:a,B.v===v?B.l:b),this.apply(op,A.v===v?A.h:a,B.v===v?B.h:b));this.memo.set(key,z);return z}
    and(a,b){return this.apply("and",a,b)}
    or(a,b){return this.apply("or",a,b)}
    xor(a,b){return this.apply("xor",a,b)}
    sat(a,b){if(a>b)[a,b]=[b,a];if(!a)return false;if(a===1||a===b)return true;const key=`${a},${b}`;if(this.satMemo.has(key))return this.satMemo.get(key);
      const A=this.nodes[a],B=this.nodes[b],v=Math.min(A.v,B.v);const z=this.sat(A.v===v?A.l:a,B.v===v?B.l:b)||this.sat(A.v===v?A.h:a,B.v===v?B.h:b);this.satMemo.set(key,z);return z}
    count(a,level=0){if(!a)return 0n;if(a===1)return 1n<<BigInt(this.n-level);const {v,l,h}=this.nodes[a];if(!this.countMemo.has(a))this.countMemo.set(a,this.count(l,v+1)+this.count(h,v+1));return this.countMemo.get(a)<<BigInt(v-level)}
    eval(a,x){while(a>1){const {v,l,h}=this.nodes[a];a=(x>>BigInt(v))&1n?h:l}return a}
    reach(roots){const seen=new Set();function rec(a,m){if(a<2||seen.has(a))return;seen.add(a);rec(m.nodes[a].l,m);rec(m.nodes[a].h,m)}for(const a of roots)rec(a,this);return seen}
    support(roots){return [...new Set([...this.reach(roots)].map(a=>this.nodes[a].v))].sort((a,b)=>a-b)}
    certificate(S,f){if(!S)throw Error("empty version space");const yes=this.sat(S,f),no=this.sat(S,this.not(f));return yes&&no?-1:yes?1:0}
  }
  const rng=seed=>{let x=seed>>>0;return n=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)%n}};
  const ref={T:[[0,1,1,0,0,3,3,0],[0,1,0,1,1,2,2,1],[3,2,3,2,1,2,1,2],[3,2,2,3,0,3,0,3]],Y:[0,0,1,0],start:0};
  function words(R,n,L,k,exclude=new Set()){const rows=[];while(rows.length<n){const w=Array.from({length:L},()=>R(k)),key=w.join(",");if(!exclude.has(key)){exclude.add(key);rows.push(w)}}return rows}
  function world(root,m=6){const R=rng(20261130+root*7919),cells=[],T=ref.T.flat(),used=new Set();while(cells.length<m){let i=R(T.length);if(used.has(i))continue;used.add(i);let a=T[i],b=R(3);if(b>=a)b++;cells.push({s:Math.floor(i/8),a:i%8,options:R(2)?[a,b]:[b,a]})}
    const length=6+R(13),seen=new Set(),plan=words(R,32,length,8,seen),test=words(R,32,length,8,seen);return {root,...ref,cells,plan,test,costs:Array(m).fill(1),h:3}}
  function prepare(w){
    const b=new BDD(w.cells.length),map=new Map(w.cells.map((c,i)=>[`${c.s},${c.a}`,i]));let partitionChecks=0;
    function compile(word){let p=Array(w.Y.length).fill(0);p[w.start]=1;for(const a of word){const next=Array(p.length).fill(0);for(let s=0;s<p.length;s++)if(p[s]){const j=map.get(`${s},${a}`);if(j===undefined){const d=w.T[s][a];next[d]=b.or(next[d],p[s])}else{const [l,h]=w.cells[j].options;next[l]=b.or(next[l],b.and(p[s],b.not(b.lits[j])));next[h]=b.or(next[h],b.and(p[s],b.lits[j]))}}
      let all=0;for(const z of next){assert(!b.sat(all,z),"non-disjoint state predicates");all=b.or(all,z)}assert(all===1,"state predicates do not cover universe");partitionChecks++;p=next}
      return p.reduce((f,z,i)=>w.Y[i]?b.or(f,z):f,0)}
    const plan=w.plan.map(compile),test=w.test.map(compile);const outputNodes=b.reach([...plan,...test]).size;
    const S=w.constraint? w.constraint(b):1;assert(S!==0);
    const outputSupport=b.support(plan),fullQuery=Array.from({length:w.cells.length},(_,i)=>i);
    return {w,b,S,plan,test,outputNodes,outputSupport,fullQuery,partitionChecks}
  }
  function direct(w,word,x){let s=w.start;for(const a of word){const j=w.cells.findIndex(c=>c.s===s&&c.a===a);s=j<0?w.T[s][a]:w.cells[j].options[Number((x>>BigInt(j))&1n)]}return w.Y[s]}
  function planner(P,queries=P.fullQuery,ms=P.plan,horizon=P.w.h,costs=P.w.costs){
    const {b,S}=P,cache=new Map(),covCache=new Map();let transitions=0;
    const multiplicity=new Map();for(const f of ms)multiplicity.set(f,(multiplicity.get(f)||0)+1);
    function coverage(s){if(!covCache.has(s)){let n=0;for(const [f,w] of multiplicity)if(b.certificate(s,f)>=0)n+=w;covCache.set(s,n)}return covCache.get(s)}
    function solve(s,h){const k=`${s},${h}`;if(cache.has(k))return cache.get(k);const mass=b.count(s);let best={v:mass*BigInt(coverage(s)),a:-1};if(h)for(const j of queries){const a=b.and(s,b.not(b.lits[j])),c=b.and(s,b.lits[j]);if(!a||!c)continue;transitions++;const v=solve(a,h-1).v+solve(c,h-1).v-BigInt(costs[j])*mass;if(v>best.v)best={v,a:j}}cache.set(k,best);return best}
    const ans=solve(S,horizon);
    function run(x,fs=P.test,evalCosts=costs){assert(b.eval(S,x)===1);let s=S,h=horizon,cost=0,calls=0;while(h){const a=solve(s,h).a;if(a<0)break;const bit=Number((x>>BigInt(a))&1n);s=b.and(s,bit?b.lits[a]:b.not(b.lits[a]));assert(b.eval(s,x));calls++;cost+=evalCosts[a];h--}
      let cert=0;for(let i=0;i<fs.length;i++){const a=b.certificate(s,fs[i]);if(a>=0){assert(a===b.eval(fs[i],x));cert++}}return {cert,calls,cost,net:cert-cost}}
    return {num:ans.v,first:ans.a,run,states:()=>cache.size,transitions:()=>transitions,coverage};
  }
  function explicit(P,horizon=P.w.h){const {w,b,S}=P,n=2**w.cells.length;assert(n<=1024);const ids=Array.from({length:n},(_,i)=>i).filter(i=>b.eval(S,BigInt(i)));
    const vals=w.plan.map(word=>Array.from({length:n},(_,i)=>direct(w,word,BigInt(i))));let assertions=0;
    const cache=new Map();function dp(H,h){const k=H.join(",")+":"+h;if(cache.has(k))return cache.get(k);let cov=vals.filter(v=>H.every(i=>v[i]===v[H[0]])).length,best={v:BigInt(H.length*cov),a:-1};if(h)for(let j=0;j<w.cells.length;j++){const a=H.filter(i=>!(i>>j&1)),c=H.filter(i=>i>>j&1);if(!a.length||!c.length)continue;const v=dp(a,h-1).v+dp(c,h-1).v-BigInt(w.costs[j]*H.length);if(v>best.v)best={v,a:j}}cache.set(k,best);return best}
    for(let i=0;i<n;i++)for(const [fs,ws] of [[P.plan,w.plan],[P.test,w.test]])for(let j=0;j<fs.length;j++){assert(b.eval(fs[j],BigInt(i))===direct(w,ws[j],BigInt(i)),"BDD truth mismatch");assertions++}
    for(const [f,vs] of P.plan.map((f,i)=>[f,vals[i]])){const cnt=ids.reduce((z,i)=>z+vs[i],0);assert(b.count(b.and(S,f))===BigInt(cnt));assert(b.certificate(S,f)===(cnt===0?0:cnt===ids.length?1:-1));assertions++}
    return {root:dp(ids,horizon),ids,assertions,states:cache.size}
  }
  const oldRows=[],correlatedRows=[];let directChecks=0,plannerChecks=0,partitionChecks=0;
  for(let root=19001;root<19065;root++){
    const P=prepare(world(root)),E=explicit(P),D=planner(P);assert(D.num===E.root.v&&D.first===E.root.a);plannerChecks++;directChecks+=E.assertions;partitionChecks+=P.partitionChecks;
    let cert=0,calls=0,net=0,planNet=0;for(const i of E.ids){const r=D.run(BigInt(i));cert+=r.cert;calls+=r.calls;net+=r.net;planNet+=D.run(BigInt(i),P.plan).net}
    assert(BigInt(planNet)===D.num);
    oldRows.push({root,outputNodes:P.outputNodes,managerNodes:P.b.nodes.length,outputVariables:P.outputSupport.length,plannerStates:D.states(),explicitStates:E.states,first:D.first,sumCert:cert,sumCalls:calls,sumNet:net,sumPlanNet:planNet});
  }
  for(let root=20001;root<20017;root++){
    const w=world(root,6);w.h=3;w.constraint=b=>b.and(b.not(b.xor(b.lits[0],b.lits[5])),b.or(b.lits[1],b.lits[2]));w.costs=[3,1,2,1,1,1];
    const P=prepare(w),E=explicit(P),D=planner(P);assert(D.num===E.root.v&&D.first===E.root.a);assert(P.b.count(P.S)===BigInt(E.ids.length));assert(E.ids.every(i=>(i&1)===(i>>5&1)&&((i>>1&1)||(i>>2&1))));let net=0;for(const i of E.ids)net+=D.run(BigInt(i),P.plan).net;assert(BigInt(net)===D.num);
    directChecks+=E.assertions;plannerChecks++;partitionChecks+=P.partitionChecks;correlatedRows.push({root,completions:E.ids.length,first:D.first,planningNet:Number(D.num)/E.ids.length,outputNodes:P.outputNodes,managerNodes:P.b.nodes.length,plannerStates:D.states()})
  }
  const proxy={root:0,T:[[0],[1]],Y:[0,1],start:0,cells:[{s:0,a:0,options:[0,1]},{s:1,a:0,options:[0,1]}],plan:Array.from({length:4},()=>[0]),test:[[0]],costs:[3,1],h:1,constraint:b=>b.not(b.xor(b.lits[0],b.lits[1]))};
  const Q=prepare(proxy),full=planner(Q),restricted=planner(Q,Q.outputSupport);assert(Q.outputSupport.join()==="0"&&full.first===1&&restricted.first===0);assert(full.num===6n&&restricted.num===2n);plannerChecks+=2;
  const R=rng(20261130),big={root:64000,T:Array.from({length:8},()=>Array(8).fill(0)),Y:[0,1,0,1,0,1,0,1],start:0,cells:[],plan:words(R,64,12,4),test:words(R,64,12,4),costs:Array(64).fill(1),h:3};
  for(let s=0;s<8;s++)for(let a=0;a<8;a++)big.cells.push({s,a,options:[0,1]});
  const P=prepare(big),D=planner(P,P.outputSupport);assert(P.outputSupport.length===8);assert(P.b.count(P.S)===(1n<<64n));
  const small={...big,cells:P.outputSupport.map(i=>big.cells[i]),costs:Array(8).fill(1)};const p=prepare(small),E=explicit(p),d=planner(p);assert(d.num===E.root.v&&D.num===d.num*(1n<<56n));assert(D.first===P.outputSupport[d.first]);
  directChecks+=E.assertions;plannerChecks++;partitionChecks+=P.partitionChecks+p.partitionChecks;
  let bigCert=0,bigCalls=0;for(const i of E.ids){let x=0n;for(let j=0;j<8;j++)if(i>>j&1)x|=1n<<BigInt(P.outputSupport[j]);const a=D.run(x),c=d.run(BigInt(i));assert(JSON.stringify(a)===JSON.stringify(c));bigCert+=a.cert;bigCalls+=a.calls}
  const ordering=[];for(let k=2;k<=12;k++){
    function equal(interleaved){const b=new BDD(2*k);let root=1;for(let i=0;i<k;i++){const a=interleaved?2*i:i,c=interleaved?2*i+1:i+k;root=b.and(root,b.not(b.xor(b.lits[a],b.lits[c])))}assert(b.count(root)===(1n<<BigInt(k)));return {reachableNodes:b.reach([root]).size,managerNodes:b.nodes.length}}
    const a=equal(true),c=equal(false);assert(a.reachableNodes===3*k&&c.reachableNodes===3*(2**k)-3);ordering.push({pairs:k,interleaved:a.reachableNodes,grouped:c.reachableNodes,interleavedAllocated:a.managerNodes,groupedAllocated:c.managerNodes})
  }
  const W={root:1,T:[[0,0],[1,1]],Y:[0,1],start:0,cells:[{s:0,a:0,options:[0,1]},{s:0,a:1,options:[0,1]}],plan:Array.from({length:4},()=>[0]),test:Array.from({length:4},()=>[1]),costs:[1,1],h:1};
  const WP=prepare(W),A=planner(WP),B=planner(WP,WP.fullQuery,WP.test);assert(A.first===0&&B.first===1);assert(A.run(0n).net===-1&&B.run(0n).net===3);
  function mean(rows,key){return rows.reduce((a,r)=>a+r[key],0)/rows.length}
  // Fresh workload-size development panel. Draw words IID WITH replacement to
  // match the finite-sample theorem's assumptions. Use disjoint RNG streams;
  // overlapping words are legitimate independent draws of the same workload law.
  const workloadRows=[];
  function iid(R,n,L,k){return Array.from({length:n},()=>Array.from({length:L},()=>R(k)))}
  for(let root=21001;root<21049;root++){
    const w=world(root),L=w.plan[0].length;w.plan=iid(rng(root*193+17),512,L,8);w.test=iid(rng(root*257+31),256,L,8);
    const P=prepare(w),cost=Array(6).fill(8),oracle=planner(P,P.fullQuery,P.test,3,cost);
    const oracleNet=Number(oracle.num)/(64*8),row={root,oracleNet,arms:{}};
    for(const n of [32,128,512]){
      const z=planner(P,P.fullQuery,P.plan.slice(0,n),3,Array(6).fill(n/32));let sum=0,calls=0,cert=0;
      for(let x=0;x<64;x++){const a=z.run(BigInt(x),P.test,cost);sum+=a.net;calls+=a.calls;cert+=a.cert}
      const net=sum/(64*8);assert(net<=oracleNet);row.arms[n]={net,regret:oracleNet-net,queries:calls/64,certified:cert/(64*8),planningNet:Number(z.num)/(64*n/32)}
    }
    workloadRows.push(row)
  }
  const workload={roots:workloadRows.length,testWords:256,meanOracleNet:mean(workloadRows,"oracleNet"),arms:Object.fromEntries([32,128,512].map(n=>[n,Object.fromEntries(["net","regret","queries","certified","planningNet"].map(k=>[k,mean(workloadRows.map(r=>r.arms[n]),k)]))])),rows:workloadRows};
  return {evidence:"executed exact finite BDD and independent explicit oracles; synthetic development only; no neural runs or timing claim",directChecks,plannerChecks,partitionChecks,
    ldt19:{roots:oldRows.length,meanOutputNodes:mean(oldRows,"outputNodes"),maxOutputNodes:Math.max(...oldRows.map(x=>x.outputNodes)),meanManagerNodes:mean(oldRows,"managerNodes"),meanPlannerStates:mean(oldRows,"plannerStates"),meanCertified:mean(oldRows,"sumCert")/64,meanQueries:mean(oldRows,"sumCalls")/64,meanNet:mean(oldRows,"sumNet")/64,meanPlanningNet:mean(oldRows,"sumPlanNet")/64,rows:oldRows},
    correlated:{roots:correlatedRows.length,completionsPerRoot:24,rows:correlatedRows},
    proxy:{outputSupport:Q.outputSupport,fullFirst:full.first,restrictedFirst:restricted.first,fullNet:Number(full.num)/2,restrictedNet:Number(restricted.num)/2},
    large:{unknownCells:64,completions:P.b.count(P.S).toString(),outputSupport:P.outputSupport,outputNodes:P.outputNodes,managerNodes:P.b.nodes.length,plannerStates:D.states(),plannerTransitions:D.transitions(),first:D.first,planningNetNumerator:D.num.toString(),meanPlanningNet:Number(D.num)/Number(P.b.count(P.S)),meanCertified:bigCert/E.ids.length,meanQueries:bigCalls/E.ids.length,reducedExplicitCompletions:E.ids.length},
    ordering,shift:{planningFirst:A.first,evaluationFirst:B.first,planningPolicyEvaluationNet:-1,evaluationOptimalNet:3},workload}
}
