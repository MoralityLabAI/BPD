"use strict";
function run(start=0,end=64){
 const D=64,ROOTS=64,PRIOR=8,BATCH=8,REGIMES=[4,6,8,10,4,10],OFFERED=56,CAP=208,Q=32,DIAG=16,SH=4;
 const NAMES=["batch_hybrid","greedy_hybrid","batch_flat","greedy_flat","rank8_hybrid","fixed_spill","fixed_only","raw"];
 let checks=0;
 function check(x,m){if(!x)throw Error(m);checks++}
 function rng(s){s>>>=0;return ()=>{s^=s<<13;s^=s>>>17;s^=s<<5;return s>>>0}}
 const range=n=>Array.from({length:n},(_,i)=>i),bit=range(D).map(i=>1n<<BigInt(i)),hex=w=>w.toString(16).padStart(16,"0");
 function shuffle(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){let j=r()%(i+1);[a[i],a[j]]=[a[j],a[i]]}return a}
 function parity(v){v^=v>>32n;v^=v>>16n;v^=v>>8n;v^=v>>4n;v^=v>>2n;v^=v>>1n;return Number(v&1n)}
 function feature(a,b){let x=0n;for(let i=0;i<8;i++)if(a&(1<<i))x|=BigInt(b)<<BigInt(i*8);return x}
 function lead(x){for(let j=63;j>=0;j--)if(x&bit[j])return j;return -1}
 // Ordered echelon vectors. The coordinate bits refer to insertion order.
 function reduce(B,w){let c=0;for(let j=0;j<B.length;j++){if(w&bit[B[j].p]){w^=B[j].w;c^=1<<j}}return [w,c]}
 function append(B,w){let [r]=reduce(B,w);if(r===0n)return false;B.push({w:r,p:lead(r)});return true}
 function mat(B,c){let w=0n;for(let i=0;i<B.length;i++)if(c&(1<<i))w^=B[i].w;return w}
 function rank(A){let B=[];for(const w of A)append(B,w);return B.length}
 function basis8(pool){let B=[],a=[];for(const x of pool){if(append(B,BigInt(x)))a.push(x);if(B.length===8)break}check(a.length===8,"generator design rank");return a}
 function design(L,R){let a=basis8(L),b=basis8(R),xs=a.flatMap(x=>b.map(y=>feature(x,y)));check(xs.length===64&&rank(xs)===64,"full support design");return xs}
 function acquire(w,X){let P=Array(D).fill(null);for(const x of X){let v=x,y=parity(w&x);for(let i=D-1;i>=0;i--){if(!(v&bit[i]))continue;if(!P[i]){P[i]=[v,y];break}v^=P[i][0];y^=P[i][1]}}let u=0n;for(let i=0;i<D;i++){check(P[i]!==null,"full acquisition rank");if(parity(u&P[i][0])!==P[i][1])u^=bit[i]}check(u===w,"exact learned mask");return u}
 function queries(L,R,r){let out=[],seen=new Set();while(out.length<Q){let a=L[r()%L.length],b=R[r()%R.length],id=a*256+b;if(seen.has(id))continue;seen.add(id);out.push(feature(a,b))}return out}
 function state(B=[],heads=new Map(),spills=new Map()){return {B:B.slice(),heads:new Map(heads),spills:new Map(spills)}}
 function bytes(s){return OFFERED+9*s.B.length+Math.max(1,Math.ceil(s.B.length/8))*s.heads.size+8*s.spills.size}
 function served(s,id){return s.heads.has(id)||s.spills.has(id)}
 function lookup(s,id){if(s.heads.has(id))return mat(s.B,s.heads.get(id));return s.spills.get(id)}
 function key(B){let basis=B.map(x=>x.w).slice(); // Canonical span fingerprint, independent of insertion order.
  let P=Array(D).fill(0n);for(let w of basis){for(let i=D-1;i>=0;i--)if(w&bit[i]){if(P[i])w^=P[i];else{P[i]=w;break}}}
  for(let i=0;i<D;i++)if(P[i])for(let j=i+1;j<D;j++)if(P[j]&bit[i])P[j]^=P[i];return P.filter(x=>x!==0n).map(hex).join(":")}
 function makeProposal(s,offers,additions,allowSpill,limit){
  let t=state(s.B,s.heads,s.spills);
  for(const w of additions)append(t.B,w);
  if(t.B.length>limit)return null;
  for(const [id,w] of t.spills){let [r,c]=reduce(t.B,w);if(r===0n){t.spills.delete(id);t.heads.set(id,c)}}
  if(bytes(t)>CAP)return null;
  const width=Math.max(1,Math.ceil(t.B.length/8));
  const choices=offers.map(o=>{let [r,c]=reduce(t.B,o.w);return {o,c,inSpan:r===0n,cost:r===0n?width:8}}).filter(o=>o.inSpan||allowSpill).sort((a,b)=>a.cost-b.cost||a.o.id-b.o.id);
  let admitted=0;
  for(const a of choices){if(bytes(t)+a.cost>CAP)continue;if(a.inSpan)t.heads.set(a.o.id,a.c);else t.spills.set(a.o.id,a.o.w);admitted++}
  return {s:t,admitted,bytes:bytes(t),rank:t.B.length};
 }
 function better(a,b){return a!==null&&(b===null||a.admitted>b.admitted||a.admitted===b.admitted&&(a.bytes<b.bytes||a.bytes===b.bytes&&a.rank<b.rank))}
 function optimize(s,offers,kind){
  const allow=kind.includes("hybrid")||kind==="fixed_spill",limit=kind==="rank8_hybrid"?8:10;
  let trials=0,best=makeProposal(s,offers,[],allow,limit);trials++;
  check(best!==null,"old state feasible");
  if(kind==="fixed_spill"||kind==="fixed_only")return {...best,trials};
  if(kind.startsWith("batch")||kind==="rank8_hybrid"){
   let seen=new Set([key(s.B)]);
   for(let mask=1;mask<(1<<offers.length);mask++){
    let B=s.B.slice(),additions=[];for(let j=0;j<offers.length;j++)if(mask&(1<<j)){if(append(B,offers[j].w))additions.push(offers[j].w)}
    if(B.length>limit)continue;let k=key(B);if(seen.has(k))continue;seen.add(k);
    let c=makeProposal(s,offers,additions,allow,limit);trials++;if(better(c,best))best=c;
   }
   return {...best,trials};
  }
  let additions=[];
  // Greedy one-direction lookahead. Stop at a local optimum of the same objective.
  while(true){let pick=null,win=best;
   for(const o of offers){let B=s.B.slice();for(const w of additions)append(B,w);if(!append(B,o.w)||B.length>limit)continue;let c=makeProposal(s,offers,[...additions,o.w],allow,limit);trials++;if(better(c,win)){win=c;pick=o.w}}
   if(pick===null)break;additions.push(pick);best=win;
  }
  return {...best,trials};
 }
 function raw(s,offers){let t=state([],[],s.spills),admitted=0;for(const o of offers)if(bytes(t)+8<=CAP){t.spills.set(o.id,o.w);admitted++}return {s:t,admitted,bytes:bytes(t),rank:0,trials:1}}
 function audit(s,old,all){check(bytes(s)<=CAP,"budget");check(s.B.length<=10&&rank(s.B.map(x=>x.w))===s.B.length,"bank rank");for(const [id,w] of old){check(served(s,id)&&lookup(s,id)===w,"old function preserved")}for(const [id,c] of s.heads){check(!s.spills.has(id)&&c<(1<<s.B.length)&&lookup(s,id)===all[id].w,"head exact")}for(const [id,w] of s.spills){check(w===all[id].w,"spill exact")}}
 function evaluate(s,offers){let correct=0,den=0,servedRules=0,parityCalls=0,wordXors=0;for(const o of offers){den+=Q;if(!served(s,o.id))continue;servedRules++;const w=lookup(s,o.id),c=s.heads.get(o.id);let terms=0;if(c!==undefined)for(let i=0;i<s.B.length;i++)terms+=+(!!(c&(1<<i)));wordXors+=terms;
   // Materialize one mask per rule and batch the queries. No persistent materialized cache.
   for(const x of o.q){let a=parity(w&x);correct+=+(a===parity(o.truth&x));parityCalls++}}
  return {correct,den,served:servedRules,parityCalls,wordXors};
 }
 function diag(base,offers,rr){
  let rs=offers.map(o=>reduce(base,o.w)[0]),u=[...new Set(rs.filter(x=>x!==0n))];
  let pairs=[];for(let i=0;i<u.length;i++)for(let j=i+1;j<u.length;j++)pairs.push([i,j]);
  function count(pair,score=false){let A=base.slice();for(const i of pair)append(A,u[i]);let n=0;for(const o of offers){let [r,c]=reduce(A,o.w);if(r===0n){check(mat(A,c)===o.w,"diagnostic head parity");if(score){for(const x of o.q)n+=+(parity(mat(A,c)&x)===parity(o.truth&x))}else n+=Q}}return n}
  if(pairs.length===0){let pair=range(u.length),v=count(pair,true);return {dose:u.length,counts:Array(SH+2).fill(v),distinct:u.length,selected:[pair,pair,...Array(SH).fill(pair)]}}
  let best=pairs[0],v=-1;for(const pair of pairs){let n=count(pair);if(n>v){v=n;best=pair}}
  let first=0,frequency=-1;for(let i=0;i<u.length;i++){let n=rs.filter(x=>x===u[i]).length;if(n>frequency){frequency=n;first=i}}
  let greedy=pairs.find(x=>x.includes(first)),g=-1;for(const pair of pairs)if(pair.includes(first)){let n=count(pair);if(n>g){g=n;greedy=pair}}
  let shams=range(SH).map(()=>pairs[rr()%pairs.length]);const bv=count(best,true),gv=count(greedy,true);check(bv===v&&gv===g,"label-free allocation parity");return {dose:2,counts:[bv,gv,...shams.map(pair=>count(pair,true))],distinct:u.length,selected:[best,greedy,...shams]};
 }
 let rows=[];
 for(let root=start;root<end;root++){
  const seed=(Math.imul(root+1,0x85ebca6b)^0x4b433131)>>>0,r=rng(seed),qr=rng(seed^0xaabb0123),dr=rng(seed^0x1a6f2301),ds=rng(seed^0x31abf91c);
  let oracle=[],trueB=[];while(oracle.length<10){let w=(BigInt(r())<<32n)|BigInt(r());if(append(trueB,w))oracle.push(w)}
  const L=shuffle(range(255).map(i=>i+1),r),R=shuffle(range(255).map(i=>i+1),r),train=design(L.slice(0,80),R.slice(0,80)),support=design(L.slice(80,160),R.slice(80,160)),QL=L.slice(160),QR=R.slice(160);
  check(new Set(L).size===255&&new Set(R).size===255,"entity partition");
  function target(c){let w=0n;for(let i=0;i<10;i++)if(c&(1<<i))w^=oracle[i];return w}
  function offer(id,k,co,X,qRng,coefRng){let c=co??(1+coefRng()%((1<<k)-1)),truth=target(c);return {id,w:acquire(truth,X),truth,q:queries(QL,QR,qRng)}}
  let prior=range(PRIOR).map(i=>offer(i,4,i<4?1<<i:null,train,qr,r)),B=[];
  for(const o of prior)append(B,o.w);check(B.length===4,"prior rank");
  let all=prior.slice(),states={},initial={};
  for(const n of NAMES){let s=state(n==="raw"?[]:B);for(const o of prior){if(n==="raw")s.spills.set(o.id,o.w);else{s.heads.set(o.id,reduce(s.B,o.w)[1])}}audit(s,[],all);states[n]=s;initial[n]={bytes:bytes(s),rank:s.B.length,spill:s.spills.size}}
  let phases=[];
  for(let phase=0;phase<REGIMES.length;phase++){
   let offers=range(BATCH).map(i=>offer(PRIOR+phase*BATCH+i,REGIMES[phase],null,support,qr,r));all.push(...offers);
   let out={phase,regime:REGIMES[phase],offers:offers.map(o=>hex(o.w)),arms:{}};
   for(const n of NAMES){let s=states[n],old=[...s.heads.keys(),...s.spills.keys()].map(id=>[id,lookup(s,id)]),z=n==="raw"?raw(s,offers):optimize(s,offers,n);
    audit(z.s,old,all);let e=evaluate(z.s,offers),ret=evaluate(z.s,all.slice(0,PRIOR+phase*BATCH));check(e.served===z.admitted&&e.correct===Q*e.served&&ret.served>=old.length,"service and retention");
    states[n]=z.s;out.arms[n]={...e,retainedBefore:old.length,retainedAfter:ret.served,oldCorrect:ret.correct,oldDen:ret.den,bytes:z.bytes,rank:z.rank,spills:z.s.spills.size,trials:z.trials,admitted:offers.filter(o=>served(z.s,o.id)).map(o=>o.id),headCount:z.s.heads.size};
   }
   phases.push(out);
  }
  // Fresh repeated allocation diagnostics; use the common first two batches
  // learned masks, regardless of whether a deployed policy admitted them.
  let base6=B.slice();for(const o of all.slice(PRIOR,PRIOR+2*BATCH))append(base6,o.w);
  check(base6.length<=6,"diagnostic base ceiling");
  let primary={counts:Array(6).fill(0),den:DIAG*BATCH*Q,batches:[]};
  for(let j=0;j<DIAG;j++){let offers=range(BATCH).map(i=>offer(OFFERED+j*BATCH+i,10,null,support,dr,ds)),v=diag(base6,offers,dr);primary.batches.push(v);v.counts.forEach((x,i)=>primary.counts[i]+=x)}
  let final={};for(const n of NAMES){let s=states[n];final[n]={bytes:bytes(s),rank:s.B.length,served:s.heads.size+s.spills.size,spills:s.spills.size,headBytes:Math.max(1,Math.ceil(s.B.length/8))*s.heads.size,basis:s.B.map(x=>[hex(x.w),x.p]),heads:[...s.heads],spillRecords:[...s.spills].map(([i,w])=>[i,hex(w)])}}
  rows.push({root,seed,prior:prior.map(o=>hex(o.w)),initial,phases,final,primary,diagnosticBaseRank:base6.length,labels:OFFERED*D,diagnosticLabels:DIAG*BATCH*D});
 }
 return {schema:"KCCL-11/development-v1",start,end,checks,config:{D,PRIOR,BATCH,REGIMES,OFFERED,CAP,Q,DIAG,SH},rows};
}
if(typeof process!=="undefined")console.log(JSON.stringify(run(Number(process.argv[2]??0),Number(process.argv[3]??64))));
