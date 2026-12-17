"use strict";
function run(start=0,end=64){
 const D=64,K=8,T=16,N=128,Q=64,G=12;
 const names=["cold_full","fixed_guarded","adaptive_guarded","retrieval8","retrieval128"];
 let meter=null,checks=0;
 function check(ok,msg){if(!ok)throw Error(msg);checks++}
 function cnt(n){if(meter)meter.bits+=n}
 function rng(seed){let s=seed>>>0;return ()=>{s^=s<<13;s^=s>>>17;s^=s<<5;return s>>>0}}
 const seq=n=>Array.from({length:n},(_,i)=>i), masks=seq(D).map(i=>1n<<BigInt(i));
 function shuffle(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){let j=r()%(i+1);[a[i],a[j]]=[a[j],a[i]]}return a}
 function parity(v){cnt(13);v^=v>>32n;v^=v>>16n;v^=v>>8n;v^=v>>4n;v^=v>>2n;v^=v>>1n;return Number(v&1n)}
 function lab(w,x){cnt(1);return parity(w&x)}
 function pop32(v){v=v-((v>>>1)&0x55555555);v=(v&0x33333333)+((v>>>2)&0x33333333);return Math.imul((v+(v>>>4))&0x0f0f0f0f,0x01010101)>>>24}
 function dist(a,b){let v=a^b,n=pop32(Number(v&0xffffffffn))+pop32(Number(v>>32n));cnt(1+2*n);return n}
 function feature(a,b){let x=0n;for(let i=0;i<8;i++)if(a&(1<<i))x|=BigInt(b)<<BigInt(8*i);return x}
 function sys(d){return {d,rank:0,p:Array(d).fill(null)}}
 function ins(s,x,y){for(let i=s.d-1;i>=0;i--){cnt(1);if(!(x&masks[i]))continue;let p=s.p[i];if(!p){s.p[i]=[x,y];s.rank++;return {kind:1,x}}cnt(2);x^=p[0];y^=p[1]}return {kind:y?-1:0,x:0n}}
 function solve(s){let w=0n;for(let i=0;i<s.d;i++)if(s.p[i]&&lab(w,s.p[i][0])!==s.p[i][1]){cnt(1);w^=masks[i]}return w}
 function bank(){return {s:sys(D),rows:[]}}
 function append(B,w){let a=ins(B.s,w,0);if(a.kind===1)B.rows.push(a.x);check(B.s.rank===B.rows.length,"bank rank");return a.kind===1}
 function copy(B){return {s:{d:D,rank:B.s.rank,p:B.s.p.map(v=>v?v.slice():null)},rows:B.rows.slice()}}
 function project(B,x){let v=0n;for(let i=0;i<B.rows.length;i++)if(lab(B.rows[i],x)){cnt(1);v|=masks[i]}return v}
 function materialize(B,c){let w=0n;for(let i=0;i<B.rows.length;i++){cnt(1);if(c&masks[i]){cnt(1);w^=B.rows[i]}}return w}
 function permute(B,p){return {rows:B.rows.map(w=>{let x=0n;for(let i=0;i<D;i++)if(w&masks[i])x|=masks[p[i]];return x})}}
 function data(w,L,R,n,r){let used=new Set(),out=[];while(out.length<n){let a=L[r()%L.length],b=R[r()%R.length],id=a*256+b;if(used.has(id))continue;used.add(id);let x=feature(a,b);out.push({a,b,x,y:lab(w,x)})}return out}
 function full(A,m,seen=0){let s=sys(D),i=0;while(i<A.length&&s.rank<D){let e=A[i];check(ins(s,e.x,e.y).kind!==-1,"full equation inconsistent");if(i>=seen)m.labels++;i++}return {w:solve(s),used:Math.max(seen,i),rank:s.rank,full:s.rank===D,accepted:false,fallback:false}}
 function reduced(B,A,n){let s=sys(B.rows.length),bad=0;for(let i=0;i<n;i++)bad+=+(ins(s,project(B,A[i].x),A[i].y).kind===-1);return {w:materialize(B,solve(s)),rank:s.rank,bad}}
 function guard(B,A,m,adapt){let s=sys(B.rows.length),used=0,rank=B.rows.length,bad=rank===0,guards=0,w=0n;
  while(!bad&&s.rank<rank&&used<A.length){let e=A[used++];m.labels++;bad=ins(s,project(B,e.x),e.y).kind===-1}
  if(s.rank<rank)bad=true;
  if(!bad){w=materialize(B,solve(s));while(guards<G&&used<A.length){let e=A[used++];m.labels++;guards++;if(lab(w,e.x)!==e.y){bad=true;break}}if(guards<G)bad=true}
  if(bad){let f=full(A,m,used);if(adapt&&f.full)append(B,f.w);return {...f,fallback:true,guards}}
  return {w,rank,used,accepted:true,fallback:false,full:false,guards};
 }
 const blank=()=>({bits:0,labels:0});
 function measure(m,f){let prev=meter;meter=m;let a=f();meter=prev;return a}
 function predict(f,x){if("w" in f)return lab(f.w,x);let best=Infinity,y=0;for(const e of f.data){let h=dist(e.x,x);if(h<best){best=h;y=e.y}}return y}
 function score(f,A){return A.reduce((s,e)=>s+ +(predict(f,e.x)===e.y),0)}
 const hex=w=>w.toString(16).padStart(16,"0");
 function stats(arm){return {arm,correct:0,den:0,labels:0,bits:0,query_bits:0,fallback:0,accepted:0,false_accept:0,uncertified_full:0,exact_rules:0,fidelity95:0}}
 let rows=[];
 for(let root=start;root<end;root++){
  const seed=(Math.imul(root+1,0x9e3779b9)^0x4b433036)>>>0,r=rng(seed),tr=rng(seed^0x41f2c933),ev=rng(seed^0x2b7a3317),sh=rng(seed^0x9a71f240);
  let oracle=bank(),base=[];
  while(base.length<12){let w=(BigInt(r())<<32n)|BigInt(r());if(append(oracle,w))base.push(w)}
  function target(c){let w=0n;for(let i=0;i<base.length;i++)if(c&(1<<i))w^=base[i];return w}
  const left=shuffle(seq(255).map(i=>i+1),r),right=shuffle(seq(255).map(i=>i+1),r),trainL=left.slice(0,80),trainR=right.slice(0,80),supportL=left.slice(80,160),supportR=right.slice(80,160),queryL=left.slice(160),queryR=right.slice(160);
  check(new Set(left).size===255&&new Set(right).size===255,"entity pools");
  const c=shuffle(seq(255).map(i=>i+1),r),cs=[c.slice(T,2*T),shuffle(seq(3840).map(i=>i+256),r).slice(0,T),c.slice(2*T,3*T)];
  const B=bank(),fit=blank();let trainFull=0,trainExact=0;
  for(const a of c.slice(0,T)){let w=target(a),A=data(w,trainL,trainR,N,tr);let f=measure(fit,()=>{let f=full(A,fit);if(f.full)append(B,f.w);return f});trainFull+=+f.full;trainExact+=+(f.w===w)}
  const initialRank=B.rows.length,norm=B.rows.reduce((s,w)=>s+dist(w,0n),0),shams=seq(4).map(()=>permute(B,shuffle(seq(D),sh)));
  check(initialRank<=K,"initial rank");
  for(const S of shams){let b=bank();for(const w of S.rows)append(b,w);check(b.rows.length===initialRank,"sham rank");check(S.rows.reduce((s,w)=>s+dist(w,0n),0)===norm,"dose");for(let i=0;i<initialRank;i++)for(let j=0;j<initialRank;j++)check(dist(B.rows[i],B.rows[j])===dist(S.rows[i],S.rows[j]),"pairwise geometry")}
  let adaptive=copy(B),models=names.map(()=>new Map()),meta=new Map(),phases=[],retention=[],primary={den:0,correct:seq(5).map(()=>0),bad:seq(5).map(()=>0),rank_sum:seq(5).map(()=>0)},ledger=[],peakSupport=names.map(()=>0);
  for(let phase=0;phase<3;phase++){
   let ps=names.map(stats);
   for(let t=0;t<T;t++){
    const w=target(cs[phase][t]),id=phase===0?t:phase===1?16+t:t<8?t:32+t-8,A=data(w,supportL,supportR,N,ev),V=data(w,queryL,queryR,Q,ev);
    for(const q of A)check(!queryL.includes(q.a)&&!queryR.includes(q.b),"support leak");
    for(const q of V)check(!supportL.includes(q.a)&&!supportR.includes(q.b)&&!trainL.includes(q.a)&&!trainR.includes(q.b),"query leak");
    if(phase===0){let bs=[B,...shams];primary.den+=Q;for(let i=0;i<bs.length;i++){let f=reduced(bs[i],A,K);primary.correct[i]+=score(f,V);primary.bad[i]+=f.bad;primary.rank_sum[i]+=f.rank}}
    let task={phase,t,id,rank_before:adaptive.rows.length,arms:[]};
    for(let i=0;i<names.length;i++){
     let m=blank(),qm=blank();
     let f=measure(m,()=>{if(i===0)return full(A,m);if(i===1)return guard(B,A,m,false);if(i===2)return guard(adaptive,A,m,true);let n=i===3?K:N;m.labels+=n;return {data:A.slice(0,n),used:n}});
     check(m.labels===f.used,"label ledger");peakSupport[i]=Math.max(peakSupport[i],f.used);
     let correct=measure(qm,()=>score(f,V)),s=ps[i];s.correct+=correct;s.den+=Q;s.labels+=m.labels;s.bits+=m.bits;s.query_bits+=qm.bits;s.fallback+=+!!f.fallback;s.accepted+=+!!f.accepted;s.false_accept+=+(!!f.accepted&&f.w!==w);s.uncertified_full+=+(("w" in f)&&!f.accepted&&!f.full);s.exact_rules+=+(f.w===w);s.fidelity95+=+(correct>=Math.ceil(.95*Q));
     models[i].set(id,("w" in f)?{w:f.w}:{data:f.data.map(e=>({x:e.x,y:e.y}))});
     task.arms.push({arm:names[i],correct,labels:m.labels,bits:m.bits,query_bits:qm.bits,rank:f.rank??null,fallback:!!f.fallback,accepted:!!f.accepted,false_accept:!!f.accepted&&f.w!==w,exact_rule:f.w===w,uncertified_full:("w" in f)&&!f.accepted&&!f.full,rule_mask:("w" in f)?hex(f.w):null});
    }
    meta.set(id,{queries:V,phase});task.rank_after=adaptive.rows.length;ledger.push(task);
   }
   phases.push({phase,bank_rank:adaptive.rows.length,arms:ps});
   let old=[...meta.entries()].filter(e=>e[1].phase<phase),rr=names.map(arm=>({arm,correct:0,den:0,bits:0}));
   for(let i=0;i<names.length;i++){let m=blank();measure(m,()=>{for(const [id,v] of old){rr[i].correct+=score(models[i].get(id),v.queries);rr[i].den+=Q}});rr[i].bits=m.bits}
   retention.push({phase,unchanged_rules:old.length,arms:rr});
  }
  check(meta.size===40&&models.every(m=>m.size===40),"rule slots");
  rows.push({root,seed,fit,trainFull,trainExact,initialRank,bankRows:B.rows.map(hex),bank_hamming_norm:norm,peakSupport,finalRank:adaptive.rows.length,primary,phases,retention,bytes:[320,320+9*initialRank,320+9*adaptive.rows.length,40*K*9,40*N*9],ledger});
 }
 return {schema:"KCCL-06/development-v1",start,end,checks,rows};
}
if(typeof process!=="undefined")console.log(JSON.stringify(run(Number(process.argv[2]??0),Number(process.argv[3]??64)),null,2));
