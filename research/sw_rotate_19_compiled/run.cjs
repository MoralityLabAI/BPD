"use strict";
function library(){
const assert=(x,m)=>{if(!x)throw Error(m)},mean=x=>x.reduce((a,b)=>a+b,0)/x.length,T=.75,N=16,steps=3,bs=[0,1,2],eps=[0,1/16,1/8],arms=["V","VR","B2","B3","E","VR1","VR2"],sgA=[1,1,-1,-1],sgB=[1,-1,1,-1];
function rng(s){return()=>{s=(s+0x6D2B79F5)|0;let t=Math.imul(s^(s>>>15),1|s);t^=t+Math.imul(t^(t>>>7),61|t);return((t^(t>>>14))>>>0)/4294967296}}
function shuffle(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
const close=(a,b,t=1e-10)=>Math.abs(a-b)<=t;
function bin(m){const p=(1+m)/2,out=[];let c=1;for(let k=0;k<=N;k++){out.push(c*p**k*(1-p)**(N-k));c=c*(N-k)/(k+1)}assert(close(out.reduce((s,x)=>s+x,0),1,1e-12),"binomial");return out}
function entropy(v){let h=0;for(const x of v)if(x>0)h-=x*Math.log(x);return h}
function make(G,K,d,e){
 const cores=[];for(let a=2*G;a<d-2;a++)for(let b=a+1;b<d-2;b++)for(let c=b+1;c<d-2;c++)if(cores.length<K)cores.push([a,b,c]);assert(cores.length===K,"core roster");
 const cells=G*K,H=4*cells,queries=[],mu=[T*T*(1-2*e)**2,T*(1-2*e)**4];
 const qadd=(bits,affected,type,signs)=>{const l=[bin(0),bin(mu[type]),bin(-mu[type])],ent=l.map(entropy);queries.push({bits,affected,type,signs,l,ent})};
 for(let g=0;g<G;g++)qadd([2*g,2*g+1],Array.from({length:K},(_,k)=>g*K+k),0,sgA.map((v,j)=>v*sgB[j]));
 for(let c=0;c<cells;c++){const g=Math.floor(c/K),k=c%K;qadd([...cores[k],2*g],[c],1,sgA);qadd([...cores[k],2*g+1],[c],1,sgB)}
 assert(new Set(queries.map(q=>q.bits.slice().sort((a,b)=>a-b).join(","))).size===queries.length,"unique query roster");
 return{G,K,d,e,cells,H,queries,mu,cores};
}
function prior(m){return new Float64Array(m.H).fill(1/m.H)}
function mass(p,c){const i=4*c;return Math.abs(p[i]+p[i+1]-p[i+2]-p[i+3])+Math.abs(p[i]-p[i+1]+p[i+2]-p[i+3])}
function decision(m,p){let best=-1,c=0;for(let j=0;j<m.cells;j++){const s=mass(p,j);if(s>best+1e-12){best=s;c=j}}const i=4*c;return{cell:c,signs:[p[i]+p[i+1]-p[i+2]-p[i+3]<-1e-12?-1:1,p[i]-p[i+1]+p[i+2]-p[i+3]<-1e-12?-1:1],value:.5+T*best/4}}
function update(m,p,qid,count,work){const q=m.queries[qid],v=new Float64Array(m.H);for(let i=0;i<m.H;i++)v[i]=p[i]*q.l[0][count];for(const c of q.affected)for(let h=0;h<4;h++)v[4*c+h]=p[4*c+h]*q.l[q.signs[h]>0?1:2][count];const z=v.reduce((a,b)=>a+b,0);assert(z>0&&Number.isFinite(z),"normalizer");for(let i=0;i<v.length;i++)v[i]/=z;assert(close(v.reduce((a,b)=>a+b,0),1,1e-12),"posterior normalization");if(work){work.updateHypotheses+=m.H;work.updateAffected+=4*q.affected.length}return{p:v,z}}
function work(){return{queryVisits:0,outcomeTerms:0,affectedHypotheses:0,unaffectedCellTests:0,updateHypotheses:0,updateAffected:0,simulatedOutcomes:0,cdfTerms:0,hypothesisDrawTerms:0,rolloutBranches:0,terminalCellTests:0}}
function scores(m,p,mode,w){const values=[],cm=Array.from({length:m.cells},(_,c)=>mass(p,c));for(const q of m.queries){
 w.queryVisits++;let plus=0,minus=0;
 for(const c of q.affected)for(let h=0;h<4;h++){if(q.signs[h]>0)plus+=p[4*c+h];else minus+=p[4*c+h];w.affectedHypotheses++}
 const other=Math.max(0,1-plus-minus);
 if(mode==="V"){const u=m.mu[q.type];values.push(u*u*(plus+minus-(plus-minus)**2));continue}
 if(mode==="I"){let H=0;for(let k=0;k<=N;k++){const z=other*q.l[0][k]+plus*q.l[1][k]+minus*q.l[2][k];if(z>0)H-=z*Math.log(z);w.outcomeTerms++}values.push(H-other*q.ent[0]-plus*q.ent[1]-minus*q.ent[2]);continue}
 assert(mode==="R","mode");let base=0;for(let c=0;c<m.cells;c++){w.unaffectedCellTests++;if(!q.affected.includes(c))base=Math.max(base,cm[c])}let total=0;
 for(let k=0;k<=N;k++){let best=base*q.l[0][k];for(const c of q.affected){let a=0,b=0;for(let h=0;h<4;h++){const z=p[4*c+h]*q.l[q.signs[h]>0?1:2][k];a+=sgA[h]*z;b+=sgB[h]*z;w.affectedHypotheses++}best=Math.max(best,Math.abs(a)+Math.abs(b))}total+=best;w.outcomeTerms++}
 values.push(.5+T*total/4);
 }return values}
function pick(v,order){let i=order[0];for(const j of order)if(v[j]>v[i]+1e-12)i=j;return i}
function world(m,seed,cell,signs,e,r){const batches=[],A=m.queries[m.G+2*cell].bits,B=m.queries[m.G+2*cell+1].bits;
 const parity=(row,bits)=>bits.reduce((z,i)=>z^row[i],0);
 for(let t=0;t<steps;t++){const batch=[];for(let n=0;n<N;n++){const row=Array.from({length:m.d},()=>r()<.5?0:1);
 const a=r()<(1+T*signs[0])/2?0:1,b=r()<(1+T*signs[1])/2?0:1;
 if(parity(row,A)!==a)row[A[3]]^=1;if(parity(row,B)!==b)row[B[3]]^=1;
 assert(parity(row,A)===a&&parity(row,B)===b,"clean parity generation");
 for(let i=0;i<m.d;i++)if(r()<e)row[i]^=1;batch.push(row)}
 batches.push(batch)}
 const count=(t,q)=>{const bits=q<0?[m.d-2,m.d-1]:m.queries[q].bits;let z=0;for(const row of batches[t])z+=1-parity(row,bits);return z};
 const independent=(t,q)=>{const bits=q<0?[m.d-2,m.d-1]:m.queries[q].bits;let z=0;for(const row of batches[t]){let v=1;for(const i of bits)v*=row[i]?-1:1;if(v===1)z++}return z};
 return {count,independent};
}

function variance(m,p,w){
 const v=new Float64Array(m.queries.length),gMass=new Float64Array(m.G),gSign=new Float64Array(m.G),a=m.mu[0]**2,b=m.mu[1]**2;
 for(let c=0;c<m.cells;c++){const i=4*c,x=p[i],y=p[i+1],z=p[i+2],u=p[i+3],s=x+y+z+u,sa=x+y-z-u,sb=x-y+z-u,g=Math.floor(c/m.K);
  gMass[g]+=s;gSign[g]+=x-y-z+u;v[m.G+2*c]=b*(s-sa*sa);v[m.G+2*c+1]=b*(s-sb*sb);}
 for(let g=0;g<m.G;g++)v[g]=a*(gMass[g]-gSign[g]*gSign[g]);
 w.queryVisits+=m.queries.length;w.affectedHypotheses+=12*m.cells;return v;
}

const range=n=>Array.from({length:n},(_,i)=>i),M=17,max=a=>Math.max(...a),mask=a=>{const m=max(a);return a.reduce((s,x,i)=>s|(x>=m-1e-12?1<<i:0),0)>>>0},choose=x=>31-Math.clz32(x&-x);
const configs=[["U22H3",2,2,3,false],["U23H3",2,3,3,false],["U32H3",3,2,3,false],["U22H4",2,2,4,false],["N23H3",2,3,3,true]];
function comb(n,k){if(n<k)return 0;let x=1;for(let j=1;j<=k;j++)x=x*(n-j+1)/j;return Math.round(x)}
function bigcomb(n,k){let x=1n;for(let j=1;j<=k;j++)x=x*BigInt(n-j+1)/BigInt(j);return x}
function fact(n){let x=1n;for(let i=2;i<=n;i++)x*=BigInt(i);return x}
function groupOrder(G,K,non){return non?8n**BigInt(G):fact(G)*(fact(K)*8n)**BigInt(G)}
function utility(p){let z=0;for(let i=0;i<p.length/4;i++)z=Math.max(z,mass(p,i));return .5+T*z/4}
function model(cfg){const [name,G,K,h,non]=cfg,m=make(G,K,Math.max(12,2*G+8),1/16),Q=m.queries.length,A=Q*M;let weights=range(m.cells).map(i=>non?i+1:1),den=weights.reduce((a,b)=>a+b,0);
 m.p=Float64Array.from(range(m.H),j=>weights[j>>2]/(4*den));m.Q=Q;m.A=A;m.order=range(Q);m.h=h;m.name=name;
 m.L=m.queries.map(q=>range(M).map(k=>Float64Array.from(range(m.H),i=>q.l[q.affected.includes(i>>2)?q.signs[i&3]>0?1:2:0][k])));
 return m}
function generators(m,non){
 const {G,K,Q,A}=m,out=[];
 function add(gm,cm,side,fa,fb){let qm=[],flip=[],hm=[];
  for(let g=0;g<G;g++){const ng=gm[g];qm[g]=ng;flip[g]=fa[g]^fb[g];
   for(let k=0;k<K;k++){const c=g*K+k,nc=ng*K+cm[g][k];for(let s=0;s<2;s++){const q=G+2*c+s;qm[q]=G+2*nc+(s^side[g]);flip[q]=s===0?fa[g]:fb[g]}
    for(let t=0;t<4;t++){let a=(t>>1)^fa[g],b=(t&1)^fb[g];if(side[g])[a,b]=[b,a];hm[4*c+t]=4*nc+2*a+b}
   }}
  assert(new Set(qm).size===Q&&new Set(hm).size===m.H,"generator");
  out.push({qm,hm,flip,codes:Int16Array.from(range(A),x=>qm[Math.floor(x/M)]*M+(flip[Math.floor(x/M)]?16-x%M:x%M))});
 }
 function gen(fn){let g=range(G),c=range(G).map(()=>range(K)),s=new Array(G).fill(0),a=s.slice(),b=s.slice();fn(g,c,s,a,b);add(g,c,s,a,b)}
 if(!non){for(let i=0;i<G-1;i++)gen(g=>{[g[i],g[i+1]]=[g[i+1],g[i]]});for(let i=0;i<G;i++)for(let j=0;j<K-1;j++)gen((g,c)=>{[c[i][j],c[i][j+1]]=[c[i][j+1],c[i][j]]})}
 for(let i=0;i<G;i++){gen((g,c,s)=>s[i]=1);gen((g,c,s,a)=>a[i]=1);gen((g,c,s,a,b)=>b[i]=1)}
 return out;
}
function indexing(m){const {A,h}=m,offset=range(h+1).map(d=>d===0?0:comb(A+d-1,d-1)),total=offset[h];assert(total<=1000000,"history cap");
 const rank=z=>{let s=offset[z.length];for(let i=0;i<z.length;i++)s+=comb(z[i]+i,i+1);return s};
 const flat=new Int16Array(total*(h-1)).fill(-1);
 function emit(z,d){if(z.length===d){const i=rank(z);for(let j=0;j<d;j++)flat[i*(h-1)+j]=z[j];return}for(let a=z.length?z[z.length-1]:0;a<A;a++)emit(z.concat(a),d)}
 for(let d=0;d<h;d++)emit([],d);
 const history=i=>{const a=[];for(let j=0;j<h-1;j++){const x=flat[i*(h-1)+j];if(x<0)break;a.push(x)}return a};
 for(let i=0;i<total;i++)assert(rank(history(i))===i,"rank inverse");
 return{total,offset,rank,history}}
function post(m,h){let p=m.p;for(const x of h)p=update(m,p,Math.floor(x/M),x%M).p;return p}
function append(h,x){return h.concat(x).sort((a,b)=>a-b)}
function actionMask(v,g){let x=0;for(let q=0;q<g.qm.length;q++)if(v&(1<<q))x|=1<<g.qm[q];return x>>>0}
function orbit(ix,gens){const {total,rank,history}=ix,rep=new Int32Array(total).fill(-1),parent=new Int32Array(total),edge=new Uint8Array(total),queue=new Int32Array(total),reps=[];let end=0,visits=0;
 for(let i=0;i<total;i++)if(rep[i]<0){rep[i]=i;parent[i]=-1;reps.push(i);let j=end;queue[end++]=i;while(j<end){const a=queue[j++],h=history(a);for(let g=0;g<gens.length;g++){const b=rank(h.map(x=>gens[g].codes[x]).sort((a,b)=>a-b));visits++;if(rep[b]<0){rep[b]=i;parent[b]=a;edge[b]=g;queue[end++]=b}else assert(rep[b]===i,"overlap")}}}
 assert(end===total&&rep.every((r,i)=>r>=0&&r<=i),"orbit coverage");return{rep,parent,edge,queue,reps,visits}}
function R(m,p,w){return scores(m,p,"R",w||work())}
function V(m,p,ord=m.order){return pick(variance(m,p,work()),ord)}
function cand(m,p){const v=variance(m,p,work());return [...new Set([pick(v,m.order),pick(v,m.order.slice(0,m.G)),pick(v,m.order.slice(m.G)),pick(R(m,p),m.order)])]}
function directTwo(m,p,qs=m.order,w=null){let out=[];for(const q of qs){let val=0;for(let k=0;k<M;k++){const u=update(m,p,q,k);val+=u.z*max(R(m,u.p,w))}out.push(val)}return out}
function sparseTwo(m,h,p,ix){let vals=[],cache=new Map(),hits=0,misses=0;for(const q of m.order){let sum=0;for(let k=0;k<M;k++){const hist=append(h,q*M+k),key=hist.join(",");let v=cache.get(key);const u=update(m,p,q,k);if(v===undefined){v=max(R(m,post(m,hist)));cache.set(key,v);misses++}else hits++;sum+=u.z*v}vals.push(sum)}return{q:choose(mask(vals)),vals,hits,misses}}
function bounded(m,p){const c=cand(m,p),v=directTwo(m,p,c);return{q:c[choose(mask(v))],value:max(v),c}}
function compile(cfg){
 const m=model(cfg),ix=indexing(m),gens=generators(m,cfg[4]),or=orbit(ix,gens),values=new Float64Array(ix.total),masks=new Uint32Array(ix.total),dense=new Uint8Array(ix.total),cost={terminalTerms:0,intermediateTerms:0,states:or.reps.length};
 const byDepth=range(m.h).map(d=>or.reps.filter(i=>ix.history(i).length===d).length);assert(byDepth[m.h-1]*m.A<=50000000,"terminal cap");
 function qvalues(h,p){if(h.length===m.h-1)return R(m,p);let v=[];for(let q=0;q<m.Q;q++){let sum=0;for(let k=0;k<M;k++){const u=update(m,p,q,k);sum+=u.z*values[or.rep[ix.rank(append(h,q*M+k))]]}v.push(sum)}return v}
 for(let j=or.reps.length-1;j>=0;j--){const i=or.reps[j],h=ix.history(i),p=post(m,h),v=qvalues(h,p);values[i]=max(v);masks[i]=mask(v);if(h.length===m.h-1)cost.terminalTerms+=m.A;else cost.intermediateTerms+=m.A}
 for(const i of or.queue){if(or.parent[i]>=0)masks[i]=actionMask(masks[or.parent[i]],gens[or.edge[i]]);dense[i]=choose(masks[i]);assert(dense[i]<m.Q,"action")}
 const packed=new Map(or.reps.map(i=>[i,masks[i]]));
 function packedLookup(h){const start=ix.rank(h),seen=new Map([[start,m.order]]),queue=[start];let best=start,edges=0;
  for(let j=0;j<queue.length;j++){const x=queue[j],z=ix.history(x),map=seen.get(x);for(const g of gens){const y=ix.rank(z.map(a=>g.codes[a]).sort((a,b)=>a-b));edges++;if(!seen.has(y)){seen.set(y,map.map(q=>g.qm[q]));queue.push(y);best=Math.min(best,y)}}}
  const b=packed.get(best),map=seen.get(best);assert(b!==undefined,"packed entry");for(let q=0;q<m.Q;q++)if(b&(1<<map[q]))return{q,states:queue.length,edges};throw Error("mask")
 }
 return{m,ix,gens,or,values,masks,dense,packed,packedLookup,qvalues,cost,byDepth}
}
function evaluate(c,arm,p=c.m.p,h=[]){const {m,ix,dense}=c,left=m.h-h.length;if(!left)return utility(p);let q;
 if(arm==="T")q=dense[ix.rank(h)];else if(arm==="VR"&&left===1)q=choose(mask(R(m,p)));else if(arm==="B")q=left===1?choose(mask(R(m,p))):left===2?(()=>{const a=cand(m,p),v=c.qvalues(h,p);return a[choose(mask(a.map(x=>v[x])))]})():bounded(m,p).q;else q=V(m,p);
 let z=0;for(let k=0;k<M;k++){const u=update(m,p,q,k);z+=u.z*evaluate(c,arm,u.p,append(h,q*M+k))}return z
}
function sample(m,r){let u=r(),s=0;for(let i=0;i<m.H;i++){s+=m.p[i];if(u<s||i===m.H-1)return i}}
function family(c,seed,depth){const {m}=c,r=rng(seed),x=sample(m,r),cell=x>>2,signs=[sgA[x&3],sgB[x&3]],env=world(m,seed,cell,signs,m.e,r);let p=m.p,h=[],trace=[];for(let t=0;t<depth;t++){let q=V(m,p),k=env.count(t,q);assert(k===env.independent(t,q),"physical count");h=append(h,q*M+k);p=update(m,p,q,k).p;trace.push([q,k])}return{seed,h,p,trace}}
function audit(c){const {m,ix,gens,or,values,masks,dense}=c;let likelihood=0,prior=0,utilityChecks=0,maskChecks=0,qChecks=0,packedChecks=0,maxError=0,maxRegret=0;
 for(const g of gens){for(let i=0;i<m.H;i++){assert(close(m.p[i],m.p[g.hm[i]],1e-14),"prior stabilizer");prior++}for(let q=0;q<m.Q;q++)for(let k=0;k<M;k++)for(let i=0;i<m.H;i++){assert(close(m.L[q][k][i],m.L[g.qm[q]][g.flip[q]?16-k:k][g.hm[i]],1e-14),"likelihood");likelihood++}}
 for(let d=0;d<m.h;d++){const rr=rng(190001+d),lo=ix.offset[d],hi=ix.offset[d+1];for(let j=0;j<8;j++){const i=lo+Math.floor(rr()*(hi-lo)),h=ix.history(i),p=post(m,h),v=c.qvalues(h,p);let err=Math.abs(max(v)-values[or.rep[i]]);maxError=Math.max(maxError,err);const regret=max(v)-v[dense[i]];maxRegret=Math.max(maxRegret,regret);assert(err<1e-10&&regret<1e-10,"value/action");if(mask(v)===masks[i])maskChecks++;assert(c.packedLookup(h).q===dense[i],"packed lookup");packedChecks++;
  for(const g of gens){const pp=new Float64Array(m.H);for(let x=0;x<m.H;x++)pp[g.hm[x]]=p[x];assert(close(utility(p),utility(pp),1e-12),"utility");utilityChecks++}
  if(d===m.h-1){for(let q=0;q<m.Q;q++){let s=0;for(let k=0;k<M;k++){const u=update(m,p,q,k);s+=u.z*utility(u.p)}assert(close(s,v[q],1e-10),"h1");qChecks++}}
  if(d===m.h-2){const a=directTwo(m,p);for(let q=0;q<m.Q;q++){assert(close(a[q],v[q],1e-10),"h2");qChecks++}}
 }}
 if(m.name==="U22H3")assert(close(values[0],.6899921719651075,1e-10),"SW18 prior");
 return{likelihood,prior,utilityChecks,maskChecks,qChecks,packedChecks,maxError,maxRegret}}
function time(c){const {m,ix}=c,rows=range(64).map(i=>family(c,193001+i,m.h-2)),out={},actions=[];
 const methods=[["dense",256,64,x=>c.dense[ix.rank(x.h)]],["packed",2,64,x=>c.packedLookup(x.h).q],["V",32,64,x=>V(m,x.p)],["sparse",1,8,x=>sparseTwo(m,x.h,x.p,ix).q],["bounded",1,8,x=>bounded(m,x.p).q]];
 for(const [name,reps,n,fn] of methods){const times=[],checksums=[];for(let b=0;b<3;b++){let sum=0;const t=Date.now();for(let i=0;i<reps;i++)for(let j=0;j<n;j++)sum+=fn(rows[j]);times.push(Date.now()-t);checksums.push(sum)}assert(checksums.every(x=>x===checksums[0]),"timing checksum");const median=times.slice().sort((a,b)=>a-b)[1];out[name]={timesMs:times,queries:reps*n,medianMs:median,queriesPerSecond:median?reps*n*1000/median:null,checksum:checksums[0]}}
 for(const x of rows.slice(0,8)){const q=c.dense[ix.rank(x.h)],a=sparseTwo(m,x.h,x.p,ix),b=bounded(m,x.p),p=c.packedLookup(x.h);assert(a.q===q&&p.q===q,"online exact parity");actions.push({seed:x.seed,h:x.h,teacher:q,sparse:a.q,bounded:b.q,regret:max(a.vals)-a.vals[b.q],packedStates:p.states,packedEdges:p.edges,sparseHits:a.hits,sparseMisses:a.misses})}
 return{out,actions}
}
function projections(){return [[4,8],[8,12]].flatMap(([G,K])=>[3,4,6].map(h=>{const Q=G+2*G*K,A=17*Q,n=bigcomb(A+h-1,h-1),g=groupOrder(G,K,false);return{G,K,h,Q,histories:String(n),denseBytes:String(n*BigInt(Q<=256?1:2)),uniformGroupOrder:String(g),uniformOrbitLowerBound:String((n+g-1n)/g),nonuniformGroupOrder:String(groupOrder(G,K,true)),nonuniformOrbitLowerBound:String((n+groupOrder(G,K,true)-1n)/groupOrder(G,K,true)),status:n>1000000n?"SKIP_HISTORY_CAP":"PROJECTION_ONLY"}}))}
function dev(c,co){const {m,ix}=c,start=co==="dev"?191001:192001;return range(64).map(i=>{const x=family(c,start+i,1),v=c.qvalues(x.h,x.p),a=cand(m,x.p),q=V(m,x.p),tail=(ord,hybrid)=>{const q=V(m,x.p,ord);let z=0;for(let k=0;k<M;k++){const u=update(m,x.p,q,k);z+=u.z*(hybrid?max(R(m,u.p)):(()=>{let s=0;for(let k2=0;k2<M;k2++){const u2=update(m,u.p,V(m,u.p,ord),k2);s+=u2.z*utility(u2.p)}return s})())}return z};
 return{seed:x.seed,trace:x.trace,p:Array.from(x.p),values:{T:max(v),B:max(a.map(q=>v[q])),VR:tail(m.order,true),V:tail(m.order,false),VR1:tail(shuffle(m.order,rng(x.seed+1000000)),true),VR2:tail(shuffle(m.order,rng(x.seed+2000000)),true)},qValues:v,candidates:a,teacher:c.dense[ix.rank(x.h)]}})}
function aggregate(d,c){const avg=(rows,a,b)=>mean(rows.map(x=>x.values[a]-x.values[b])),cs=[["T","VR"],["B","VR"],["T","B"],["VR","V"]],summ=rows=>({means:Object.fromEntries(Object.keys(rows[0].values).map(k=>[k,mean(rows.map(x=>x.values[k]))])),contrasts:Object.fromEntries(cs.map(([a,b])=>{let z=rows.map(x=>x.values[a]-x.values[b]);return[a+"-"+b,{mean:mean(z),min:Math.min(...z),max:Math.max(...z),wins:z.filter(x=>x>1e-12).length,ties:z.filter(x=>Math.abs(x)<=1e-12).length,losses:z.filter(x=>x< -1e-12).length}]}))});
 const sham=x=>["VR1","VR2"].map(a=>x.values[a]-x.values.VR),ext=Math.max(...c.flatMap(x=>sham(x).map(Math.abs))),den=1e9,frac=x=>Math.round(x*den)+"/"+den;
 return{summary:{dev:summ(d),cal:summ(c),external:ext},pilot:{schema_version:1,experiment_id:"SW-ROTATE-19-compiled",independent_unit:"procedural common first-observation family; independence unaudited",alpha:"0.05",scientific_min_effect:"0.08",target_effect:"0.15",measurement_resolution:"1/1000000000",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:4,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:false,external_sham_floor:Math.ceil(ext*den)+"/"+den,external_sham_source:"64 separate calibration families; conditional VR tie-order maximum, independence unaudited",pilot:d.map(x=>({unit_id:String(x.seed),paired_effect:frac(x.values.T-x.values.VR),sham_effects:sham(x).map(frac)}))}}
}
function run(name,timing=true){const cfg=configs.find(x=>x[0]===name);assert(cfg,"config");let t=Date.now();const c=compile(cfg),compileMs=Date.now()-t;const {m,ix,or}=c,checks=audit(c),policies={O:c.values[0]};for(const a of (m.h===3?["T","V","VR","B"]:["T","V","VR"]))policies[a]=evaluate(c,a);assert(close(policies.O,policies.T,1e-10),"T optimal");const result={name,G:m.G,K:m.K,h:m.h,Q:m.Q,H:m.H,prior:Array.from(m.p),histories:ix.total,groupOrder:String(groupOrder(m.G,m.K,cfg[4])),byDepth:c.byDepth,orbits:or.reps.length,orbitEdges:or.visits,denseBytes:ix.total,packedBytes:8*or.reps.length,cost:c.cost,checks,policies,projections:projections(),dense:Array.from(c.dense).map(q=>q.toString(16).padStart(2,"0")).join(""),packed:or.reps.map(i=>[i,c.masks[i]])};
 if(name==="U23H3"){result.dev=dev(c,"dev");result.cal=dev(c,"cal");Object.assign(result,aggregate(result.dev,result.cal))}
 return {result,timing:timing?{compileMs,...time(c)}:null}
}
return{run,configs};

}
if(require.main===module){const a=library().run(process.argv[2],!process.argv.includes("--deterministic"));process.stdout.write(JSON.stringify(a)+"\n");}
module.exports=library;
