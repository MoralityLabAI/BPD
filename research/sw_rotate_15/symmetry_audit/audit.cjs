"use strict";
function audit(){
 const T=.75,N=16,sgA=[1,1,-1,-1],sgB=[1,-1,1,-1],eps=[0,1/16,1/8];
 const assert=(x,m)=>{if(!x)throw Error(m)}, close=(a,b)=>Math.abs(a-b)<2e-11;
 function bin(mu){let c=1;return Array.from({length:17},(_,k)=>{let v=c*((1+mu)/2)**k*((1-mu)/2)**(16-k);c=c*(16-k)/(k+1);return v})}
 function model(G,K,e){
  const C=G*K,H=C*4,qs=[],mu=[T*T*(1-2*e)**2,T*(1-2*e)**4],ls=mu.map(u=>[bin(0),bin(u),bin(-u)]);
  for(let g=0;g<G;g++)qs.push({g,c:-1,cells:Array.from({length:K},(_,k)=>g*K+k),sign:sgA.map((s,i)=>s*sgB[i]),type:0});
  for(let c=0;c<C;c++)for(let side=0;side<2;side++)qs.push({g:Math.floor(c/K),c,cells:[c],sign:side?sgB:sgA,type:1});
  for(const q of qs){q.l=ls[q.type];q.set=new Set(q.cells);q.class=Array.from({length:H},(_,h)=>q.set.has(h>>2)?(q.sign[h&3]>0?1:2):0)}
  let p=new Float64Array(H).fill(1/H);
  let work={optimalNodes:0,policyNodes:0,orbitActions:0,fullActions:0,childUpdates:0,oneStepScores:0};
  const total=p=>p.reduce((s,v)=>s+v,0);
  function mass(p,c){let i=4*c;return Math.abs(p[i]+p[i+1]-p[i+2]-p[i+3])+Math.abs(p[i]-p[i+1]+p[i+2]-p[i+3])}
  function term(p){let v=0;for(let c=0;c<C;c++)v=Math.max(v,mass(p,c));return v}
  function child(p,qid,k){work.childUpdates++;let q=qs[qid],v=new Float64Array(H);for(let h=0;h<H;h++)v[h]=p[h]*q.l[q.class[h]][k];return v}
  function directOne(p,q){let a=0;for(let k=0;k<=N;k++)a+=term(child(p,q,k));return a}
  function one(p,qid){
   work.oneStepScores++;let q=qs[qid],b=0,a=0;
   for(let c=0;c<C;c++)if(!q.set.has(c))b=Math.max(b,mass(p,c));
   for(let k=0;k<=N;k++){let v=b*q.l[0][k];
    for(const c of q.cells){let x=0,y=0;for(let h=0;h<4;h++){let z=p[4*c+h]*q.l[q.sign[h]>0?1:2][k];x+=sgA[h]*z;y+=sgB[h]*z}v=Math.max(v,Math.abs(x)+Math.abs(y))}a+=v}
   return a
  }
  function reps(hist){
   const gs=new Set(),cs=new Set();for(const id of hist){let q=qs[id];gs.add(q.g);if(q.c>=0)cs.add(q.c)}
   for(let g=0;g<G;g++)if(!gs.has(g)){gs.add(g);break}
   let out=[];
   for(const g of gs){out.push(g);let untouched=false;
    for(let k=0;k<K;k++){let c=g*K+k;if(cs.has(c))out.push(G+2*c,G+2*c+1);else if(!untouched){out.push(G+2*c);untouched=true}}
   }return out.sort((a,b)=>a-b)
  }
  function orbit(id,hist){
   const gs=new Set(),cs=new Set();for(const h of hist){gs.add(qs[h].g);if(qs[h].c>=0)cs.add(qs[h].c)}
   const q=qs[id];let g=q.g;if(!gs.has(g)){g=Array.from({length:G},(_,i)=>i).find(i=>!gs.has(i));return q.type===0?g:G+2*g*K}
   if(q.type===0||cs.has(q.c))return id;
   let c=Array.from({length:K},(_,i)=>g*K+i).find(i=>!cs.has(i));return G+2*c
  }
  function variance(p,qid,z){let q=qs[qid],a=0,b=0;for(const c of q.cells)for(let h=0;h<4;h++){if(q.sign[h]>0)a+=p[4*c+h];else b+=p[4*c+h]}return mu[q.type]**2*((a+b)/z-((a-b)/z)**2)}
  function choose(p,ids,kind){let best=ids[0],score=-Infinity,z=total(p);for(const id of ids){let x=kind==="V"?variance(p,id,z):one(p,id)/z;if(x>score+1e-12){score=x;best=id}}return best}
  function opt(p,h,hist){
   if(!h)return term(p);work.optimalNodes++;const ids=reps(hist);work.orbitActions+=ids.length;work.fullActions+=qs.length;
   let best=0;for(const id of ids)best=Math.max(best,first(p,h,hist,id));return best
  }
  function first(p,h,hist,id){
   if(h===1)return one(p,id);let a=0;for(let k=0;k<=N;k++)a+=opt(child(p,id,k),h-1,[...hist,id]);return a
  }
  function policy(p,h,hist,kind){
   if(!h)return term(p);work.policyNodes++;let id=choose(p,reps(hist),kind);if(h===1)return one(p,id);
   let a=0;for(let k=0;k<=N;k++)a+=policy(child(p,id,k),h-1,[...hist,id],kind);return a
  }
  function full2(p,id){let a=0;for(let k=0;k<=N;k++){let pp=child(p,id,k),b=0;for(let j=0;j<qs.length;j++)b=Math.max(b,directOne(pp,j));a+=b}return a}
  let checks={oneStep:0,orbit:0,fullHorizon2:0};
  // Explicitly reached states include repeated bridge, repeated cell and both sides.
  const cases=[[],[[0,3]],[[G,12]],[[0,3],[0,14]],[[G,12],[G+1,7]],[[G,12],[G+2,5]],[[G,12],[1,7]],[[0,3],[1,12],[G,5]]];
  for(const c of cases){let pp=p,hist=[];for(const [id,k] of c){pp=child(pp,id,k);hist.push(id)}let z=total(pp);assert(z>0,"positive state");
   for(let id=0;id<qs.length;id++){let a=one(pp,id)/z,b=directOne(pp,id)/z;assert(close(a,b),"one-step direct");checks.oneStep++;
    let rep=orbit(id,hist);assert(reps(hist).includes(rep),"orbit representative");assert(close(a,one(pp,rep)/z),"orbit reward");assert(close(variance(pp,id,z),variance(pp,rep,z)),"orbit variance");checks.orbit++}
  }
  if(G===2&&K===2)for(let id=0;id<qs.length;id++){assert(close(full2(p,id),first(p,2,[],orbit(id,[]))),"full horizon2");checks.fullHorizon2++}
  const rew=x=>.5+T*x/4,rows=[];
  for(let h=1;h<=(G===2&&K===2?4:3);h++){
   let before={...work},f=reps([]).map(q=>[q,first(p,h,[],q)]),o=Math.max(...f.map(x=>x[1])),v=policy(p,h,[],"V"),r=policy(p,h,[],"R"),vq=choose(p,reps([]),"V"),rq=choose(p,reps([]),"R");
   assert(o+2e-11>=Math.max(v,r)&&rew(o)<=.875+2e-11,"value bound");
   if(rows.length)assert(rew(o)+2e-11>=rows.at(-1).optimal,"horizon monotone");
   rows.push({h,optimal:rew(o),V:rew(v),R:rew(r),optimalFirst:f.map(([q,x])=>({q,type:qs[q].type===0?"bridge":"support",value:rew(x)})),Vfirst:vq,Rfirst:rq,VfirstRegret:T*(o-f.find(x=>x[0]===vq)[1])/4,work:Object.fromEntries(Object.keys(work).map(k=>[k,work[k]-before[k]]))});
  }
  return{G,K,epsilon:e,queries:qs.length,hypotheses:H,checks,rows};
 }
 return{experiment:"SW-ROTATE-15-symmetry-audit",scope:"exact finite-domain expected rewards; float64; no empirical roots",theta:T,querySamples:N,results:[[2,2],[4,8],[8,12]].flatMap(([G,K])=>eps.map(e=>model(G,K,e)))};
}
if(require.main===module)process.stdout.write(JSON.stringify(audit(),null,2)+"\n");
module.exports=audit;
