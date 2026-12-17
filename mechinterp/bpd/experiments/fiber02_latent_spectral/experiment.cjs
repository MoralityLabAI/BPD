/* FIBER-02: CPU-only source-fit latent spectral action ranking. */
function campaign(mode){
"use strict";
const D=5,N=1<<D,A=10,C=8,R=64,BASE=0x67140200,KS=[1,3,6,12];
const range=n=>Array.from({length:n},(_,i)=>i),sum=a=>a.reduce((x,y)=>x+y,0),dot=(a,b)=>{let s=0;for(let i=0;i<a.length;i++)s+=a[i]*b[i];return s},add=(a,b)=>a.map((v,i)=>v+b[i]),sub=(a,b)=>a.map((v,i)=>v-b[i]),scale=(a,s)=>a.map(v=>v*s),norm=a=>Math.sqrt(dot(a,a)),assert=(p,m)=>{if(!p)throw Error(m)};
function mix(x){x=Math.imul(x^(x>>>16),0x7feb352d);x=Math.imul(x^(x>>>15),0x846ca68b);return (x^(x>>>16))>>>0}
function rng(seed){let x=seed>>>0;assert(x!==0,"zero seed");return n=>{x^=x<<13;x^=x>>>17;x^=x<<5;x>>>=0;return Math.floor(x/4294967296*n)}}
function shuffle(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){let j=r(i+1);[a[i],a[j]]=[a[j],a[i]]}return a}
function pop(x){let n=0;for(;x;x&=x-1)n++;return n}
const chi=(a,x)=>pop(a&x)%2?-1:1,sgn=x=>x<0?-1:1;
const families=["switched_parity","composed_parity","low_order_majority","random_lookup"],ctxMasks=[0,1,2,4];
function basis(n,r){
  const q=range(n).map(i=>range(n).map(j=>+(i===j)));
  // Rational 3-4-5 Givens rotations keep norm and avoid transcendental RNG differences.
  for(let t=0;t<12*n;t++){const i=r(n),j=(i+1+r(n-1))%n,s=r(2)?0.6:-0.6,c=0.8;
    const u=q[i],v=q[j];q[i]=u.map((x,k)=>c*x+s*v[k]);q[j]=v.map((x,k)=>c*x-s*u[k]);}
  return q;
}
function world(i){
 const seed=mix(BASE+i),r=rng(seed),family=families[i%4],q=basis(A,r);
 const masks=(k,low)=>shuffle(range(N).filter(a=>low?pop(a)===1:pop(a)>=2),r).slice(0,k);
 let param,table;
 if(family==="switched_parity"){
   const [a,b]=masks(2,false),m=1<<r(3),s=r(2)?1:-1;param={a,b,m,s};
   table=range(C).map(c=>range(N).map(x=>s*chi(m,c)*chi(chi(m,c)===1?a:b,x)));
 }else if(family==="composed_parity"||family==="low_order_majority"){
   const m=masks(3,family==="low_order_majority"),cm=range(3).map(()=>ctxMasks[r(4)]),s=range(3).map(()=>r(2)?1:-1);param={m,cm,s};
   table=range(C).map(c=>range(N).map(x=>sgn(sum(m.map((a,j)=>s[j]*chi(cm[j],c)*chi(a,x))))));
 }else{param=null;table=range(C).map(()=>range(N).map(()=>r(2)?1:-1))}
 const contexts=shuffle(range(C),r),source=contexts.slice(0,6),held=contexts.slice(6);
 const split=range(C).map(()=>shuffle(range(N),r));
 const nuisance=range(C).map(()=>[r(9)/4-1,r(9)/4-1]);
 const states=range(C).map(c=>range(N).map(x=>{
   let z=Array(A).fill(0);
   for(let j=0;j<D;j++)z=add(z,scale(q[j],chi(1<<j,x)));
   z=add(add(z,scale(q[D],nuisance[c][0])),scale(q[D+1],nuisance[c][1]));return z;
 }));
 return {i,seed,family,param,table,source,held,split,states};
}
function dataset(w,contexts,subset){
 const points=[],edges=[];
 for(const c of contexts){const xs=subset(c),loc=new Map();
   for(const x of xs){loc.set(x,points.length);points.push({c,z:w.states[c][x],y:w.table[c][x]})}
   for(const x of xs)for(let j=0;j<D;j++)if(!(x&(1<<j))&&loc.has(x^(1<<j)))edges.push([loc.get(x),loc.get(x^(1<<j))]);
 }
 return {points,edges};
}
function learnAxes(data){
 const axes=[];
 for(const [i,j] of data.edges){const d=sub(data.points[j].z,data.points[i].z),n=norm(d);assert(Math.abs(n-2)<1e-9,"source dose");const u=scale(d,1/n);
   if(!axes.some(a=>Math.abs(dot(a,u))>1-1e-8))axes.push(u);
 }
 assert(axes.length===D,"factor coverage");
 for(let i=0;i<D;i++)for(let j=0;j<D;j++)assert(Math.abs(dot(axes[i],axes[j])-(i===j?1:0))<1e-8,"orthogonal factors");
 return axes;
}
function rotateAxes(axes,r){
 const b=basis(D,r);return b.map(row=>range(A).map(k=>sum(row.map((v,j)=>v*axes[j][k]))));
}
function makeFeatures(kind,axes){
 if(kind==="raw")return (z,c)=>ctxMasks.flatMap(m=>[1,...z].map(v=>v*chi(m,c)));
 const cm=kind==="pooled"?[0]:range(C); // full context Walsh basis, shared support selected by source CV
 return (z,c)=>{let code=0;for(let i=0;i<D;i++)if(dot(axes[i],z)<0)code|=1<<i;
 return cm.flatMap(m=>range(N).map(a=>chi(m,c)*chi(a,code)));};
}
function path(data,feature,edgeWeight){
 const F=data.points.map(p=>feature(p.z,p.c)),P=F[0].length,n=F.length,e=data.edges.length;
 // Joint state and causal difference objective, each block unit total weight.
 const ws=1/Math.sqrt(n),we=edgeWeight&&e?Math.sqrt(edgeWeight/e):0;
 const y=Float64Array.from([...data.points.map(p=>p.y*ws),...(we?data.edges.map(([i,j])=>(data.points[j].y-data.points[i].y)*we/2):[])]);
 const cols=range(P).map(k=>Float64Array.from([...F.map(f=>f[k]*ws),...(we?data.edges.map(([i,j])=>(F[j][k]-F[i][k])*we/2):[])]));
 const lengths=cols.map(norm),selected=[],out={};let residual=Float64Array.from(y),beta=[];
 function fit(sel){
   const G=sel.map((a,i)=>[...sel.map((b,j)=>dot(cols[a],cols[b])+(i===j?1e-5:0)),dot(cols[a],y)]),L=sel.length;
   for(let i=0;i<L;i++){const pivot=G[i][i];assert(pivot>0,"ridge pivot");for(let k=i;k<=L;k++)G[i][k]/=pivot;for(let j=0;j<L;j++)if(j!==i){const v=G[j][i];for(let k=i;k<=L;k++)G[j][k]-=v*G[i][k];}}
   return G.map(row=>row[L]);
 }
 for(let k=1;k<=Math.max(...KS);k++){
   let best=-1,bscore=-1;
   for(let p=0;p<P;p++)if(!selected.includes(p)&&lengths[p]>1e-12){const s=Math.abs(dot(cols[p],residual))/lengths[p];if(s>bscore+1e-10){best=p;bscore=s}}
   if(best>=0){selected.push(best);beta=fit(selected);residual=Float64Array.from(y,(v,i)=>v-sum(selected.map((p,j)=>cols[p][i]*beta[j])))}
   if(KS.includes(k))out[k]={indices:selected.slice(),beta:beta.slice()};
 }
 return out;
}
function pred(model,f){return sum(model.indices.map((p,j)=>model.beta[j]*f[p]))}
function cases(w,contexts,subset,all){
 const rows=[];
 for(const c of contexts){const xs=subset(c),set=new Set(xs);
   for(const x of xs.slice().sort((a,b)=>a-b)){
     const js=range(D).filter(j=>set.has(x^(1<<j)));if(js.length<2)continue;
     const z=w.states[c][x],candidates=js.map(j=>({j,z:w.states[c][x^(1<<j)],y:w.table[c][x^(1<<j)]}));
     if(all)for(const v of candidates){assert(Math.abs(norm(sub(v.z,z))-2)<1e-9,"eval dose");assert(Math.abs(norm(v.z)-norm(z))<1e-9,"state radius")}
     for(const target of [-1,1])rows.push({c,x,z,pre:w.table[c][x],target,candidates});
   }
 }
 return rows;
}
function bestIndex(values,target){let best=0;for(let j=1;j<values.length;j++)if(target*(values[j]-values[best])>1e-9)best=j;return best}
function evaluate(rows,model,feature,swap){
 let correct=0,recovered=0,corrupted=0,choices="";
 for(const z of rows){const c=swap?swap[z.c]:z.c,vals=z.candidates.map(v=>pred(model,feature(v.z,c))),j=bestIndex(vals,z.target),v=z.candidates[j];const pre=z.pre===z.target,post=v.y===z.target;
   choices+=String(v.j);correct+=+post;recovered+=+(!pre&&post);corrupted+=+(pre&&!post);}
 return {correct,recovered,corrupted,choices};
}
function randomOrOracle(rows,fn){
 let correct=0,recovered=0,corrupted=0,choices="";
 for(const z of rows){const k=fn(z),v=k<0?{j:5,y:z.pre}:z.candidates[k],pre=z.pre===z.target,post=v.y===z.target;choices+=String(v.j);correct+=+post;recovered+=+(!pre&&post);corrupted+=+(pre&&!post);}
 return {correct,recovered,corrupted,choices};
}
const configs=[["edge","joint",1],["joint","joint",0],["pooled","pooled",0],["raw","raw",0],["rotated","joint",1]];
function evaluateWorld(w){
 const tr=c=>w.split[c].slice(0,16),va=c=>w.split[c].slice(16,28),full=c=>w.split[c].slice(0,28);
 const train=dataset(w,w.source,tr),val=cases(w,w.source,va,false),allSource=dataset(w,w.source,full);
 assert(val.length>0,"empty calibration");const dev=cases(w,w.held,()=>range(N),true);
 const axes=learnAxes(train),finalAxes=learnAxes(allSource),rr=rng(mix(w.seed^0x13579bdf));
 // Same rotation coefficients at calibration and final fit; source axes may differ in order/sign.
 const rotationSeed=mix(w.seed^0x2468ace0);
 const valScores={},models={},stats={},features={};
 for(const [name,kind,ew] of configs){
   const av=name==="rotated"?rotateAxes(axes,rng(rotationSeed)):axes,af=name==="rotated"?rotateAxes(finalAxes,rng(rotationSeed)):finalAxes;
   const fv=makeFeatures(kind,av),ff=makeFeatures(kind,af),pv=path(train,fv,ew),pf=path(allSource,ff,ew);
   const scores=KS.map(k=>evaluate(val,pv[k],fv).correct);
   const k=KS[scores.indexOf(Math.max(...scores))];valScores[name]={k,scores};
   models[name]=pf[k];features[name]=ff;stats[name]=evaluate(dev,pf[k],ff);
 }
 const choices=["joint","pooled","raw"],baseline=choices.reduce((a,b)=>Math.max(...valScores[b].scores)>Math.max(...valScores[a].scores)?b:a);
 stats.baseline=stats[baseline];
 const swapped={[w.held[0]]:w.held[1],[w.held[1]]:w.held[0]};
 stats.context_swap=evaluate(dev,models.edge,features.edge,swapped);
 for(let j=0;j<8;j++){const r=rng(mix(w.seed^Math.imul(j+1,0x9e3779b9)));stats["random"+j]=randomOrOracle(dev,z=>r(z.candidates.length));}
 stats.oracle=randomOrOracle(dev,z=>bestIndex(z.candidates.map(v=>v.y),z.target));stats.noop=randomOrOracle(dev,()=>-1);
 for(const [name,s] of Object.entries(stats)){assert(s.correct===dev.length/2+s.recovered-s.corrupted,"accounting");assert(s.correct<=stats.oracle.correct||name==="noop","oracle ceiling");}
 // Final extracted factor fidelity: each state coordinate must have magnitude one.
 let maxAxisError=0;for(const c of w.held)for(const z of w.states[c])for(const a of finalAxes)maxAxisError=Math.max(maxAxisError,Math.abs(Math.abs(dot(a,z))-1));
 assert(maxAxisError<1e-8,"factor fidelity");
 return {id:"fiber02-dev-"+w.i,seed:w.seed,family:w.family,param:w.param,source:w.source,held:w.held,split:w.split,table:w.table.map(t=>t.map(y=>y===1?"1":"0").join("")),source_fit_states:train.points.length,source_fit_edges:train.edges.length,source_final_states:allSource.points.length,source_final_edges:allSource.edges.length,val_n:val.length,valScores,baseline,n:dev.length,maxAxisError,models,stats};
}
function test(){
 let identities=0;
 for(let a=0;a<N;a++)for(let x=0;x<N;x++)for(let j=0;j<D;j++){
   assert((chi(a,x^(1<<j))-chi(a,x))/2===((a&(1<<j))?-chi(a,x):0),"discrete derivative");identities++;
 }
 const w=world(8192),a=evaluateWorld(w),b=evaluateWorld(w);assert(JSON.stringify(a)===JSON.stringify(b),"replay");
 assert(new Set([...w.source,...w.held]).size===C,"context split");
 return {derivative_identities:identities,fixture_replay:true,context_split:true,dose_radius_and_axis:true};
}
 if(mode==="test")return test();if(mode!=="run")throw Error("test or run");
 const tests=test(),roots=range(R).map(i=>evaluateWorld(world(i)));assert(new Set(roots.map(r=>r.seed)).size===R,"seed uniqueness");
 const names=Object.keys(roots[0].stats);
 function summary(rs){return {roots:rs.length,cases:sum(rs.map(r=>r.n)),metrics:Object.fromEntries(names.map(n=>[n,{accuracy:sum(rs.map(r=>r.stats[n].correct/r.n))/rs.length,recovery:2*sum(rs.map(r=>r.stats[n].recovered/r.n))/rs.length,corruption:2*sum(rs.map(r=>r.stats[n].corrupted/r.n))/rs.length}]))}}
 const pilot={schema_version:1,experiment_id:"BPD-FIBER-02",independent_unit:"independently seeded synthetic continuous latent world; two unseen contexts per root",alpha:"0.05",scientific_min_effect:"0.08",target_effect:"0.15",measurement_resolution:"0.01",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:1,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:true,pilot:roots.map(r=>({unit_id:r.id,paired_effect:(r.stats.edge.correct-r.stats.baseline.correct)+"/"+r.n,sham_effects:range(4).map(j=>(r.stats["random"+(2*j)].correct-r.stats["random"+(2*j+1)].correct)+"/"+r.n)}))};
 return {schema:"BPD-FIBER-02/v1",tests,summary:summary(roots),groups:Object.fromEntries(families.map(f=>[f,summary(roots.filter(r=>r.family===f))])),pilot,roots};
}
if(typeof module!=='undefined')module.exports=campaign;
if(typeof require!=='undefined'&&require.main===module){const mode=process.argv[2]==='--test'?'test':process.argv[2]==='--run'?'run':null;if(!mode)throw Error('Use --test or --run');process.stdout.write(JSON.stringify(campaign(mode))+'\n');}
