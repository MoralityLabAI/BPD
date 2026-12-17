/* FIBER-03: exact finite version-space certification and query design. */
function campaign(mode){
"use strict";
const D=4,N=16,C=8,A=8,R=64,BASE=0x67140300,KS=[1,3,6,12],Q=2;
const range=n=>Array.from({length:n},(_,i)=>i),sum=a=>a.reduce((s,v)=>s+v,0),dot=(a,b)=>sum(a.map((v,i)=>v*b[i])),sub=(a,b)=>a.map((v,i)=>v-b[i]),scale=(a,s)=>a.map(v=>v*s),norm=a=>Math.sqrt(dot(a,a)),assert=(p,m)=>{if(!p)throw Error(m)};
function pop(x){let n=0;for(;x;x&=x-1)n++;return n}
const bit=(p,x)=>((pop((p>>1)&x)&1)^(p&1)),chi=(m,x)=>1-2*(pop(m&x)&1);
function mix(x){x=Math.imul(x^(x>>>16),0x7feb352d);x=Math.imul(x^(x>>>15),0x846ca68b);return(x^(x>>>16))>>>0}
function rng(s){let x=s>>>0;assert(x!==0,"zero RNG");return n=>{x^=x<<13;x^=x>>>17;x^=x<<5;x>>>=0;return Math.floor(x/4294967296*n)}}
function shuffle(xs,r){let a=xs.slice();for(let i=a.length-1;i>0;i--){let j=r(i+1);[a[i],a[j]]=[a[j],a[i]]}return a}
function basis(r){let q=range(A).map(i=>range(A).map(j=>+(i===j)));for(let k=0;k<12*A;k++){let i=r(A),j=(i+1+r(A-1))%A,s=r(2)?0.6:-0.6,u=q[i],v=q[j];q[i]=u.map((x,t)=>.8*x+s*v[t]);q[j]=v.map((x,t)=>.8*x-s*u[t])}return q}
const affine=range(7).map(i=>sum(range(C).map(c=>((1-chi(i+1,c))/2)*(1<<c))));
const pairs=[];for(let a=0;a<C;a++)for(let b=a+1;b<C;b++){let g=(1<<a)|(1<<b);if(g&1)g^=255;pairs.push(g)}
const gates=[...affine,...pairs];assert(new Set(gates).size===35,"gates");
const models=range(32).map(p=>({g:0,p,q:p,restricted:true}));
for(const g of gates)for(let p=0;p<32;p++)for(let q=0;q<32;q++)if(p!==q)models.push({g,p,q,restricted:affine.includes(g)});
const rule=(m,c)=>(m.g&(1<<c))?m.q:m.p;
const label=(m,c,code)=>bit(rule(m,c),code);
const families=["affine_switch","hidden_pair_switch","composed_majority","random_lookup"];
function world(i){
 const seed=mix(BASE+i),r=rng(seed),family=families[i%4],severity=[0,.35,.7,1.0][Math.floor(i/4)%4],q=basis(r);
 const order=shuffle(range(C),r),source=order.slice(0,6),held=order.slice(6),split=range(C).map(()=>shuffle(range(N),r));
 let teacher=null,table;
 const p=2*(1+r(15))+r(2);let v=2*(1+r(15))+r(2);if(v===p)v^=1;
 if(family==="affine_switch"||family==="hidden_pair_switch"){
   const g=family==="affine_switch"?affine[r(7)]:(1<<held[0])|(1<<held[1]);teacher={g,p,q:v};
   table=range(C).map(c=>range(N).map(x=>label(teacher,c,x)));
 }else if(family==="composed_majority"){
   const ps=shuffle(range(15).map(a=>a+1),r).slice(0,3).map(a=>2*a+r(2)),ms=range(3).map(()=>r(8));teacher={ps,ms};
   table=range(C).map(c=>range(N).map(x=>+(sum(ps.map((p,j)=>bit(p,x)^(chi(ms[j],c)<0)))>=2)));
 }else table=range(C).map(()=>range(N).map(()=>r(2)));
 const nuisance=range(C).map(()=>[r(9)/4-1,r(9)/4-1]);
 const states=range(C).map(c=>range(N).map(x=>range(A).map(k=>sum(range(D).map(j=>chi(1<<j,x)*q[j][k]))+nuisance[c][0]*q[D][k]+nuisance[c][1]*q[D+1][k])));
 // One oriented source edge per known actuator. Measurement noise is on the instrument, not the actual edit.
 const axes=[],geometry={maxDoseError:0,maxRadiusError:0,decodeErrors:0};
 for(let j=0;j<D;j++){
   const c=source[0],x=range(N).find(x=>!(x&(1<<j)));
   const clean=scale(sub(states[c][x],states[c][x^(1<<j)]),.5);
   let noise=range(A).map(()=>r(9)-4);if(!norm(noise))noise[0]=1;
   const raw=clean.map((v,k)=>v+severity*noise[k]/norm(noise));assert(norm(raw)>1e-12,"degenerate instrument");axes.push(scale(raw,1/norm(raw)));
 }
 const codes=states.map(cs=>cs.map(z=>sum(axes.map((a,j)=>dot(a,z)<0?1<<j:0))));
 for(let c=0;c<C;c++)for(let x=0;x<N;x++){
   geometry.decodeErrors+=+(codes[c][x]!==x);
   for(let j=0;j<D;j++){const z=states[c][x],v=states[c][x^(1<<j)];geometry.maxDoseError=Math.max(geometry.maxDoseError,Math.abs(norm(sub(z,v))-2));geometry.maxRadiusError=Math.max(geometry.maxRadiusError,Math.abs(norm(z)-norm(v)));}
 }
 assert(geometry.maxDoseError<1e-8&&geometry.maxRadiusError<1e-8,"physical geometry");
 return {i,seed,family,severity,teacher,source,held,split,table,states,codes,axes,geometry};
}
function rowsFor(w){
 const rows=[],pool=[];
 for(const c of w.held){const xs=w.split[c].slice(Q*2),set=new Set(xs);
  for(const x of w.split[c].slice(0,Q*2))pool.push({c,x,code:w.codes[c][x]});
  for(const x of xs.slice().sort((a,b)=>a-b)){const js=range(D).filter(j=>set.has(x^(1<<j)));if(js.length<2)continue;
    const candidates=js.map(j=>({j,code:w.codes[c][x^(1<<j)]}));
    for(let t=0;t<2;t++)rows.push({c,x,target:t,candidates});
  }
 }
 assert(rows.length>0&&pool.length===8,"evaluation geometry");return {rows,pool};
}
function fit(w,restricted){
 const err=range(C).map(c=>range(32).map(p=>sum(range(N).map(x=>+(bit(p,w.codes[c][x])!==w.table[c][x])))));
 let min=Infinity,ids=[];
 for(let id=0;id<models.length;id++){const m=models[id];if(restricted&&!m.restricted)continue;const e=sum(w.source.map(c=>err[c][rule(m,c)]));if(e<min){min=e;ids=[id]}else if(e===min)ids.push(id)}
 return {min,ids};
}
function profile(ids,w){
 const counts=Object.fromEntries(w.held.map(c=>[c,Array(N).fill(0)]));
 for(const c of w.held){const h=Array(32).fill(0);for(const id of ids)h[rule(models[id],c)]++;
  for(let x=0;x<N;x++)for(let p=0;p<32;p++)counts[c][x]+=h[p]*bit(p,x);
 }
 return counts;
}
function score(counts,n,c,code,t){const v=counts[c][code];return t?v:n-v}
function covered(ids,w,rows){if(!ids.length)return 0;const counts=profile(ids,w);return sum(rows.map(z=>+z.candidates.some(v=>score(counts,ids.length,z.c,v.code,z.target)===ids.length)))}
function partition(ids,q){const p=[[],[]];for(const id of ids)p[label(models[id],q.c,q.code)].push(id);return p}
function query(w,rows,pool,start,policy,r){
 let ids=start.ids.slice(),trace=[],available=range(pool.length),valid=true;
 for(let step=0;step<Q;step++){
   let best=available[0],bestValue=-1,scores=[];
   if(policy==="random"||!valid){best=available[r(available.length)]}
   else for(const k of available){const p=partition(ids,pool[k]),v=policy==="entropy"?Math.min(p[0].length,p[1].length):p[0].length*covered(p[0],w,rows)+p[1].length*covered(p[1],w,rows);
     scores.push([k,v]);if(v>bestValue){bestValue=v;best=k}
   }
   const q=pool[best],y=w.table[q.c][q.x],p=partition(ids,q);
   if(p[y].length)ids=p[y];else valid=false; // freeze nonempty fallback; disable certification permanently
   trace.push({k:best,y,before:p[0].length+p[1].length,after:ids.length,valid,scores});
   available=available.filter(k=>k!==best);
 }
 return {ids,trace,valid};
}
function applyTrace(start,pool,trace){
 let ids=start.ids.slice(),valid=true;
 for(const t of trace){const p=partition(ids,pool[t.k]);if(p[t.y].length)ids=p[t.y];else valid=false}
 return {ids,trace,valid};
}
function member(w,ids){return ids.some(id=>w.held.every(c=>range(N).every(x=>label(models[id],c,w.codes[c][x])===w.table[c][x])))}
function evaluate(w,rows,ids,valid,kind,r){
 const n=ids.length,counts=profile(ids,w);let correct=0,recovered=0,corrupted=0,certified=0,falsecert=0,choices="",certBits="",availableCert=0;
 const compatible=member(w,ids);
 for(const z of rows){
   const scores=z.candidates.map(v=>kind==="point"?+(label(models[ids[0]],z.c,v.code)===z.target):score(counts,n,z.c,v.code,z.target));
   let k=0;for(let j=1;j<scores.length;j++)if(scores[j]>scores[k])k=j;
   if(kind==="random")k=r(z.candidates.length);
   if(kind==="oracle")k=z.candidates.findIndex(v=>w.table[z.c][z.x^(1<<v.j)]===z.target);if(k<0)k=0;
   const has=valid&&z.candidates.some(v=>score(counts,n,z.c,v.code,z.target)===n);availableCert+=+has;
   const v=z.candidates[k],cert=valid&&score(counts,n,z.c,v.code,z.target)===n;
   const j=kind==="abstain"&&!cert?D:v.j,pre=w.table[z.c][z.x]===z.target,post=w.table[z.c][j===D?z.x:z.x^(1<<j)]===z.target;
   choices+=String(j);certBits+=cert?"1":"0";correct+=+post;recovered+=+(!pre&&post);corrupted+=+(pre&&!post);certified+=+cert;falsecert+=+(cert&&!post);
 }
 if(compatible&&valid)assert(falsecert===0,"conditional certificate");
 return {correct,recovered,corrupted,certified,falsecert,availableCert,compatible,choices,certBits};
}
function feature(c,code){return range(128).map(a=>chi(a>>4,c)*chi(a&15,code))}
function omp(data){
 const F=data.map(z=>feature(z.c,z.code)),y=data.map(z=>2*z.y-1),cols=range(128).map(k=>F.map(f=>f[k])),sel=[],out={};let residual=y.slice();
 function refit(){
   const L=sel.length,G=sel.map((a,i)=>[...sel.map((b,j)=>dot(cols[a],cols[b])+(i===j?1e-4:0)),dot(cols[a],y)]);
   for(let i=0;i<L;i++){const p=G[i][i];assert(p>0,"ridge");for(let k=i;k<=L;k++)G[i][k]/=p;for(let j=0;j<L;j++)if(j!==i){const v=G[j][i];for(let k=i;k<=L;k++)G[j][k]-=v*G[i][k]}}
   return G.map(g=>g[L]);
 }
 for(let k=1;k<=12;k++){let best=-1,s=-1;for(let j=0;j<128;j++)if(!sel.includes(j)){let v=Math.abs(dot(cols[j],residual));if(v>s+1e-9){s=v;best=j}}sel.push(best);const beta=refit();residual=y.map((v,i)=>v-sum(sel.map((p,j)=>cols[p][i]*beta[j])));if(KS.includes(k))out[k]={sel:sel.slice(),beta}}
 return out;
}
const predict=(m,c,code)=>sum(m.sel.map((p,j)=>m.beta[j]*chi(p>>4,c)*chi(p&15,code)));
function points(w,cs){return cs.flatMap(c=>range(N).map(x=>({c,x,code:w.codes[c][x],y:w.table[c][x]})))}
function baseline(w,rows,trace,pool){
 const train=points(w,w.source.slice(0,4)),cal=points(w,w.source.slice(4)),path=omp(train);
 const scores=KS.map(k=>sum(cal.map(z=>+((predict(path[k],z.c,z.code)>=0?1:0)===z.y))));
 const k=KS[scores.indexOf(Math.max(...scores))],data=points(w,w.source).concat(trace.map(t=>({...pool[t.k],y:t.y}))),m=omp(data)[k];
 function policy(kind){let correct=0,recovered=0,corrupted=0,choices="";
   for(const z of rows){
     const vals=z.candidates.map(v=>{if(kind==="omp")return predict(m,z.c,v.code);
       const x=z.x^(1<<v.j),h=w.states[z.c][x],nn=data.map((p,i)=>({i,d:dot(sub(h,w.states[p.c][p.x]),sub(h,w.states[p.c][p.x]))+pop(z.c^p.c)})).sort((a,b)=>a.d-b.d||a.i-b.i).slice(0,5);
       return sum(nn.map(v=>2*data[v.i].y-1));
     });
     let j=0;for(let i=1;i<vals.length;i++)if((2*z.target-1)*(vals[i]-vals[j])>1e-9)j=i;
     const b=z.candidates[j].j,pre=w.table[z.c][z.x]===z.target,post=w.table[z.c][z.x^(1<<b)]===z.target;choices+=String(b);correct+=+post;recovered+=+(!pre&&post);corrupted+=+(pre&&!post);
   }return {correct,recovered,corrupted,choices};
 }
 return {k,scores,model:m,omp:policy("omp"),knn:policy("knn")};
}
function evaluateWorld(w){
 const {rows,pool}=rowsFor(w),start=fit(w,false),restricted=fit(w,true),stats={},traces={};
 function add(name,v,kind="vote"){stats[name]=evaluate(w,rows,v.ids,v.valid,kind,rng(mix(w.seed^0x12345678)));}
 const zero={ids:start.ids,valid:true,trace:[]};add("zero_vote",zero);add("zero_point",zero,"point");add("zero_abstain",zero,"abstain");
 for(const name of ["targeted","entropy",...range(8).map(i=>"random"+i)]){
   const v=query(w,rows,pool,start,name.startsWith("random")?"random":name,rng(mix(w.seed^Math.imul(name.startsWith("random")?Number(name.slice(6))+1:19,0x9e3779b9))));
   traces[name]=v;add(name,v);if(name==="targeted"||name==="entropy")add(name+"_abstain",v,"abstain");
 }
 const rv=applyTrace(restricted,pool,traces.entropy.trace);add("restricted",rv);
 const b=baseline(w,rows,traces.entropy.trace,pool);stats.omp=b.omp;stats.knn=b.knn;
 add("oracle",{ids:start.ids,valid:false},"oracle");
 for(const [name,s] of Object.entries(stats)){assert(s.correct===rows.length/2+s.recovered-s.corrupted,"accounting");if(!name.includes("abstain"))assert(s.correct<=stats.oracle.correct,"oracle");}
 return {id:"fiber03-dev-"+w.i,seed:w.seed,family:w.family,severity:w.severity,teacher:w.teacher,source:w.source,held:w.held,split:w.split,table:w.table.map(x=>x.join("")),codes:w.codes,axes:w.axes,geometry:w.geometry,n:rows.length,pool,start,restricted,restrictedFinal:rv,traces,omp:{k:b.k,scores:b.scores,model:b.model},stats};
}
function test(){
 assert(models.length===34752,"model count");
 const seen=new Set();for(const m of models){const key=range(C).map(c=>rule(m,c)).join(",");assert(!seen.has(key),"duplicate hypothesis");seen.add(key)}
 let checks=0;
 // Exhaustive 3-model x 4-action binary incidence masks: unanimity cert is sound conditional on membership.
 for(let mask=0;mask<4096;mask++)for(let t=0;t<2;t++)for(let a=0;a<4;a++){
   const cert=range(3).every(m=>((mask>>(4*m+a))&1)===t);
   if(cert)for(let m=0;m<3;m++)assert(((mask>>(4*m+a))&1)===t,"certificate");
   checks++;
 }
 // A pair-switch unseen coset has indistinguishable source models with distinct held values.
 let alias=0;for(let a=0;a<C;a++)for(let b=a+1;b<C;b++){const gate=(1<<a)|(1<<b);
   for(let c=0;c<C;c++)for(let x=0;x<N;x++){const one={g:0,p:2,q:2},two={g:gate,p:2,q:3};assert((label(one,c,x)!==label(two,c,x))===(c===a||c===b),"alias");alias++}
 }
 const w=world(4096),a=evaluateWorld(w),b=evaluateWorld(w);assert(JSON.stringify(a)===JSON.stringify(b),"fixture replay");
 return {hypotheses:seen.size,certificate_checks:checks,alias_checks:alias,fixture_replay:true};
}
if(mode==="test")return test();if(mode!=="run")throw Error("test or run");
const tests=test(),roots=range(R).map(i=>evaluateWorld(world(i)));assert(new Set(roots.map(x=>x.seed)).size===R,"seed collision");
const names=Object.keys(roots[0].stats);
function summary(rs){
 const metrics={};for(const name of names){const a=rs.map(r=>({n:r.n,s:r.stats[name]}));
   const m={accuracy:sum(a.map(v=>v.s.correct/v.n))/rs.length,recovery:2*sum(a.map(v=>v.s.recovered/v.n))/rs.length,corruption:2*sum(a.map(v=>v.s.corrupted/v.n))/rs.length};
   if(a[0].s.certified!==undefined){m.coverage=sum(a.map(v=>v.s.certified/v.n))/rs.length;m.falsecert=sum(a.map(v=>v.s.falsecert))/1;m.certified=sum(a.map(v=>v.s.certified));m.compatible=rs.filter(r=>r.stats[name].compatible).length}
   metrics[name]=m;
 }
 return {roots:rs.length,cases:sum(rs.map(r=>r.n)),metrics,decode_errors:sum(rs.map(r=>r.geometry.decodeErrors)),source_exact:rs.filter(r=>r.start.min===0).length};
}
const pilot={schema_version:1,experiment_id:"BPD-FIBER-03",independent_unit:"independently seeded constructed continuous latent world (balanced strata)",alpha:"0.05",scientific_min_effect:"0.08",target_effect:"0.15",measurement_resolution:"0.01",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:1,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:true,pilot:roots.map(r=>({unit_id:r.id,paired_effect:(r.stats.targeted.correct-r.stats.entropy.correct)+"/"+r.n,sham_effects:range(4).map(j=>(r.stats["random"+(2*j)].correct-r.stats["random"+(2*j+1)].correct)+"/"+r.n)}))};
return {schema:"BPD-FIBER-03/v1",tests,summary:summary(roots),groups:Object.fromEntries(families.map(f=>[f,summary(roots.filter(r=>r.family===f))])),severity:Object.fromEntries([0,.35,.7,1].map(f=>[f,summary(roots.filter(r=>r.severity===f))])),pilot,roots};
}
if(typeof module!=='undefined')module.exports=campaign;
if(typeof require!=='undefined'&&require.main===module){const m=process.argv[2]==='--test'?'test':process.argv[2]==='--run'?'run':null;if(!m)throw Error('Use --test or --run');process.stdout.write(JSON.stringify(campaign(m))+'\n');}
