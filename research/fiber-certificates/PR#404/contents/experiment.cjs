/* BPD-FIBER-04: finite model adequacy, coordinate uncertainty, independent root risk gate. */
function campaign(mode){
"use strict";
const D=3,N=8,C=8,A=7,KS=[1,3,6,12],FAMILIES=["affine_switch","composed_majority","hidden_pair_switch","source_consistent_outlier","random_lookup"],SEV=[0,.45,.9,1.2],BASE=0x67140400;
const seq=n=>Array.from({length:n},(_,i)=>i),sum=x=>x.reduce((a,b)=>a+b,0),dot=(a,b)=>sum(a.map((v,i)=>v*b[i])),sub=(a,b)=>a.map((v,i)=>v-b[i]),scale=(a,s)=>a.map(v=>v*s),norm=a=>Math.sqrt(dot(a,a)),check=(p,m)=>{if(!p)throw Error(m)};
function pop(x){let n=0;for(;x;x&=x-1)n++;return n}
const chi=(m,x)=>1-2*(pop(m&x)&1),b=(p,x)=>(pop((p>>1)&x)&1)^(p&1);
function mix(x){x=Math.imul(x^(x>>>16),0x7feb352d);x=Math.imul(x^(x>>>15),0x846ca68b);return(x^(x>>>16))>>>0}
function rng(s){let x=s>>>0;check(x!==0,"zero seed");return n=>{x^=x<<13;x^=x>>>17;x^=x<<5;x>>>=0;return Math.floor(x/4294967296*n)}}
function shuffle(x,r){let a=x.slice();for(let i=a.length-1;i>0;i--){let j=r(i+1);[a[i],a[j]]=[a[j],a[i]]}return a}
const signed=seq(16).map(p=>sum(seq(N).map(x=>b(p,x)<<x)));
const affine=seq(7).map(i=>sum(seq(C).map(c=>+(chi(i+1,c)<0)<<c)));
const pair=[];for(let a=0;a<C;a++)for(let z=a+1;z<C;z++){let g=(1<<a)|(1<<z);pair.push(g&1?g^255:g)}
const context=[0,1,2,4],gateRows=(g,p,q)=>seq(C).map(c=>signed[g&(1<<c)?q:p]);
function majorityRows(ms,cm,s){return seq(C).map(c=>{const u=ms.map((m,j)=>signed[2*m+(s[j]^+(chi(cm[j],c)<0))]);return(u[0]&u[1])|(u[0]&u[2])|(u[1]&u[2])})}
const dict=[],keyset=new Set();
function insert(a){const k=String.fromCharCode(...a);if(!keyset.has(k)){keyset.add(k);dict.push(a)}}
for(let p=0;p<16;p++)insert(gateRows(0,p,p));
for(const g of [...affine,...pair])for(let p=0;p<16;p++)for(let q=0;q<16;q++)if(p!==q)insert(gateRows(g,p,q));
const narrowN=dict.length;
for(let a=1;a<N;a++)for(let z=a+1;z<N;z++)for(let c=z+1;c<N;c++)for(let i=0;i<8;i++)for(let j=0;j<8;j++)for(let k=0;k<8;k++){
 insert(majorityRows([a,z,c],[context[i>>1],context[j>>1],context[k>>1]],[i&1,j&1,k&1]));
}
const physical=(mask,codes)=>sum(codes.map((z,x)=>((mask>>z)&1)<<x));
function basis(r){let q=seq(A).map(i=>seq(A).map(j=>+(i===j)));for(let t=0;t<12*A;t++){const i=r(A),j=(i+1+r(A-1))%A,s=r(2)?.6:-.6,u=q[i],v=q[j];q[i]=u.map((x,k)=>.8*x+s*v[k]);q[j]=v.map((x,k)=>.8*x-s*u[k])}return q}
function makeWorld(i,cal){
 const seed=mix(BASE+i+(cal?0x10000:0)),r=rng(seed);
 const family=cal?FAMILIES[r(5)]:FAMILIES[i%5],severity=cal?SEV[r(4)]:SEV[Math.floor(i/5)%4];
 const order=shuffle(seq(C),r),source=order.slice(0,4),qual=order.slice(4,6),held=order.slice(6);
 const p=2*(1+r(7))+r(2);let z=2*(1+r(7))+r(2);if(z===p)z^=1;
 let table,teacher;
 if(family==="affine_switch"||family==="hidden_pair_switch"){const g=family==="affine_switch"?affine[r(7)]:(1<<held[0])|(1<<held[1]);teacher={g,p,q:z};table=gateRows(g,p,z)}
 else if(family==="composed_majority"){const ms=shuffle(seq(7).map(x=>x+1),r).slice(0,3),cm=seq(3).map(()=>context[r(4)]),s=seq(3).map(()=>r(2));teacher={ms,cm,s};table=majorityRows(ms,cm,s)}
 else if(family==="source_consistent_outlier"){table=gateRows(0,p,p);const flips=held.map(c=>({c,x:r(N)}));for(const f of flips)table[f.c]^=1<<f.x;teacher={p,flips}}
 else{teacher=null;table=seq(C).map(()=>r(256))}
 const q=basis(r),nuisance=seq(C).map(()=>[r(9)/4-1,r(9)/4-1]);
 const states=seq(C).map(c=>seq(N).map(x=>seq(A).map(k=>sum(seq(D).map(j=>chi(1<<j,x)*q[j][k]))+nuisance[c][0]*q[D][k]+nuisance[c][1]*q[D+1][k])));
 // two independently corrupted source displacement measurements per oriented actuator
 const measures=seq(D).map(j=>seq(2).map(t=>{
   const c=source[t],x=0,clean=scale(sub(states[c][x],states[c][x^(1<<j)]),.5);
   let noise=seq(A).map(()=>r(9)-4);if(!norm(noise))noise[0]=1;
   const v=clean.map((u,k)=>u+severity*noise[k]/norm(noise));check(norm(v)>1e-12,"degenerate instrument");return scale(v,1/norm(v));
 }));
 const point=measures.map(([a,b])=>{const v=a.map((x,i)=>x+b[i]);check(norm(v)>1e-12,"degenerate mean");return scale(v,1/norm(v))});
 const encode=axes=>states.map(cs=>cs.map(v=>sum(axes.map((a,j)=>dot(a,v)<0?1<<j:0))));
 const pointCodes=encode(point),maps=[pointCodes],seen=new Set([JSON.stringify(pointCodes)]);
 for(let m=0;m<8;m++){const code=encode(measures.map((v,j)=>v[(m>>j)&1])),k=JSON.stringify(code);if(!seen.has(k)){seen.add(k);maps.push(code)}}
 let dose=0,radius=0;
 for(let c=0;c<C;c++)for(let x=0;x<N;x++)for(let j=0;j<D;j++){const a=states[c][x],b=states[c][x^(1<<j)];dose=Math.max(dose,Math.abs(norm(sub(a,b))-2));radius=Math.max(radius,Math.abs(norm(a)-norm(b)))}
 check(dose<1e-8&&radius<1e-8,"geometry");
 return {id:(cal?"fiber04-cal-":"fiber04-dev-")+i,seed,family,severity,source,qual,held,table,teacher,states,pointCodes,maps,geometry:{dose,radius,pointErrors:sum(pointCodes.map(v=>v.filter((x,i)=>x!==i).length)),bestMapErrors:Math.min(...maps.map(m=>sum(m.map(v=>v.filter((x,i)=>x!==i).length))))}};
}
function versions(w){
 const names=["narrow_point_src","broad_point_src","broad_point_qual","broad_union_src","broad_union_qual"],v=Object.fromEntries(names.map(n=>[n,{pairs:0,patterns:new Set()}]));
 function add(n,p){v[n].pairs++;v[n].patterns.add(p)}
 for(let m=0;m<w.maps.length;m++){
   const codes=w.maps[m],phys=seq(C).map(c=>seq(256).map(t=>physical(t,codes[c])));
   for(let id=0;id<dict.length;id++){
     const f=dict[id];if(!w.source.every(c=>phys[c][f[c]]===w.table[c]))continue;
     const p=phys[w.held[0]][f[w.held[0]]]|(phys[w.held[1]][f[w.held[1]]]<<8);
     add("broad_union_src",p);
     if(m===0){add("broad_point_src",p);if(id<narrowN)add("narrow_point_src",p)}
     if(w.qual.every(c=>phys[c][f[c]]===w.table[c])){add("broad_union_qual",p);if(m===0)add("broad_point_qual",p)}
   }
 }
 return Object.fromEntries(names.map(n=>[n,{pairs:v[n].pairs,patterns:[...v[n].patterns].sort((a,b)=>a-b)}]));
}
const feature=(c,x)=>seq(64).map(k=>chi(k>>3,c)*chi(k&7,x));
function path(data){
 const y=data.map(z=>2*z.y-1),F=data.map(z=>feature(z.c,z.code)),cols=seq(64).map(k=>F.map(f=>f[k])),sel=[],out={};let res=y.slice();
 for(let k=1;k<=12;k++){
  let best=-1,score=-1;for(let j=0;j<64;j++)if(!sel.includes(j)){const s=Math.abs(dot(cols[j],res));if(s>score+1e-9){best=j;score=s}}
  sel.push(best);const L=sel.length,G=sel.map((a,i)=>[...sel.map((b,j)=>dot(cols[a],cols[b])+(i===j?1e-4:0)),dot(cols[a],y)]);
  for(let i=0;i<L;i++){const p=G[i][i];check(p>0,"pivot");for(let j=i;j<=L;j++)G[i][j]/=p;for(let j=0;j<L;j++)if(j!==i){const v=G[j][i];for(let s=i;s<=L;s++)G[j][s]-=v*G[i][s]}}
  const beta=G.map(row=>row[L]);res=y.map((v,i)=>v-sum(sel.map((p,j)=>cols[p][i]*beta[j])));
  if(KS.includes(k))out[k]={sel:sel.slice(),beta};
 }
 return out;
}
const pred=(m,c,x)=>sum(m.sel.map((p,i)=>m.beta[i]*chi(p>>3,c)*chi(p&7,x)));
function points(w,cs){return cs.flatMap(c=>seq(N).map(x=>({c,x,code:w.pointCodes[c][x],y:(w.table[c]>>x)&1})))}
function fitBaseline(w){
 const train=points(w,w.source.slice(0,3)),cv=points(w,w.source.slice(3)),p=path(train),scores=KS.map(k=>sum(cv.map(z=>+((pred(p[k],z.c,z.code)>=0?1:0)===z.y))));
 const k=KS[scores.indexOf(Math.max(...scores))],data=points(w,[...w.source,...w.qual]),model=path(data)[k];return {k,scores,model,data};
}
function rows(w){return w.held.flatMap((c,i)=>seq(N).flatMap(x=>[0,1].map(t=>({c,i,x,t}))))}
function best(vals){let k=0;for(let i=1;i<vals.length;i++)if(vals[i]>vals[k]+1e-9)k=i;return k}
function outcome(w,rs,action){
 let correct=0,recovered=0,corrupted=0,certified=0,falsecert=0,choices="",certBits="";
 for(const z of rs){const a=action(z),j=a.j,x=j===D?z.x:z.x^(1<<j);check(Number.isInteger(j)&&j>=0&&j<=D,"action");
  const pre=((w.table[z.c]>>z.x)&1)===z.t,post=((w.table[z.c]>>x)&1)===z.t;
  correct+=+post;recovered+=+(!pre&&post);corrupted+=+(pre&&!post);certified+=+a.cert;falsecert+=+(a.cert&&!post);choices+=j;certBits+=a.cert?"1":"0";
 }
 check(correct===rs.length/2+recovered-corrupted,"accounting");return {correct,recovered,corrupted,certified,falsecert,choices,certBits};
}
function evaluate(w){
 const v=versions(w),rs=rows(w),fit=fitBaseline(w),stats={};
 const truth=w.table[w.held[0]]|(w.table[w.held[1]]<<8);
 const omp=z=>best(seq(D).map(j=>(2*z.t-1)*pred(fit.model,z.c,w.pointCodes[z.c][z.x^(1<<j)])));
 stats.omp=outcome(w,rs,z=>({j:omp(z),cert:false}));
 stats.knn=outcome(w,rs,z=>({j:best(seq(D).map(j=>{
   const h=w.states[z.c][z.x^(1<<j)],ds=fit.data.map((p,i)=>{const d=sub(h,w.states[p.c][p.x]);return {i,d:dot(d,d)+pop(z.c^p.c)}});
   ds.sort((a,b)=>a.d-b.d||a.i-b.i);return (2*z.t-1)*sum(ds.slice(0,5).map(p=>2*fit.data[p.i].y-1));
 })),cert:false}));
 for(const [name,val] of Object.entries(v)){
   const ps=val.patterns,n=ps.length;
   const ones=seq(16).map(x=>sum(ps.map(p=>(p>>x)&1)));
   function action(z,selective){
     if(!n)return {j:selective?D:omp(z),cert:false};
     const scores=seq(D).map(j=>{let s=ones[8*z.i+(z.x^(1<<j))];return z.t?s:n-s});
     const j=best(scores),cert=scores[j]===n;return {j:selective&&!cert?D:j,cert};
   }
   stats[name]=outcome(w,rs,z=>action(z,false));stats[name+"_selective"]=outcome(w,rs,z=>action(z,true));
   val.truthMember=ps.includes(truth);if(val.truthMember)check(!stats[name].falsecert&&!stats[name+"_selective"].falsecert,"conditional soundness");
 }
 for(let j=0;j<8;j++){const r=rng(mix(w.seed^Math.imul(j+1,0x9e3779b9)));stats["random"+j]=outcome(w,rs,()=>({j:r(D),cert:false}))}
 stats.noop=outcome(w,rs,()=>({j:D,cert:false}));
 stats.oracle=outcome(w,rs,z=>({j:best(seq(D).map(j=>+(((w.table[z.c]>>(z.x^(1<<j)))&1)===z.t))),cert:false}));
 for(const [n,s] of Object.entries(stats))if(!n.endsWith("_selective")&&n!=="noop")check(s.correct<=stats.oracle.correct,"oracle ceiling");
 // Source+qualification filtering narrows the physical held-pattern set for the same factor universe.
 for(const [a,b] of [["broad_point_src","broad_point_qual"],["broad_union_src","broad_union_qual"]]){
   const S=new Set(v[a].patterns);check(v[b].patterns.every(p=>S.has(p)),"refinement");
 }
 return {id:w.id,seed:w.seed,family:w.family,severity:w.severity,source:w.source,qual:w.qual,held:w.held,table:w.table,teacher:w.teacher,maps:w.maps,geometry:w.geometry,fit:{k:fit.k,scores:fit.scores,model:fit.model},versions:v,n:rs.length,stats};
}
function cpUpper(k,n){
 if(!n||k===n)return 1;
 function cdf(p){let t=(1-p)**n,s=t;for(let j=1;j<=k;j++){t*=((n-j+1)/j)*(p/(1-p));s+=t}return s}
 let lo=0,hi=1;for(let i=0;i<80;i++){const m=(lo+hi)/2;if(cdf(m)>.05)lo=m;else hi=m}return hi;
}
function risk(cal){
 const a=cal.map(r=>r.stats.broad_union_qual_selective),issued=a.filter(s=>s.certified>0),failed=issued.filter(s=>s.falsecert>0),coverage=sum(a.map((s,i)=>s.certified/cal[i].n))/cal.length,upper=cpUpper(failed.length,issued.length);
 return {roots:cal.length,issuingRoots:issued.length,failureRoots:failed.length,unconditionalUpper95:cpUpper(failed.length,cal.length),conditionalUpper95:upper,meanCoverage:coverage,maximumRisk:.05,minimumMeanCoverage:.20,release:upper<=.05&&coverage>=.20};
}
function test(){
 check(narrowN===8416,"narrow count");check(dict.length===keyset.size,"unique table");
 let even=0;for(const f of dict)for(const row of f){check(pop(row)%2===0,"even Walsh dictionary");even++}
 let adversaries=0;
 // Every observed point label can agree while an unobserved single endpoint flips.
 for(let a=0;a<C;a++)for(let z=0;z<N;z++){const f=gateRows(0,2,2),g=f.slice();g[a]^=1<<z;
  check(g.every((v,c)=>c===a||v===f[c])&&pop(g[a]^f[a])===1&&!keyset.has(String.fromCharCode(...g)),"open world witness");adversaries++}
 check(Math.abs(cpUpper(0,59)-(1-.05**(1/59)))<1e-12,"CP");check(cpUpper(0,58)>.05&&cpUpper(0,59)<.05,"59 root boundary");
 const w=makeWorld(4096,false),a=evaluate(w),b=evaluate(w);check(JSON.stringify(a)===JSON.stringify(b),"fixture replay");
 return {narrow:narrowN,broad:dict.length,even_row_checks:even,open_world_witnesses:adversaries,cp_checks:3,fixture_replay:true};
}
if(mode==="test")return test();if(mode!=="run")throw Error("test or run");
const tests=test(),cal=seq(64).map(i=>evaluate(makeWorld(i,true))),gate=risk(cal),dev=seq(80).map(i=>evaluate(makeWorld(i,false)));
check(new Set([...cal,...dev].map(r=>r.seed)).size===144,"seed separation");
function summary(rs){
 const names=Object.keys(rs[0].stats),metrics={};
 for(const n of names){const s=rs.map(r=>r.stats[n]),a={accuracy:sum(s.map((x,i)=>x.correct/rs[i].n))/rs.length,recovery:2*sum(s.map((x,i)=>x.recovered/rs[i].n))/rs.length,corruption:2*sum(s.map((x,i)=>x.corrupted/rs[i].n))/rs.length,coverage:sum(s.map((x,i)=>x.certified/rs[i].n))/rs.length,certified:sum(s.map(x=>x.certified)),falsecert:sum(s.map(x=>x.falsecert)),issuingRoots:s.filter(x=>x.certified>0).length,failureRoots:s.filter(x=>x.falsecert>0).length};metrics[n]=a}
 const vs={};for(const n of Object.keys(rs[0].versions))vs[n]={nonempty:rs.filter(r=>r.versions[n].patterns.length).length,truthMember:rs.filter(r=>r.versions[n].truthMember).length};
 return {roots:rs.length,cases:sum(rs.map(r=>r.n)),metrics,versions:vs,pointErrors:sum(rs.map(r=>r.geometry.pointErrors)),bestMapErrors:sum(rs.map(r=>r.geometry.bestMapErrors))};
}
const pilot={schema_version:1,experiment_id:"BPD-FIBER-04",independent_unit:"independently seeded constructed continuous latent world (balanced development strata)",alpha:"0.05",scientific_min_effect:"0.08",target_effect:"0.15",measurement_resolution:"0.01",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:1,confirm_units_planned:80,pilot_from_development_only:true,heldout_sealed:false,units_independent:true,pilot:dev.map(r=>({unit_id:r.id,paired_effect:(r.stats.broad_union_qual.correct-r.stats.omp.correct)+"/"+r.n,sham_effects:seq(4).map(j=>(r.stats["random"+2*j].correct-r.stats["random"+(2*j+1)].correct)+"/"+r.n)}))};
return {schema:"BPD-FIBER-04/v1",tests,gate,calSummary:summary(cal),summary:summary(dev),groups:Object.fromEntries(FAMILIES.map(f=>[f,summary(dev.filter(r=>r.family===f))])),severity:Object.fromEntries(SEV.map(f=>[f,summary(dev.filter(r=>r.severity===f))])),pilot,cal,dev};
}
if(typeof module!=='undefined')module.exports=campaign;
if(typeof require!=='undefined'&&require.main===module){const m=process.argv[2]==='--test'?'test':process.argv[2]==='--run'?'run':null;if(!m)throw Error('Use --test or --run');process.stdout.write(JSON.stringify(campaign(m))+'\n');}
