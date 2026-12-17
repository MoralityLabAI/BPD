// SR-04 synthetic instrument, Node >=18
const lib=(function sr04(){
const D=24,N=64,W=80,eps=.01;
const mean=a=>a.reduce((s,x)=>s+x,0)/a.length, dot=(a,b)=>a.reduce((s,x,j)=>s+x*b[j],0), norm=a=>Math.sqrt(dot(a,a)), mul=(a,k)=>a.map(x=>x*k), add=(a,b)=>a.map((x,j)=>x+b[j]), sub=(a,b)=>a.map((x,j)=>x-b[j]);
const unit=a=>mul(a,1/norm(a)), check=(x,m)=>{if(!x)throw Error(m)};
const basis=[...Array.from({length:3},(_,i)=>[Math.cos,Math.sin].map(f=>unit(Array.from({length:D},(_,j)=>f(2*Math.PI*(i+1)*j/D)))))].flat(), U=basis[0],A=basis[1],Q=basis.slice(2);
const combine=(v,b=Q)=>b.reduce((s,u,j)=>add(s,mul(u,v[j])),Array(D).fill(0));
const proj=h=>Q.map(q=>dot(q,h)), safeUnit=(v,fallback)=>norm(v)>1e-10?unit(v):fallback.slice(), sign=x=>x< -1e-10?-1:1;
function rng(seed){let s=seed>>>0;return ()=>{s=(s+0x9e3779b9)>>>0;let z=s;z=Math.imul(z^(z>>>16),0x21f0aaad);z=Math.imul(z^(z>>>15),0x735a2d97);return ((z^(z>>>15))>>>0)/4294967296}}
function gaussian(r){return Math.sqrt(-2*Math.log(Math.max(2**-32,r())))*Math.cos(2*Math.PI*r())}
function coeff(a,coupled){const t=Math.tanh(a),d=1-t*t;return coupled?{c:[.85+.2*t,.12-.05*t,-.65+.25*t,.04],dc:[.2*d,-.05*d,.25*d,0]}:{c:[0,0,0,0],dc:[0,0,0,0]}}
function model(h,coupled){const a=dot(h,A),m=dot(h,U),n=proj(h),{c,dc}=coeff(a,coupled),t=n.map(Math.tanh),gn=c.map((x,j)=>x*(1-t[j]**2)),bias=dot(c,t),base=.45*m+.55*a;return {F:base+bias,bias,base,n,gn,c,g:add(add(mul(U,.45),mul(A,.55+dot(dc,t))),combine(gn))}}
function generate(kind,seed){
return Array.from({length:W},(_,i)=>{const r=rng((seed+Math.imul(i+1,0x85ebca6b))>>>0),world=.08*(2*r()-1),u=()=>2*r()-1;return {id:`${kind}-${i}`,split:"development",cases:Array.from({length:N},(_,j)=>{const terms=Array.from({length:5},u),a=terms.reduce((s,v)=>s+v,0)/3,m=a+.24*u()+world,y=+(a>0),raw=Array.from({length:D},()=>.22*u()),b=sub(raw,combine(basis.map(v=>dot(v,raw)),basis)),n=Array.from({length:4},()=>u()*1.6),clean=add(add(mul(U,m),mul(A,a)),b);return {id:j,y,terms,clean,distracted:add(clean,combine(n))}})}});
}
function validate(roots){check(roots.length===W,"root count");const seen=new Set();for(const r of roots){check(!seen.has(r.id)&&r.split==="development","duplicate/protected root");seen.add(r.id);check(r.cases.length===N,"case count");const ids=new Set();for(const z of r.cases){check(!ids.has(z.id)&&z.y===+(z.terms.reduce((s,v)=>s+v,0)>0),"case semantics");ids.add(z.id)}}}
function boot(a){const r=rng(29108),n=a.length,v=Array.from({length:2000},()=>mean(Array.from({length:n},()=>a[Math.floor(r()*n)]))).sort((a,b)=>a-b);return [v[50],v[1949]]}
const names=["noop","unweighted","weighted","projected_gradient","reverse_weighted","full_gradient",...Array.from({length:8},(_,j)=>"sham_"+j)];
const randomR=rng(93117),random=Array.from({length:8},()=>unit(Array.from({length:4},()=>gaussian(randomR)))),fallback=[1,0,0,0];
function directions(o){const s=sign(o.bias),un=mul(safeUnit(o.n,fallback),-1),w=mul(safeUnit(o.n.map((x,j)=>x*Math.abs(o.gn[j])),safeUnit(o.n,fallback)),-1),pg=mul(safeUnit(o.gn,fallback),-s),full=mul(unit(o.g),-s);return [combine(un),combine(w),combine(pg),combine(mul(w,-1)),full,...random.map(q=>combine(mul(q,-s)))]}
const correct=(f,y)=>+(+(f>0)===y);
function run(kind,seed){
const coupled=kind==="coupled",roots=generate(kind,seed);validate(roots);
let doseError=0,subspaceError=0,radiusError=0,gradientError=0,proxyError=0,optError=0,reachViolations=0,parityError=0;
const rows=roots.map(r=>({id:r.id,cases:r.cases.map(z=>({id:z.id,y:z.y,groups:["clean","distracted"].map(k=>{
const h=z[k],o=model(h,coupled),R=norm(h),delta=eps*R,ds=directions(o),b0=correct(o.F,z.y),reach=Math.abs(o.F)<=delta*norm(o.c)+1e-10,arm=[b0],bias=[Math.abs(o.bias)],scores=[o.F];
const cleanProxy=sub(h,combine(o.n));proxyError=Math.max(proxyError,Math.abs(model(cleanProxy,coupled).F-o.base),Math.abs(o.base-model(z.clean,coupled).F));
parityError=Math.max(parityError,Math.abs(model(add(h,mul(h,0)),coupled).F-o.F));
const pg=ds[2],sgn=sign(o.bias);
for(let i=0;i<ds.length;i++){const d=ds[i],v=add(h,mul(d,delta)),dv=sub(v,h),after=model(v,coupled),bit=correct(after.F,z.y);arm.push(bit);scores.push(after.F);bias.push(Math.abs(after.F-o.base));
doseError=Math.max(doseError,Math.abs(norm(dv)/R-eps));radiusError=Math.max(radiusError,Math.abs(norm(v)/R-1));
if(i!==4){subspaceError=Math.max(subspaceError,norm(sub(dv,combine(proj(dv)))));optError=Math.max(optError,sgn*dot(o.g,pg)-sgn*dot(o.g,d));if(!reach&&bit!==b0)reachViolations++}
}
if(z.id===0){for(const d of [...basis,ds[1],ds[2]]){const t=1e-5,fd=(model(add(h,mul(d,t)),coupled).F-model(sub(h,mul(d,t)),coupled).F)/(2*t);gradientError=Math.max(gradientError,Math.abs(fd-dot(o.g,d)))}}
return {arm,reach:+reach,margin:o.F,bias,scores}
})}))}));
const all=rows.flatMap(r=>r.cases);
const metrics={};["clean","distracted"].forEach((k,j)=>{
const g=all.map(z=>z.groups[j]),acc=mean(g.map(v=>v.arm[0])),reachable=mean(g.map(v=>v.reach*(1-v.arm[0])));
const arms=Object.fromEntries(names.map((n,i)=>[n,{accuracy:mean(g.map(v=>v.arm[i])),repair:mean(g.map(v=>+(v.arm[0]===0&&v.arm[i]===1))),corruption:mean(g.map(v=>+(v.arm[0]===1&&v.arm[i]===0))),mean_abs_bias:mean(g.map(v=>v.bias[i]))}]));
metrics[k]={arms,reachable_wrong_fraction:reachable,accuracy_ceiling:acc+reachable,max_gain_vs_projected_gradient:acc+reachable-arms.projected_gradient.accuracy};
});
const rootDiff=(r,j,i)=>r.cases.reduce((s,z)=>s+z.groups[1].arm[j]-z.groups[1].arm[i],0);
const contrasts=Object.fromEntries(names.map((n,i)=>[n,{mean:mean(rows.map(r=>rootDiff(r,2,i)/N)),interval:boot(rows.map(r=>rootDiff(r,2,i)/N))}]).filter(([n])=>n!=="weighted"));
const pilot=rows.map(r=>({id:r.id,effect:rootDiff(r,2,3),shams:Array.from({length:4},(_,j)=>rootDiff(r,6+j,10+j))}));
const packed=rows.map(r=>({id:r.id,paired:r.cases.map(z=>z.groups.map(g=>g.arm.join("")+":"+g.reach).join("|")),bias_sums:[0,1].map(j=>names.map((_,i)=>r.cases.reduce((s,z)=>s+z.groups[j].bias[i],0)))}));
return {kind,seed,metrics,contrasts,pilot,packed,armOrder:names,sham_floor_max:Math.max(...pilot.flatMap(r=>r.shams.map(Math.abs)))/N,screen:contrasts.projected_gradient.mean>=.08,checks:{doseError,subspaceError,radiusError,gradientError,proxyError,optError,reachViolations,parityError}};
}
function selftest(){
const a=run("coupled",202612085),b=run("decoupled",202612086),all=[a,b];
const tests={basis_orthonormal:basis.every((v,i)=>basis.every((u,j)=>Math.abs(dot(u,v)-+(i===j))<1e-12)),dose_matched:all.every(v=>v.checks.doseError<1e-12),subspace_matched:all.every(v=>v.checks.subspaceError<1e-12),radius_bound:all.every(v=>v.checks.radiusError<=eps+1e-12),gradient_fd:all.every(v=>v.checks.gradientError<1e-8),clean_proxy:all.every(v=>v.checks.proxyError<1e-12),linear_optimality:all.every(v=>v.checks.optError<1e-12),reach_certificate:all.every(v=>v.checks.reachViolations===0),noop_parity:all.every(v=>v.checks.parityError<1e-12),repair_accounting:all.every(v=>Object.values(v.metrics).every(g=>Object.values(g.arms).every(x=>Math.abs(x.accuracy-g.arms.noop.accuracy-x.repair+x.corruption)<1e-12))),decoupled_null:b.metrics.distracted.arms.noop.accuracy===b.metrics.clean.arms.noop.accuracy&&Object.entries(b.metrics.distracted.arms).filter(([k])=>k!=="full_gradient").every(([_,x])=>x.accuracy===b.metrics.distracted.arms.noop.accuracy),root_count:all.every(v=>v.packed.length===W&&new Set(v.packed.map(r=>r.id)).size===W),replay:JSON.stringify(run("coupled",202612085))===JSON.stringify(a)};
const rejects=f=>{try{f();return false}catch{return true}},r=generate("coupled",202612085);tests.duplicate_root_rejected=rejects(()=>validate(r.map((x,i)=>i===1?{...x,id:r[0].id}:x)));tests.protected_split_rejected=rejects(()=>validate(r.map((x,i)=>i===1?{...x,split:"confirmation"}:x)));check(Object.values(tests).every(Boolean),JSON.stringify(tests));return {tests,fixtures:{coupled:a,decoupled:b}}}
return {selftest};
})();
if(process.argv[2]!=="--selftest"||process.argv.length!==3)throw Error("usage: node sensitivity.mjs --selftest");
console.log(JSON.stringify(lib.selftest()));
