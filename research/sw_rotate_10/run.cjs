// SW-ROTATE-10 finite parity graph pilot, Node.js stdlib.
function run(){
"use strict";
const N=8,X=256,K=21,E=10,assert=(v,m)=>{if(!v)throw Error(m)},sum=a=>a.reduce((s,x)=>s+x,0),avg=a=>sum(a)/a.length;
const nodes=Array.from({length:N},(_,i)=>i),states=Array.from({length:X},(_,i)=>i),targets=nodes.map(i=>[i,(i+3)%N]),ring=nodes.map(i=>[i,(i+1)%N]);
const pairkey=([a,b])=>Math.min(a,b)+":"+Math.max(a,b);
const chords=nodes.flatMap(a=>nodes.filter(b=>a<b).map(b=>[a,b])).filter(e=>!ring.some(r=>pairkey(e)===pairkey(r)));
const spin=(s,i)=>1-2*((s>>i)&1),par=(s,a,b)=>spin(s,a)*spin(s,b);
function rng(s){return()=>{s=(s+0x6D2B79F5)|0;let t=Math.imul(s^(s>>>15),1|s);t^=t+Math.imul(t^(t>>>7),61|t);return((t^(t>>>14))>>>0)/4294967296}}
function shuffle(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
function family(seed){const r=rng(seed),edges=[...ring,...shuffle(chords,r).slice(0,2)],hidden=Math.floor(r()*X),rel=edges.map(()=>[28,30,31][Math.floor(r()*3)]/32),reports=edges.map(([u,v],j)=>par(hidden,u,v)*(r()<rel[j]?1:-1)),qrel=edges.map(()=>r()<.5?.75:.875),masks=shuffle(states.slice(1),r).slice(0,3);return{seed,edges,rel,reports,qrel,masks,t:rel.map((p,j)=>reports[j]*(2*p-1))}}
function moment(p,[u,v]){let z=0;for(let s=0;s<X;s++)z+=p[s]*par(s,u,v);return z}
function law(edges,t){let p=states.map(s=>edges.reduce((v,[u,w],j)=>v*(1+t[j]*par(s,u,w)),1));const z=sum(p);p=p.map(v=>v/z);assert(Math.abs(sum(p)-1)<1e-12,"partition");for(let i=0;i<N;i++)assert(Math.abs(sum(p.map((v,s)=>v*spin(s,i))))<1e-12,"marginals");return p}
function fourier(edges,t){let w=new Float64Array(X);w[0]=1;for(let j=0;j<E;j++){const [u,v]=edges[j],m=(1<<u)^(1<<v),z=new Float64Array(X);for(let s=0;s<X;s++)z[s]=w[s]+t[j]*w[s^m];w=z}return (u,v)=>w[(1<<u)^(1<<v)]/w[0]}
function tree(edges,t){const parent=nodes.slice(),root=x=>{while(parent[x]!==x)x=parent[x];return x},adj=nodes.map(()=>[]);for(const j of Array.from({length:E},(_,i)=>i).sort((a,b)=>Math.abs(t[b])-Math.abs(t[a])||a-b)){const [u,v]=edges[j],a=root(u),b=root(v);if(a===b)continue;parent[a]=b;adj[u].push([v,t[j]]);adj[v].push([u,t[j]])}
return targets.map(([u,v])=>{const walk=(a,prev,m)=>{if(a===v)return m;for(const [b,c] of adj[a])if(b!==prev){const z=walk(b,a,m*c);if(z!==null)return z}return null};return walk(u,-1,1)})}
const atanh=Math.atanh;
function bp(edges,t){const incoming=nodes.map(()=>[]),arcs=[];edges.forEach(([u,v],e)=>{arcs.push([u,v,e],[v,u,e]);incoming[v].push(2*e);incoming[u].push(2*e+1)});const results=Array.from({length:4},()=>[]);
for(const [a,b] of targets){let m=arcs.map(([u])=>Number(u===a));for(let k=1;k<=8;k++){const next=arcs.map(([u,v,e],i)=>u===a?1:Math.tanh(sum(incoming[u].filter(j=>j!==(i^1)).map(j=>atanh(t[arcs[j][2]]*m[j])))));m=next;if([1,2,4,8].includes(k)){const z=Math.tanh(sum(incoming[b].map(j=>atanh(t[arcs[j][2]]*m[j]))));results[[1,2,4,8].indexOf(k)].push(z)}}}return results}
let checks=0,doseChecks=0;
function build(seed,audit=false){const f=family(seed),p0=law(f.edges,f.t),ec=f.edges.map(e=>moment(p0,e));const ts=[f.t],probs=[];for(let q=0;q<E;q++)for(const y of [-1,1]){const a=y*(2*f.qrel[q]-1),t=f.t.slice();t[q]=(t[q]+a)/(1+t[q]*a);ts.push(t);probs.push((1+a*ec[q])/2)}
for(let q=0;q<E;q++)assert(Math.abs(probs[2*q]+probs[2*q+1]-1)<1e-12,"report probabilities");
const scenarios=ts.map((t,k)=>{const p=k?law(f.edges,t):p0,J=targets.map(e=>moment(p,e)),path=tree(f.edges,t),b=bp(f.edges,t);if(audit){const ff=fourier(f.edges,t);for(const e of [...targets,...f.edges]){assert(Math.abs(moment(p,e)-ff(...e))<1e-10,"Fourier audit");checks++}}
const delta=p.map(v=>v-1/X),norm=Math.sqrt(sum(delta.map(v=>v*v))),sh=[],dist=[],unchanged=[];
for(const mask of f.masks){const z=states.map(s=>p[s^mask]),dz=z.map(v=>v-1/X),nn=Math.sqrt(sum(dz.map(v=>v*v)));assert(Math.min(...z)>=0&&Math.abs(sum(z)-1)<1e-12&&Math.abs(nn-norm)<1e-12,"full dose");for(let i=0;i<N;i++)assert(Math.abs(sum(z.map((v,s)=>v*spin(s,i))))<1e-12,"sham marginal");const d=Math.sqrt(sum(z.map((v,i)=>(v-p[i])**2)));dist.push(d);unchanged.push(Number(d<1e-12));sh.push(targets.map(([u,v],i)=>{const c=moment(z,[u,v]);assert(Math.abs(c-J[i]*par(mask,u,v))<1e-12,"direction audit");return c}));doseChecks++}
return {J,path,BP1:b[0],BP2:b[1],BP4:b[2],BP8:b[3],S0:sh[0],S1:sh[1],S2:sh[2],norm,dist,unchanged}});
return{...f,probs,scenarios}}
const audits=Array.from({length:8},(_,i)=>build(101001+i,true)),train=Array.from({length:48},(_,i)=>build(102001+i));
function feats(s,i){const b=s.BP4[i],p=s.path[i],d=b-p;return[s.BP1[i],s.BP2[i],b,p,b**3,p**3,d*Math.abs(d)]}
function solve(A,b){const n=b.length,m=A.map((r,i)=>[...r,b[i]]);for(let i=0;i<n;i++){let k=i;for(let j=i+1;j<n;j++)if(Math.abs(m[j][i])>Math.abs(m[k][i]))k=j;[m[i],m[k]]=[m[k],m[i]];let v=m[i][i];assert(Math.abs(v)>1e-15,"ridge singular");for(let j=i;j<=n;j++)m[i][j]/=v;for(let k=0;k<n;k++)if(k!==i){let a=m[k][i];for(let j=i;j<=n;j++)m[k][j]-=a*m[i][j]}}return m.map(r=>r[n])}
const A=Array.from({length:7},(_,i)=>Array.from({length:7},(_,j)=>i===j?.001:0)),rhs=Array(7).fill(0);for(const f of train)for(const s of f.scenarios)for(let i=0;i<N;i++){const x=feats(s,i),y=s.J[i]-s.BP4[i];for(let j=0;j<7;j++){rhs[j]+=x[j]*y;for(let k=0;k<7;k++)A[j][k]+=x[j]*x[k]}}
const coef=solve(A,rhs);
const clip=x=>Math.max(-1,Math.min(1,x)),sgn=x=>Math.abs(x)<1e-12?0:Math.sign(x),argmax=a=>{let k=0;for(let i=1;i<a.length;i++)if(a[i]>a[k]+1e-12)k=i;return k};
function read(f,arm,forced=null){const pred=(s,i)=>arm==="M"?0:arm==="F4"?clip(s.BP4[i]+sum(feats(s,i).map((x,j)=>x*coef[j]))):s[arm][i];const actions=[],rewards=[],queryOnly=[];let mae=0;
for(const s of f.scenarios)for(let i=0;i<N;i++)mae+=Math.abs(pred(s,i)-s.J[i])/(K*N);
for(let i=0;i<N;i++){const values=Array.from({length:E},(_,q)=>sum([0,1].map(o=>f.probs[2*q+o]*(1+Math.abs(pred(f.scenarios[1+2*q+o],i)))/2))),q=forced===null?argmax(values):forced,ds=[0,1].map(o=>sgn(pred(f.scenarios[1+2*q+o],i)));actions.push([q,...ds]);rewards.push(sum([0,1].map(o=>f.probs[2*q+o]*(1+ds[o]*f.scenarios[1+2*q+o].J[i])/2)));queryOnly.push(sum([0,1].map(o=>f.probs[2*q+o]*(1+Math.abs(f.scenarios[1+2*q+o].J[i]))/2)))}
return{actions,rewards,queryOnly,reward:avg(rewards),query:avg(queryOnly),mae}}
const h=p=>p===0||p===1?0:-p*Math.log2(p)-(1-p)*Math.log2(1-p);
const arms=["J","M","path","BP1","BP2","BP4","BP8","F4","S0","S1","S2"];
const fixedq=argmax(Array.from({length:E},(_,q)=>avg(train.map(f=>read(f,"J",q).reward))));
function score(f){const a=Object.fromEntries(arms.map(k=>[k,read(f,k)])),fixed=Array.from({length:E},(_,q)=>read(f,"J",q));a.fixed=fixed[fixedq];a.hindsight=fixed[argmax(fixed.map(x=>x.reward))];const q=argmax(Array.from({length:E},(_,q)=>h(f.probs[2*q+1])-h(1-f.qrel[q])));a.entropy=fixed[q];
const noQuery=avg(f.scenarios[0].J.map(v=>(1+Math.abs(v))/2));
function rc(old,next){let recovery=0,corruption=0,optimal0=0,optimal1=0;for(let i=0;i<N;i++){const g=x=>Math.abs(a[x].rewards[i]-a.J.rewards[i])<1e-12,pre=g(old),post=g(next);optimal0+=Number(pre);optimal1+=Number(post);recovery+=Number(!pre&&post);corruption+=Number(pre&&!post)}return{recovery,corruption,optimal0,optimal1}}
return {...f,arms:a,noQuery,rc:{depth:rc("BP2","BP8"),residual:rc("BP4","F4")},dose:{norm:avg(f.scenarios.map(s=>s.norm)),distance:avg(f.scenarios.flatMap(s=>s.dist)),unchanged:avg(f.scenarios.flatMap(s=>s.unchanged))}}}
const tr=train.map(score),dev=Array.from({length:64},(_,i)=>score(build(103001+i))),cal=Array.from({length:64},(_,i)=>score(build(104001+i)));
const get=(r,a,k="reward")=>r.arms[a][k];
const summary=Object.fromEntries(Object.keys(dev[0].arms).map(a=>[a,Object.fromEntries(["reward","query","mae"].map(k=>[k,avg(dev.map(r=>get(r,a,k)))]))]));
const trainSummary=Object.fromEntries(["BP4","F4"].map(a=>[a,{reward:avg(tr.map(r=>get(r,a))),mae:avg(tr.map(r=>get(r,a,"mae")))}]));
const contrasts={"J-M":r=>get(r,"J")-get(r,"M"),"J-path":r=>get(r,"J")-get(r,"path"),"BP8-BP2":r=>get(r,"BP8")-get(r,"BP2"),"J-BP8":r=>get(r,"J")-get(r,"BP8"),"F4-BP4":r=>get(r,"F4")-get(r,"BP4"),"J-hindsight":r=>get(r,"J")-get(r,"hindsight"),"J-entropy":r=>get(r,"J")-get(r,"entropy"),"J-shams":r=>get(r,"J")-avg(["S0","S1","S2"].map(a=>get(r,a)))};
const effects=Object.fromEntries(Object.entries(contrasts).map(([k,f])=>{const v=dev.map(f);return[k,{mean:avg(v),win:v.filter(x=>x>1e-12).length,tie:v.filter(x=>Math.abs(x)<=1e-12).length,loss:v.filter(x=>x< -1e-12).length}]}));
const sh=r=>["S1","S2"].map(a=>get(r,a)-get(r,"S0")),external=Math.max(...cal.flatMap(r=>sh(r).map(Math.abs))),frac=x=>`${Math.round(x*1e6)}/1000000`;
const pilot={schema_version:1,experiment_id:"SW-ROTATE-10",independent_unit:"procedural parity graph family; shared fit and generator independence unaudited",alpha:"0.05",scientific_min_effect:"0.08",target_effect:"0.15",measurement_resolution:"1/1000000",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:8,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:false,external_sham_floor:frac(external),external_sham_source:"64 disjoint calibration parity graph families; maximum absolute matched full-dose random-direction sham difference; independence unaudited",pilot:dev.map(r=>({unit_id:String(r.seed),paired_effect:frac(contrasts["J-M"](r)),sham_effects:sh(r).map(frac)}))};
const routing=Object.fromEntries(["depth","residual"].map(k=>[k,Object.fromEntries(Object.keys(dev[0].rc[k]).map(j=>[j,sum(dev.map(r=>r.rc[k][j]))]))]));
const dose=Object.fromEntries(Object.keys(dev[0].dose).map(k=>[k,avg(dev.map(r=>r.dose[k]))]));
return {checks,doseChecks,coef,fixedq,trainSummary,summary,effects,noQuery:avg(dev.map(r=>r.noQuery)),routing,dose,externalSham:external,pilot,audits,train:tr,dev,cal};
}
const data=run();if(JSON.stringify(data)!==JSON.stringify(run()))throw Error('replay mismatch');process.stdout.write(JSON.stringify(data)+'\n');
