// SW-ROTATE-09 | deterministic CPU calibration and correlated hidden switch pilot.
function run(){
"use strict";
const assert=(v,m)=>{if(!v)throw Error(m)},sum=a=>a.reduce((s,x)=>s+x,0),avg=a=>sum(a)/a.length;
function rng(s){return()=>{s=(s+0x6D2B79F5)|0;let t=Math.imul(s^(s>>>15),1|s);t^=t+Math.imul(t^(t>>>7),61|t);return((t^(t>>>14))>>>0)/4294967296}}
function shuffle(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
const sigmoid=z=>1/(1+Math.exp(-z)),logit=p=>Math.log(p/(1-p));
function target(x){const [p,b,r,f,o,q]=x;let a=p*(b?r:1-r),c=(1-p)*(b?1-r:r);if(f){a*=o?q:1-q;c*=o?1-q:q}return a/(a+c)}
function lf(x){return [1,logit(x[0]),(2*x[1]-1)*logit(x[2]),x[3]*(2*x[4]-1)*logit(x[5])]}
const dot=(a,b)=>sum(a.map((v,i)=>v*b[i]));
function table(ps,rs,qs){const rows=[];for(const p of ps)for(const b of [0,1])for(const r of rs)for(const q of qs)for(const [f,o] of [[0,0],[1,0],[1,1]]){const x=[p,b,r,f,o,q],y=target(x),z=lf(x);assert(Math.abs(sigmoid(z[1]+z[2]+z[3])-y)<1e-12,"log-odds identity");rows.push({x,y,z})}return rows}
const train=table([.25,.5,.75],[.625,.75,.875],[.75,.875]),off=table([.375,.625],[.5625,.8125],[.6875,.9375]);assert(train.length===108&&off.length===48,"table count");
function solve(A,b){const n=b.length,m=A.map((r,i)=>[...r,b[i]]);for(let j=0;j<n;j++){let k=j;for(let i=j+1;i<n;i++)if(Math.abs(m[i][j])>Math.abs(m[k][j]))k=i;[m[k],m[j]]=[m[j],m[k]];const v=m[j][j];assert(Math.abs(v)>1e-12,"singular");for(let h=j;h<=n;h++)m[j][h]/=v;for(let i=0;i<n;i++)if(i!==j){const q=m[i][j];for(let h=j;h<=n;h++)m[i][h]-=q*m[j][h]}}return m.map(r=>r[n])}
const coef=solve(Array.from({length:4},(_,i)=>Array.from({length:4},(_,j)=>sum(train.map(r=>r.z[i]*r.z[j])))),Array.from({length:4},(_,i)=>sum(train.map(r=>r.z[i]*logit(r.y)))));
const residual=sum(train.map(r=>r.z[3]*(logit(r.y)-r.z[1]-r.z[2])))/sum(train.map(r=>r.z[3]**2));
assert(coef.every((x,i)=>Math.abs(x-(i?1:0))<1e-10)&&Math.abs(residual-1)<1e-10,"coefficient fidelity");
function predict(w,x){let h=Array(16);for(let i=0;i<16;i++){let a=w[96+i];for(let j=0;j<6;j++)a+=w[6*i+j]*x[j];h[i]=Math.tanh(a)}let z=w[128];for(let i=0;i<16;i++)z+=w[112+i]*h[i];return [sigmoid(z),h]}
function fit(seed){const r=rng(seed),w=Array.from({length:129},(_,i)=>(2*r()-1)/Math.sqrt(i<112?6:16)),m=w.map(()=>0),v=w.map(()=>0);for(let t=1;t<=2048;t++){const g=w.map(()=>0);for(const {x,y} of train){const [p,h]=predict(w,x),d=2*(p-y)*p*(1-p)/train.length;g[128]+=d;for(let i=0;i<16;i++){g[112+i]+=d*h[i];const z=d*w[112+i]*(1-h[i]*h[i]);g[96+i]+=z;for(let j=0;j<6;j++)g[6*i+j]+=z*x[j]}}for(let i=0;i<w.length;i++){m[i]=.9*m[i]+.1*g[i];v[i]=.999*v[i]+.001*g[i]*g[i];w[i]-=.003*(m[i]/(1-.9**t))/(Math.sqrt(v[i]/(1-.999**t))+1e-8)}}return {seed,w}}
const fits=[901,902,903].map(fit),measure=(rows,f)=>{const ps=rows.map(r=>f(r)),errs=ps.map((p,i)=>Math.abs(p-rows[i].y));return{mae:avg(errs),max:Math.max(...errs),mse:avg(errs.map(x=>x*x)),predictions:ps}};
const local={train,off,coef,residual,models:{}};
for(const [name,f] of [["analytic",r=>sigmoid(r.z[1]+r.z[2]+r.z[3])],["logitOLS",r=>sigmoid(dot(coef,r.z))],["omittedQuery",r=>sigmoid(r.z[1]+r.z[2])],["residualOLS",r=>sigmoid(r.z[1]+r.z[2]+residual*r.z[3])],...fits.map(f=>["MLP"+f.seed,r=>predict(f.w,r.x)[0]])])local.models[name]={train:measure(train,f),off:measure(off,f)};
local.fits=fits;local.rawGate=fits.every(f=>local.models["MLP"+f.seed].train.mae<=.04);local.structuredGate=["analytic","logitOLS","residualOLS"].every(k=>local.models[k].train.max<=1e-10&&local.models[k].off.max<=1e-10);
const N=8,L=6,X=64,scenes=Array.from({length:13},(_,i)=>i===12?[-1,0]:[i>>1,i&1]),states=Array.from({length:X},(_,i)=>i),nodes=Array.from({length:N},(_,i)=>i);
const bit=(x,l)=>(x>>l)&1,prob=(p,y)=>y?p:1-p,hbin=p=>p===0||p===1?0:-p*Math.log2(p)-(1-p)*Math.log2(1-p);
function family(seed){const r=rng(seed),perms=Array.from({length:L},()=>[shuffle(nodes,r),shuffle(nodes,r)]),report=Array.from({length:L},()=>Math.floor(r()*2)),rel=Array.from({length:L},()=>[5,6,7][Math.floor(r()*3)]/8),qr=Array.from({length:L},()=>[6,7][Math.floor(r()*2)]/8),masks=shuffle(states.slice(1),r).slice(0,3),dest=nodes.map(s=>states.map(x=>{let n=s;for(let l=0;l<L;l++)n=perms[l][bit(x,l)][n];return n}));return{seed,perms,report,rel,qr,masks,dest}}
function likelihood(f,x,q,y){let v=1;for(let l=0;l<L;l++){const b=bit(x,l);v*=b===f.report[l]?f.rel[l]:1-f.rel[l];if(l===q)v*=b===y?f.qr[l]:1-f.qr[l]}return v}
function joint(f,rho,q,y){const weights=states.map(x=>{let w=.5;for(let l=1;l<L;l++)w*=bit(x,l)===bit(x,l-1)?rho:1-rho;return w*likelihood(f,x,q,y)}),z=sum(weights),p=weights.map(v=>v/z);assert(Math.abs(sum(p)-1)<1e-12,"joint normalization");return{p,z}}
function marg(p){return Array.from({length:L},(_,l)=>sum(states.map(x=>bit(x,l)*p[x])))}
function product(ps){return states.map(x=>ps.reduce((w,v,l)=>w*prob(v,bit(x,l)),1))}
function destdist(f,p){return f.dest.map(ds=>{const v=nodes.map(()=>0);for(let x=0;x<X;x++)v[ds[x]]+=p[x];return v})}
function dp(f,rho,q,y){const evidence=(l,b)=>(b===f.report[l]?f.rel[l]:1-f.rel[l])*(l===q?(b===y?f.qr[l]:1-f.qr[l]):1);return nodes.map(start=>{let w=[nodes.map(()=>0),nodes.map(()=>0)];for(let b=0;b<2;b++)w[b][f.perms[0][b][start]]=.5*evidence(0,b);for(let l=1;l<L;l++){const t=[nodes.map(()=>0),nodes.map(()=>0)];for(let b=0;b<2;b++)for(let a=0;a<2;a++)for(let n=0;n<N;n++)t[b][f.perms[l][b][n]]+=w[a][n]*(a===b?rho:1-rho)*evidence(l,b);w=t}const z=sum(w.flat());return nodes.map(n=>(w[0][n]+w[1][n])/z)})}
function l2(x){return Math.sqrt(sum(x.map(v=>v*v)))}
function transport(P,Q,masks){const d=P.map((v,i)=>v-Q[i]),dirs=[d,...masks.map(k=>states.map(x=>d[x^k]))];let a=1;for(const v of dirs)for(let i=0;i<X;i++)if(v[i]<0)a=Math.min(a,.99*Q[i]/-v[i]);const ps=dirs.map(v=>v.map((z,i)=>Q[i]+a*z)),norms=ps.map(p=>l2(p.map((z,i)=>z-Q[i]))),m=marg(Q);for(const p of ps){assert(Math.min(...p)>=-1e-15&&Math.abs(sum(p)-1)<1e-12,"simplex");assert(marg(p).every((v,i)=>Math.abs(v-m[i])<1e-12),"marginal preservation")}assert(norms.every(n=>Math.abs(n-norms[0])<1e-12),"dose mismatch");return{ps,alpha:a,norm:norms[0],original:l2(d),distance:avg(ps.slice(1).map(p=>l2(p.map((v,i)=>v-ps[0][i])))),zero:Number(norms[0]<1e-15)}}
function argmax(a){let j=0;for(let i=1;i<a.length;i++)if(a[i]>a[j]+1e-14)j=i;return j}
function read(D,truth,w,forced=null){const acts=[],rewards=[],qonly=[];for(let s=0;s<N;s++){const b=Array.from({length:L},(_,q)=>[argmax(D[2*q][s]),argmax(D[2*q+1][s])]),values=b.map((a,q)=>w[2*q]*D[2*q][s][a[0]]+w[2*q+1]*D[2*q+1][s][a[1]]),q=forced===null?argmax(values):forced,acts0=[q,...b[q]],a=b[q];acts.push(acts0);rewards.push(w[2*q]*truth[2*q][s][a[0]]+w[2*q+1]*truth[2*q+1][s][a[1]]);qonly.push(w[2*q]*Math.max(...truth[2*q][s])+w[2*q+1]*Math.max(...truth[2*q+1][s]))}return{actions:acts,rewards,qonly,reward:avg(rewards),queryOnly:avg(qonly)}}
let checks=0,indChecks=0;
function evaluate(f,rho,audit=false,fixedq=null){
 const js=scenes.map(([q,y])=>joint(f,rho,q,y)),w=js.slice(0,12).map(j=>j.z/js[12].z);
 for(let l=0;l<L;l++)assert(Math.abs(w[2*l]+w[2*l+1]-1)<1e-12,"report law");
 const marginals=js.map(j=>marg(j.p)),prods=marginals.map(product),features=scenes.map(([q,y])=>Array.from({length:L},(_,l)=>[.5,f.report[l],f.rel[l],Number(q===l),q===l?y:0,f.qr[l]])),locals=features.map(xs=>product(xs.map(target))),learned=fits.map(ft=>features.map(xs=>product(xs.map(x=>predict(ft.w,x)[0]))));
 const J=js.map(j=>destdist(f,j.p)),M=prods.map(p=>destdist(f,p)),B=locals.map(p=>destdist(f,p));
 if(audit){for(let k=0;k<13;k++){const z=dp(f,rho,...scenes[k]);for(let s=0;s<N;s++){assert(z[s].every((v,i)=>Math.abs(v-J[k][s][i])<1e-12),"DP enumeration disagreement");checks++;if(rho===.5){assert(J[k][s].every((v,i)=>Math.abs(v-M[k][s][i])<1e-12&&Math.abs(v-B[k][s][i])<1e-12),"independence");indChecks++}}}}
 const arms={J:read(J,J,w),M:read(M,J,w),L:read(B,J,w)};
 for(let i=0;i<fits.length;i++)arms["MLP"+fits[i].seed]=read(learned[i].map(p=>destdist(f,p)),J,w);
 const entropy=argmax(Array.from({length:L},(_,q)=>hbin(marginals[12][q])-w[2*q]*hbin(marginals[2*q][q])-w[2*q+1]*hbin(marginals[2*q+1][q])));
 arms.entropy=read(J,J,w,entropy);
 const fixed=Array.from({length:L},(_,q)=>read(J,J,w,q));arms.hindsight=fixed[argmax(fixed.map(x=>x.reward))];if(fixedq!==null)arms.fixed=fixed[fixedq];
 const tr=js.map((j,i)=>transport(j.p,prods[i],f.masks));
 for(let i=0;i<4;i++)arms[i?"S"+(i-1):"T"]=read(tr.map(z=>destdist(f,z.ps[i])),J,w);
 const optimal=arms.J.rewards,good=(a,s)=>Math.abs(arms[a].rewards[s]-optimal[s])<1e-12;
 const rc={recovery:nodes.filter(s=>!good("M",s)&&good("J",s)).length,corruption:nodes.filter(s=>good("M",s)&&!good("J",s)).length,optimalM:nodes.filter(s=>good("M",s)).length,optimalJ:nodes.filter(s=>good("J",s)).length};
 return{rho,arms,noQuery:avg(J[12].map(x=>Math.max(...x))),fixedValues:fixed.map(x=>x.reward),dose:{alpha:avg(tr.map(x=>x.alpha)),norm:avg(tr.map(x=>x.norm)),original:avg(tr.map(x=>x.original)),distance:avg(tr.map(x=>x.distance)),zero:avg(tr.map(x=>x.zero))},rc,scenarios:tr.map((z,k)=>({k,alpha:z.alpha,norm:z.norm,original:z.original,distance:z.distance,zero:z.zero,queryProbability:k<12?w[k]:1}))}
}
const regimes=[.5,.75,.9375],auditRows=Array.from({length:8},(_,i)=>{const f=family(91001+i);return{seed:f.seed,regimes:regimes.map(r=>evaluate(f,r,true))}}),fixedqs=regimes.map((_,i)=>argmax(Array.from({length:L},(_,q)=>avg(auditRows.map(r=>r.regimes[i].fixedValues[q])))));
function cohort(start){return Array.from({length:64},(_,i)=>{const f=family(start+i);return{seed:f.seed,regimes:regimes.map((r,j)=>evaluate(f,r,false,fixedqs[j]))}})}
const dev=cohort(92001),cal=cohort(93001),get=(r,i,a,k="reward")=>r.regimes[i].arms[a][k];
const summary=regimes.map((rho,i)=>{const a={};for(const key of Object.keys(dev[0].regimes[i].arms)){a[key]={reward:avg(dev.map(r=>get(r,i,key))),queryOnly:avg(dev.map(r=>get(r,i,key,"queryOnly")))}}return{rho,arms:a,noQuery:avg(dev.map(r=>r.regimes[i].noQuery)),dose:Object.fromEntries(Object.keys(dev[0].regimes[i].dose).map(k=>[k,avg(dev.map(r=>r.regimes[i].dose[k]))])),routing:Object.fromEntries(Object.keys(dev[0].regimes[i].rc).map(k=>[k,sum(dev.map(r=>r.regimes[i].rc[k]))]))}});
const contrasts={"J-M":r=>get(r,2,"J")-get(r,2,"M"),"J-L":r=>get(r,2,"J")-get(r,2,"L"),"J-M-query":r=>get(r,2,"J","queryOnly")-get(r,2,"M","queryOnly"),"J-L-query":r=>get(r,2,"J","queryOnly")-get(r,2,"L","queryOnly"),"M-L":r=>get(r,2,"M")-get(r,2,"L"),"J-entropy":r=>get(r,2,"J")-get(r,2,"entropy"),"J-hindsight":r=>get(r,2,"J")-get(r,2,"hindsight"),"T-shams":r=>get(r,2,"T")-avg(["S0","S1","S2"].map(a=>get(r,2,a)))};
const effects={};for(const [k,fn] of Object.entries(contrasts)){const v=dev.map(fn);effects[k]={mean:avg(v),win:v.filter(x=>x>1e-12).length,tie:v.filter(x=>Math.abs(x)<=1e-12).length,loss:v.filter(x=>x< -1e-12).length}}
const sh=r=>["S1","S2"].map(a=>get(r,2,a)-get(r,2,"S0")),external=Math.max(...cal.flatMap(r=>sh(r).map(Math.abs))),frac=x=>`${Math.round(x*1e6)}/1000000`;
const pilot={schema_version:1,experiment_id:"SW-ROTATE-09",independent_unit:"procedural graph family; shared fits and generator independence unaudited",alpha:"0.05",scientific_min_effect:"0.08",target_effect:"0.15",measurement_resolution:"1/1000000",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:8,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:false,external_sham_floor:frac(external),external_sham_source:"64 disjoint calibration graph families; maximum absolute scaled permutation-direction sham difference; independence unaudited",pilot:dev.map(r=>({unit_id:String(r.seed),paired_effect:frac(contrasts["J-M"](r)),sham_effects:sh(r).map(frac)}))};
return {local,checks,indChecks,fixedqs,summary,effects,externalSham:external,pilot,auditRows,dev,cal};
}
const data=run();if(JSON.stringify(data)!==JSON.stringify(run()))throw Error('replay mismatch');process.stdout.write(JSON.stringify(data)+'\n');
