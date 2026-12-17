"use strict";
function library(){
 const G=4,K=8,C=G*K,H=4*C,D=26,T=.75,N=16,eps=[0,1/16,1/8],sgA=[1,1,-1,-1],sgB=[1,-1,1,-1],arms=["B","F","M","E","U","X","S1","S2","O"],settings=[[4,8],[12,4],[12,8]],assert=(c,m)=>{if(!c)throw Error(m)},sum=p=>p.reduce((a,b)=>a+b,0),mean=p=>sum(p)/p.length,close=(a,b,t=1e-10)=>Math.abs(a-b)<t;
 function rng(s){return()=>{s=(s+0x6D2B79F5)|0;let t=Math.imul(s^(s>>>15),1|s);t^=t+Math.imul(t^(t>>>7),61|t);return((t^(t>>>14))>>>0)/4294967296}}
 function draw(p,u){let s=0;for(let i=0;i<p.length;i++){s+=p[i];if(u<s||i===p.length-1)return i}}
 function uniform(n){return Array(n).fill(1/n)}
 function norm(p){let z=sum(p);assert(z>0&&Number.isFinite(z),"normalizer");let q=Array.from(p,x=>x/z);assert(close(sum(q),1),"normalized");return q}
 function bin(u){let c=1;let a=Array.from({length:17},(_,k)=>{let v=c*((1+u)/2)**k*((1-u)/2)**(16-k);c=c*(16-k)/(k+1);return v});assert(close(sum(a),1),"binomial");return a}
 function make(e){let cores=[],qs=[],mu=[T*T*(1-2*e)**2,T*(1-2*e)**4],ls=mu.map(u=>[bin(0),bin(u),bin(-u)]);
  for(let a=2*G;a<D-2;a++)for(let b=a+1;b<D-2;b++)for(let c=b+1;c<D-2;c++)if(cores.length<K)cores.push([a,b,c]);
  function add(g,c,bits,side){let type=c<0?0:1,cells=c<0?Array.from({length:K},(_,i)=>g*K+i):[c],sg=c<0?[1,-1,-1,1]:side?sgB:sgA,set=new Set(cells);qs.push({bits,type,cells,sg,l:ls[type],cls:Array.from({length:H},(_,h)=>set.has(h>>2)?(sg[h&3]>0?1:2):0)})}
  for(let g=0;g<G;g++)add(g,-1,[2*g,2*g+1],0);
  for(let c=0;c<C;c++){let g=Math.floor(c/K);add(g,c,[...cores[c%K],2*g],0);add(g,c,[...cores[c%K],2*g+1],1)}
  return{qs,mu,e};
 }
 function pick(v){let j=0;for(let i=1;i<v.length;i++)if(v[i]>v[j]+1e-12)j=i;return j}
 function variance(m,p){return m.qs.map(q=>{let a=0,b=0;for(let c of q.cells)for(let h=0;h<4;h++){let x=p[4*c+h];a+=x;b+=q.sg[h]*x}return m.mu[q.type]**2*(a-b*b)})}
 function update(m,p,q,k){let a=m.qs[q];return norm(p.map((x,h)=>x*a.l[a.cls[h]][k]))}
 function likelihood(m,trace){let p=uniform(H);for(let x of trace)p=update(m,p,Math.floor(x/17),x%17);return p}
 function cellLikelihood(l){return Array.from({length:C},(_,c)=>l[4*c]+l[4*c+1]+l[4*c+2]+l[4*c+3])}
 function predictive(w,lambda){return w.map(x=>(1-lambda)/C+lambda*x)}
 function truthPrior(z,lambda){return predictive(Array.from({length:C},(_,c)=>Number(c===z)),lambda)}
 function ep(m,rr,z,lambda,steps,check){let cell=draw(truthPrior(z,lambda),rr()),h=Math.floor(rr()*4),s=[sgA[h],sgB[h]],A=m.qs[G+2*cell].bits,B=m.qs[G+2*cell+1].bits,trace=[],p=uniform(H);
  const parity=(row,bits)=>bits.reduce((a,i)=>a^row[i],0);
  for(let t=0;t<steps;t++){let q=pick(variance(m,p)),bits=m.qs[q].bits,k=0;
   for(let n=0;n<N;n++){let row=Array.from({length:D},()=>rr()<.5?0:1),a=rr()<(1+T*s[0])/2?0:1,b=rr()<(1+T*s[1])/2?0:1;if(parity(row,A)!==a)row[A[3]]^=1;if(parity(row,B)!==b)row[B[3]]^=1;assert(parity(row,A)===a&&parity(row,B)===b,"clean sample");for(let i=0;i<D;i++)if(rr()<m.e)row[i]^=1;let x=1-parity(row,bits);k+=x;if(check){assert(x===Number(bits.reduce((v,i)=>v*(row[i]?-1:1),1)===1),"physical count");check.physicalRows++}}
   p=update(m,p,q,k);trace.push(17*q+k);
  }
  if(check){let direct=norm(Array.from({length:H},(_,h)=>trace.reduce((a,x)=>{let q=m.qs[Math.floor(x/17)];return a*q.l[q.cls[h]][x%17]},1)));for(let h=0;h<H;h++){assert(close(p[h],direct[h]),"direct likelihood");check.likelihood++}}
  return{latent:4*cell+h,trace};
 }
 function filter(L,lambda,factor=false){let w=uniform(C),terms=0,projections=0;for(let l of L){w=norm(w.map((x,c)=>x*((1-lambda)/C+lambda*l[c])));terms+=C;if(factor){let g=Array(G).fill(0),k=Array(K).fill(0);for(let c=0;c<C;c++){g[Math.floor(c/K)]+=w[c];k[c%K]+=w[c]}w=w.map((_,c)=>g[Math.floor(c/K)]*k[c%K]);projections+=C;assert(close(sum(w),1),"factor projection")}}return{w,terms,projections}}
 function em(L){let p=uniform(C),terms=0;for(let i=0;i<8;i++){let a=Array(C).fill(4/C);for(let l of L){let r=norm(p.map((x,c)=>x*l[c]));for(let c=0;c<C;c++)a[c]+=r[c];terms+=C}p=norm(a)}return{p,terms}}
 function posterior(prior,l){return norm(l.map((x,h)=>x*prior[h>>2]))}
 function signed(p,c){let i=4*c;return[p[i]+p[i+1]-p[i+2]-p[i+3],p[i]-p[i+1]+p[i+2]-p[i+3]]}
 function act(p){let m=Array.from({length:C},(_,c)=>sum(signed(p,c).map(Math.abs))),c=pick(m),[a,b]=signed(p,c);return 4*c+(a< -1e-12?2:0)+(b< -1e-12?1:0)}
 function expected(p,a){let c=a>>2,h=a&3,[x,y]=signed(p,c);return .5+T/4*(x*sgA[h]+y*sgB[h])}
 function realized(h,a){if((h>>2)!==(a>>2))return .5;return .5+T/4*(sgA[h&3]*sgA[a&3]+sgB[h&3]*sgB[a&3])}
 function priors(L,S1,S2,lambda,z,check){let B=filter(L,lambda),F=filter(L,lambda,true),M=pick(B.w),E=em(L),X=Array(C).fill(0);for(let c=0;c<C;c++)X[((Math.floor(c/K)+1)%G)*K+(c%K+1)%K]=B.w[c];let sh1=filter(S1,lambda),sh2=filter(S2,lambda);
  if(check){let rev=filter(L.slice().reverse(),lambda).w,direct=norm(Array.from({length:C},(_,c)=>L.reduce((a,l)=>a*sum(truthPrior(c,lambda).map((p,j)=>p*l[j])),1)));for(let c=0;c<C;c++){assert(close(B.w[c],rev[c])&&close(B.w[c],direct[c]),"batch context");check.context++}
  }
  return{p:{B:predictive(B.w,lambda),F:predictive(F.w,lambda),M:truthPrior(M,lambda),E:E.p,U:uniform(C),X:predictive(X,lambda),S1:predictive(sh1.w,lambda),S2:predictive(sh2.w,lambda),O:truthPrior(z,lambda)},context:{mass:B.w[z],map:Number(M===z),factorMass:F.w[z],factorMap:Number(pick(F.w)===z)},work:{B:B.terms,F:F.terms,Fprojection:F.projections,E:E.terms}};
 }


 const steps=24,burn=8,labels=["H","F","D85","D50","W4","C","S","U","O","H1","H2"],specs=["D85","D50","W4","C","S","F","U","O"];
 function evidence(m,tr,check){let l=likelihood(m,tr),L=cellLikelihood(l),E=L.map(x=>(1-lambdaConst)/C+lambdaConst*x);
  if(check){let direct=norm(Array.from({length:H},(_,h)=>tr.reduce((s,x)=>{let q=m.qs[Math.floor(x/17)];return s*q.l[q.cls[h]][x%17]},1)));for(let h=0;h<H;h++){assert(close(direct[h],l[h]),"direct likelihood");check.likelihood++}for(let c=0;c<C;c++){let d=sum(direct.map((x,h)=>x*truthPrior(c,lambdaConst)[h>>2]));assert(close(d,E[c]),"context evidence");check.evidence++}}
  return{l,E}
 }
 const lambdaConst=.80;
 function transition(w,rho,check){let a=w.map(x=>(1-rho)*x+rho/C);if(check){for(let j=0;j<C;j++){let d=sum(w.map((x,i)=>x*((i===j?1-rho:0)+rho/C)));assert(close(d,a[j]),"dense transition");check.transition++}}return a}
 function project(w){let g=Array(G).fill(0),k=Array(K).fill(0);for(let c=0;c<C;c++){g[Math.floor(c/K)]+=w[c];k[c%K]+=w[c]}return w.map((_,c)=>g[Math.floor(c/K)]*k[c%K])}
 function state(){return{w:uniform(C),t:0,history:[]}}
 function predict(id,s,rho,check){if(id==="U"||id==="O")return uniform(C);if(id.startsWith("H")||id==="F")return transition(s.w,rho,check);if(id==="D85"||id==="D50")return norm(s.w.map(x=>x**(id==="D85"?.85:.5)));if(id==="W4"){let w=uniform(C);for(let E of s.history.slice(-4))w=norm(w.map((x,c)=>x*E[c]));return w}return s.w.slice()}
 function learn(id,s,pre,E){let reset=false;if(id==="U"||id==="O"){s.t++;return reset}
  if(id==="C"){reset=sum(E)/C>2*sum(pre.map((x,c)=>x*E[c]));if(reset)pre=uniform(C)}
  s.w=norm(pre.map((x,c)=>x*E[c]));if(id==="F")s.w=project(s.w);if(id==="W4"){s.history.push(E);if(s.history.length>4)s.history.shift()}s.t++;return reset
 }
 function physical(m,rr,latent,check){
  let cell=latent>>2,h=latent&3,s=[sgA[h],sgB[h]],A=m.qs[G+2*cell].bits,B=m.qs[G+2*cell+1].bits,rows=[],par=(row,bits)=>bits.reduce((a,i)=>a^row[i],0);
  for(let t=0;t<8;t++){let batch=[];for(let n=0;n<N;n++){let row=Array.from({length:D},()=>rr()<.5?0:1),a=rr()<(1+T*s[0])/2?0:1,b=rr()<(1+T*s[1])/2?0:1;if(par(row,A)!==a)row[A[3]]^=1;if(par(row,B)!==b)row[B[3]]^=1;assert(par(row,A)===a&&par(row,B)===b,"clean parity");for(let i=0;i<D;i++)if(rr()<m.e)row[i]^=1;batch.push(row)}rows.push(batch)}
  const cache=Array.from({length:8},()=>new Map());
  return (t,j)=>{if(cache[t].has(j))return cache[t].get(j);let bits=m.qs[j].bits,v=rows[t].reduce((a,row)=>a+1-par(row,bits),0);if(check){let d=rows[t].filter(row=>bits.reduce((a,i)=>a*(row[i]?-1:1),1)===1).length;assert(v===d,"direct count");check.counts++}cache[t].set(j,v);return v}
 }
 function runArm(m,id,s,rho,z,latent,obs,check){
  let pre=predict(id,s,rho,check),p0=id==="O"?truthPrior(z,lambdaConst):predictive(pre,lambdaConst),p=posterior(p0,uniform(H)),tr=[];
  for(let t=0;t<8;t++){let q=pick(variance(m,p)),k=obs(t,q);tr.push(17*q+k);p=update(m,p,q,k)}
  let {l,E}=evidence(m,tr,check),direct=posterior(p0,l);for(let h=0;h<H;h++)assert(close(p[h],direct[h]),"sequential posterior");let action=act(p),po=posterior(truthPrior(z,lambdaConst),l),v=expected(po,action),oracle=expected(po,act(po));assert(v<=oracle+2e-12,"oracle bound");if(check)check.bounds++;
  let g=Math.floor(z/K),qs=tr.map(x=>Math.floor(x/17)),pred=id==="O"?z:pick(pre),mass=id==="O"?1:pre[z],reset=learn(id,s,pre,E);
  return{trace:tr,action,expected:v,reward:realized(latent,action),exact:Number(action===latent),oracle,pred,mass,logLoss:-Math.log(Math.max(1e-300,mass)),postMass:id==="O"?1:id==="U"?1/C:s.w[z],reset:Number(reset),favoredGroup:qs.filter(q=>q<G?q===g:Math.floor(((q-G)>>1)/K)===g).length/8,favoredCell:qs.filter(q=>q>=G&&((q-G)>>1)===z).length/8,work:{visits:8*m.qs.length,posteriorEntries:8*H,contextEvidenceTerms:id==="U"||id==="O"?0:C,windowTerms:id==="W4"?Math.min(s.t-1,4)*C:0}}
 }
 function delays(episodes,id){let out=[];for(let t=1;t<episodes.length;t++){if(t<burn||episodes[t].z===episodes[t-1].z)continue;let end=t+1;while(end<episodes.length&&episodes[end].z===episodes[t].z)end++;let j=t;while(j<end&&episodes[j].arms[id].pred!==episodes[t].z)j++;out.push({t,duration:end-t,event:Number(j<end),delay:j-t})}return out}
 function family(seed,audit=false){
  let r=rng(seed),rho=seed%2?1/4:1/8,e=eps[Math.floor(r()*eps.length)],m=make(e),z=Math.floor(r()*C),path=[];
  for(let t=0;t<steps;t++){if(t&&r()<rho)z=Math.floor(r()*C);let cell=draw(truthPrior(z,lambdaConst),r()),latent=4*cell+Math.floor(r()*4);path.push({z,latent})}
  let streams=[rng(seed+0x10000000),rng(seed+0x20000000),rng(seed+0x30000000)],ss=Object.fromEntries(labels.map(a=>[a,state()])),check=audit?{counts:0,likelihood:0,evidence:0,transition:0,bounds:0}:null,episodes=[];
  for(let t=0;t<steps;t++){let {z,latent}=path[t],obs=streams.map(rr=>physical(m,rr,latent,check)),arms={};for(let id of labels)arms[id]=runArm(m,id,ss[id],rho,z,latent,obs[id==="H1"?1:id==="H2"?2:0],check);episodes.push({z,latent,arms})}
  const fields=["expected","reward","exact","oracle","mass","logLoss","postMass","reset","favoredGroup","favoredCell"],out={};
  for(let id of labels){let a=episodes.slice(burn).map(r=>r.arms[id]);out[id]={...Object.fromEntries(fields.map(k=>[k,mean(a.map(x=>x[k]))])),map:mean(episodes.slice(burn).map(r=>Number(r.arms[id].pred===r.z))),delays:delays(episodes,id),work:Object.fromEntries(Object.keys(a[0].work).map(k=>[k,mean(a.map(x=>x.work[k]))]))}}
  let row={seed,rho,e,episodes,out};if(check)row.checks=check;return row
 }
 function shard(co,start,count){assert(["dev","cal","audit"].includes(co),"cohort");let b=co==="dev"?191001:co==="cal"?192001:190001;return Array.from({length:count},(_,i)=>family(b+start+i,co==="audit"))}
 function summarize(dev,cal){
  const diff=(r,b)=>r.out.H.expected-r.out[b].expected,sh=r=>["H1","H2"].map(a=>r.out[a].expected-r.out.H.expected),external=Math.max(...cal.flatMap(r=>sh(r).map(Math.abs))),frac=x=>`${Math.round(x*1e9)}/1000000000`;
  function stats(rows){let arms=Object.fromEntries(labels.map(a=>{let ds=rows.flatMap(r=>r.out[a].delays),k=Object.keys(rows[0].out[a]).filter(k=>k!=="delays"&&k!=="work");return[a,{...Object.fromEntries(k.map(k=>[k,mean(rows.map(r=>r.out[a][k]))])),switches:ds.length,detected:sum(ds.map(x=>x.event)),cappedDelay:ds.length?mean(ds.map(x=>x.delay)):null,detectedDelay:ds.some(x=>x.event)?mean(ds.filter(x=>x.event).map(x=>x.delay)):null,work:rows[0].out[a].work}]}));
   const offsets=[0,1,2,3].map(o=>{let es=[];for(let r of rows){let last=-1;for(let t=1;t<steps;t++){if(r.episodes[t].z!==r.episodes[t-1].z)last=t;if(t>=burn&&last>=0&&t-last===o)es.push(r.episodes[t])}}return{offset:o,n:es.length,arms:Object.fromEntries(labels.map(a=>[a,{expected:es.length?mean(es.map(r=>r.arms[a].expected)):null,map:es.length?mean(es.map(r=>Number(r.arms[a].pred===r.z))):null}]))}});
   return{arms,offsets}
  }
  function effects(rows){return Object.fromEntries(specs.map(b=>{let v=rows.map(r=>diff(r,b));return["H-"+b,{mean:mean(v),wins:v.filter(x=>x>1e-12).length,ties:v.filter(x=>Math.abs(x)<=1e-12).length,losses:v.filter(x=>x< -1e-12).length}]}))}
  const pilot={schema_version:1,experiment_id:"SW-ROTATE-19",independent_unit:"dynamic-context procedural family; generator independence unaudited",alpha:"0.05",scientific_min_effect:"0.08",target_effect:"0.15",measurement_resolution:"0.000001",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:8,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:false,external_sham_floor:frac(external),external_sham_source:"64 separate calibration families; maximum absolute matched physical-tape resampling effect on identical latent regime and code path; independence unaudited",pilot:dev.map(r=>({unit_id:String(r.seed),paired_effect:frac(diff(r,"D85")),sham_effects:sh(r).map(frac)}))};
  return{summary:{dev:stats(dev),cal:stats(cal),effects:effects(dev),calEffects:effects(cal),external,strata:Object.fromEntries([1/8,1/4].map(x=>[x,{n:dev.filter(r=>r.rho===x).length,...stats(dev.filter(r=>r.rho===x))}])),noise:Object.fromEntries(eps.map(x=>[x,{n:dev.filter(r=>r.e===x).length,...stats(dev.filter(r=>r.e===x))}]))},pilot}
 }
 function independent(rows){
  let checks={roots:0,episodes:0,queries:0,actions:0,scoreFields:0,hmmCoordinates:0,oracleBounds:0,delayEvents:0};
  function raw(m,tr){return norm(Array.from({length:H},(_,h)=>tr.reduce((v,x)=>{let q=m.qs[Math.floor(x/17)];return v*q.l[q.cls[h]][x%17]},1)))}
  function payoff(p,a){let c=a>>2,s=a&3,v=0;for(let h=0;h<4;h++)v+=p[4*c+h]*(sgA[h]*sgA[s]+sgB[h]*sgB[s]);return .5+.1875*v}
  for(let r of rows){checks.roots++;let m=make(r.e),states=Object.fromEntries(["H","H1","H2"].map(a=>[a,uniform(C)]));assert(r.episodes.length===steps,"episode count");
   for(let ep of r.episodes){checks.episodes++;for(let id of labels){let a=ep.arms[id];assert(a.trace.length===8,"query dose");for(let x of a.trace){assert(Number.isInteger(x)&&x>=0&&x<68*17,"trace");checks.queries++}assert(Number.isInteger(a.action)&&a.action>=0&&a.action<H,"action");let l=raw(m,a.trace),po=posterior(truthPrior(ep.z,lambdaConst),l),v=payoff(po,a.action),o=Math.max(...Array.from({length:H},(_,k)=>payoff(po,k)));assert(close(v,a.expected)&&close(o,a.oracle)&&close(a.reward,realized(ep.latent,a.action))&&a.exact===Number(ep.latent===a.action),"independent reward");assert(v<=o+2e-12,"oracle bound");checks.actions++;checks.oracleBounds++;
    if(states[id]){let old=states[id],pre=Array.from({length:C},(_,j)=>sum(old.map((x,i)=>x*((i===j?1-r.rho:0)+r.rho/C)))),ee=Array.from({length:C},(_,j)=>sum(l.map((v,h)=>v*truthPrior(j,lambdaConst)[h>>2])));let post=norm(pre.map((x,j)=>x*ee[j]));assert(close(pre[ep.z],a.mass)&&pick(pre)===a.pred&&close(post[ep.z],a.postMass),"independent HMM path");checks.hmmCoordinates+=C;states[id]=post}
   }}
   for(let a of labels){let es=r.episodes.slice(burn),ds=delays(r.episodes,a);assert(JSON.stringify(ds)===JSON.stringify(r.out[a].delays),"delay replay");checks.delayEvents+=ds.length;for(let k of ["expected","reward","exact","oracle","mass","logLoss","postMass","reset","favoredGroup","favoredCell"]){assert(close(mean(es.map(e=>e.arms[a][k])),r.out[a][k]),"aggregate "+k);checks.scoreFields++}assert(close(mean(es.map(e=>Number(e.arms[a].pred===e.z))),r.out[a].map),"map aggregate");checks.scoreFields++}
  }return checks
 }
 return{shard,summarize,independent,labels,burn,steps};

}
if(require.main===module){const [co,start,count]=process.argv.slice(2);process.stdout.write(JSON.stringify(library().shard(co,+start,+count))+"\n");}
module.exports=library;
