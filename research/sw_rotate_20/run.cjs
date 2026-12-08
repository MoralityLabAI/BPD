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



 const steps=24,burn=8,lambdaConst=.80,labels=["V","H","I","M","G","R","O","H1","H2"];
 const assertClose=(a,b,msg)=>assert(close(a,b,2e-10),msg);
 function entropy(v){let s=0;for(let x of v)if(x>0)s-=x*Math.log(x);return s}
 function work(){return{visits:0,affectedCells:0,outcomes:0,contextOutcomes:0,posteriorEntries:0}}
 function rewardScores(m,p,w){
  const cm=Array.from({length:C},(_,c)=>sum(signed(p,c).map(Math.abs))),gm=Array(G).fill(0);let best=-1,next=-1,imax=-1;
  for(let c=0;c<C;c++){let v=cm[c],g=Math.floor(c/K);gm[g]=Math.max(gm[g],v);if(v>best){next=best;best=v;imax=c}else next=Math.max(next,v)}
  return m.qs.map((q,id)=>{let base=q.type?(q.cells[0]===imax?next:best):Math.max(0,...gm.filter((_,g)=>g!==id)),s=0;
   for(let k=0;k<=N;k++){let b=base*q.l[0][k];for(let c of q.cells){let i=4*c,x=p[i]*q.l[q.cls[i]][k],y=p[i+1]*q.l[q.cls[i+1]][k],z=p[i+2]*q.l[q.cls[i+2]][k],u=p[i+3]*q.l[q.cls[i+3]][k];b=Math.max(b,Math.abs(x+y-z-u)+Math.abs(x-y+z-u))}s+=b}
   if(w){w.visits++;w.affectedCells+=17*q.cells.length;w.outcomes+=17}
   return .5+T/4*s
  })
 }
 function denseR(m,p,id){let q=m.qs[id],v=0;for(let k=0;k<=N;k++){let u=p.map((x,h)=>x*q.l[q.cls[h]][k]);v+=sum(u)*expected(norm(u),act(norm(u)))}return v}
 function varScores(m,p,w){let v=variance(m,p);if(w){w.visits+=v.length;w.affectedCells+=m.qs.reduce((s,q)=>s+q.cells.length,0)}return v}
 function context(m,w,l){let L=cellLikelihood(l),a=(1-lambdaConst)/C,E=L.map(x=>a+lambdaConst*x),z=norm(w.map((x,c)=>x*E[c]));return{L,E,z,a}}
 function shortlist(m,v,r){
  const order=Array.from({length:m.qs.length-G},(_,i)=>i+G),rank=s=>order.slice().sort((a,b)=>Math.abs(s[a]-s[b])<=1e-12?a-b:s[b]-s[a]).slice(0,2);
  return [...new Set([...Array.from({length:G},(_,i)=>i),...rank(v),...rank(r)])].sort((a,b)=>a-b)
 }
 function mixtureEntropy(q,a,b){let u=Math.max(0,1-a-b),s=0;for(let k=0;k<=N;k++){let x=u*q.l[0][k]+a*q.l[1][k]+b*q.l[2][k];if(x>0)s-=x*Math.log(x)}return s}
 function info(m,l,p,ctx,id,w){
  const q=m.qs[id],pl=new Float64Array(C),mi=new Float64Array(C);let plus=0,minus=0,pp=0,pm=0;
  for(let c of q.cells)for(let j=0;j<4;j++){let h=4*c+j;if(q.sg[j]>0){pl[c]+=l[h];plus+=l[h];pp+=p[h]}else{mi[c]+=l[h];minus+=l[h];pm+=p[h]}}
  let v=mixtureEntropy(q,pp,pm);
  for(let z=0;z<C;z++){let a=(ctx.a*plus+lambdaConst*pl[z])/ctx.E[z],b=(ctx.a*minus+lambdaConst*mi[z])/ctx.E[z];v-=ctx.z[z]*mixtureEntropy(q,a,b)}
  if(w){w.visits++;w.affectedCells+=q.cells.length;w.contextOutcomes+=C*17;w.outcomes+=17}
  assert(v>=-2e-10&&v<=entropy(ctx.z)+2e-10,"MI bounds");return Math.max(0,v)
 }
 function denseInfo(m,pre,l,id){
  let q=m.qs[id],j=Array.from({length:C},(_,z)=>l.map((x,h)=>pre[z]*x*((1-lambdaConst)/C+lambdaConst*Number((h>>2)===z)))),den=sum(j.map(sum)),z=j.map(row=>sum(row)/den),py=Array(17).fill(0),cond=0;
  for(let c=0;c<C;c++){let y=Array(17).fill(0);for(let h=0;h<H;h++)for(let k=0;k<=N;k++)y[k]+=j[c][h]*q.l[q.cls[h]][k]/den;for(let k=0;k<=N;k++)py[k]+=y[k];if(z[c]>0)cond+=z[c]*entropy(y.map(x=>x/z[c]))}
  return entropy(py)-cond
 }
 function physical(m,rr,latent,check){
  let cell=latent>>2,h=latent&3,s=[sgA[h],sgB[h]],A=m.qs[G+2*cell].bits,B=m.qs[G+2*cell+1].bits,rows=[],par=(row,bits)=>bits.reduce((a,i)=>a^row[i],0);
  for(let t=0;t<8;t++){let batch=[];for(let n=0;n<N;n++){let row=Array.from({length:D},()=>rr()<.5?0:1),a=rr()<(1+T*s[0])/2?0:1,b=rr()<(1+T*s[1])/2?0:1;if(par(row,A)!==a)row[A[3]]^=1;if(par(row,B)!==b)row[B[3]]^=1;assert(par(row,A)===a&&par(row,B)===b,"clean parity");for(let i=0;i<D;i++)if(rr()<m.e)row[i]^=1;batch.push(row)}rows.push(batch)}
  const cache=Array.from({length:8},()=>new Map());return(t,id)=>{if(cache[t].has(id))return cache[t].get(id);let bits=m.qs[id].bits,k=rows[t].reduce((s,row)=>s+1-par(row,bits),0);if(check){let d=rows[t].filter(row=>bits.reduce((v,i)=>v*(row[i]?-1:1),1)===1).length;assert(k===d,"direct count");check.counts++}cache[t].set(id,k);return k}
 }
 function pickIds(s,ids){let j=ids[0];for(let id of ids)if(s[id]>s[j]+1e-12)j=id;return j}
 function runArm(m,id,old,rho,z,latent,obs,check,auditState){
  let pre=id==="O"?Array.from({length:C},(_,c)=>Number(c===z)):old.map(x=>(1-rho)*x+rho/C);
  if(check&&id!=="O")for(let j=0;j<C;j++){assertClose(pre[j],sum(old.map((x,i)=>x*((i===j?1-rho:0)+rho/C))),"dense transition");check.transition++}
  let p0=predictive(pre,lambdaConst),p=posterior(p0,uniform(H)),l=uniform(H),trace=[],w=work(),scores=[];
  for(let t=0;t<8;t++){
   let q,mode="V",v,r,ctx,ids;
   if(id==="R"||(t===7&&id!=="V"&&id!=="O")){r=rewardScores(m,p,w);q=pick(r);mode="R"}
   else if(t<2&&(id==="I"||id==="M")){
    v=varScores(m,p,w);r=rewardScores(m,p,w);ctx=context(m,pre,l);ids=shortlist(m,v,r);let cur=expected(p,act(p)),s=Array(m.qs.length).fill(-Infinity);
    for(let j of ids)s[j]=info(m,l,p,ctx,j,w)+(id==="M"?4*(r[j]-cur):0);
    q=pickIds(s,ids);mode=id;scores.push([t,ids,ids.map(j=>s[j])]);
    if(check&&auditState&&id==="M"){for(let j of ids){assertClose(info(m,l,p,ctx,j),denseInfo(m,pre,l,j),"direct MI");check.info++}if(t===0){for(let j=0;j<r.length;j++){assertClose(r[j],denseR(m,p,j),"direct R");check.reward++}}}
   }else{v=varScores(m,p,w);q=id==="G"&&t<2?pickIds(v,[0,1,2,3]):pick(v)}
   let k=obs(t,q);trace.push(17*q+k);l=update(m,l,q,k);p=update(m,p,q,k);w.posteriorEntries+=2*H;
  }
  let ctx=context(m,pre,l),direct=posterior(p0,l);for(let h=0;h<H;h++)assertClose(p[h],direct[h],"sequential posterior");
  if(check){let raw=norm(Array.from({length:H},(_,h)=>trace.reduce((s,x)=>{let q=m.qs[Math.floor(x/17)];return s*q.l[q.cls[h]][x%17]},1)));for(let h=0;h<H;h++){assertClose(raw[h],l[h],"direct likelihood");check.likelihood++}for(let c=0;c<C;c++){assertClose(ctx.E[c],sum(raw.map((x,h)=>x*truthPrior(c,lambdaConst)[h>>2])),"context evidence");check.evidence++}}
  let action=act(p),po=posterior(truthPrior(z,lambdaConst),l),v=expected(po,action),oracle=expected(po,act(po));assert(v<=oracle+2e-12,"oracle bound");if(check)check.bounds++;
  let qs=trace.map(x=>Math.floor(x/17)),g=Math.floor(z/K);
  return{next:ctx.z,rec:{trace,action,expected:v,reward:realized(latent,action),exact:Number(action===latent),oracle,pred:pick(pre),mass:pre[z],postPred:pick(ctx.z),postMass:ctx.z[z],logLoss:-Math.log(Math.max(1e-300,pre[z])),favoredCell:qs.filter(q=>q>=G&&((q-G)>>1)===z).length/8,favoredGroup:qs.filter(q=>q<G?q===g:Math.floor(((q-G)>>1)/K)===g).length/8,work:w,scores}}
 }
 function delays(episodes,id){let ds=[];for(let t=burn;t<episodes.length;t++){if(episodes[t].z===episodes[t-1].z)continue;let end=t+1;while(end<episodes.length&&episodes[end].z===episodes[t].z)end++;let j=t;while(j<end&&episodes[j].arms[id].pred!==episodes[t].z)j++;ds.push([t,end-t,Number(j<end),j-t])}return ds}
 function family(seed,audit=false){
  let r=rng(seed),rho=seed%2?1/4:1/8,e=eps[Math.floor(r()*eps.length)],m=make(e),z=Math.floor(r()*C),path=[];
  for(let t=0;t<steps;t++){if(t&&r()<rho)z=Math.floor(r()*C);path.push({z,latent:4*draw(truthPrior(z,lambdaConst),r())+Math.floor(r()*4)})}
  let streams=[rng(seed+0x10000000),rng(seed+0x20000000),rng(seed+0x30000000)],ss=Object.fromEntries(labels.map(a=>[a,uniform(C)])),check=audit?{counts:0,likelihood:0,evidence:0,transition:0,bounds:0,info:0,reward:0}:null,episodes=[];
  for(let t=0;t<steps;t++){let {z,latent}=path[t],obs=streams.map(rr=>physical(m,rr,latent,check)),arms={};for(let id of labels){let x=runArm(m,id,ss[id],rho,z,latent,obs[id==="H1"?1:id==="H2"?2:0],check,t===0);ss[id]=x.next;arms[id]=x.rec}episodes.push({z,latent,arms})}
  return{seed,rho,e,episodes,checks:check}
 }
 function shard(co,start,count){assert(["dev","cal","audit"].includes(co),"cohort");let b=co==="dev"?201001:co==="cal"?202001:200001;return Array.from({length:count},(_,i)=>family(b+start+i,co==="audit"))}
 const fields=["expected","reward","exact","oracle","mass","postMass","logLoss","favoredCell","favoredGroup"];
 function root(r){let es=r.episodes.slice(burn);return{seed:r.seed,rho:r.rho,e:r.e,out:Object.fromEntries(labels.map(a=>[a,{...Object.fromEntries(fields.map(k=>[k,mean(es.map(x=>x.arms[a][k]))])),map:mean(es.map(x=>Number(x.arms[a].pred===x.z))),postMap:mean(es.map(x=>Number(x.arms[a].postPred===x.z))),delays:delays(r.episodes,a),work:Object.fromEntries(Object.keys(work()).map(k=>[k,mean(es.map(x=>x.arms[a].work[k]))]))}]))}}
 function summarize(dev,cal){
  const specs=[["M","H"],["M","V"],["M","I"],["M","R"],["M","G"],["M","O"],["H","V"],["I","H"]];
  const diff=(r,a,b)=>r.out[a].expected-r.out[b].expected,sh=r=>["H1","H2"].map(a=>diff(r,a,"H")),frac=x=>`${Math.round(x*1e9)}/1000000000`,dr=dev.map(root),cr=cal.map(root),external=Math.max(...cr.flatMap(r=>sh(r).map(Math.abs)));
  function stats(rows){return Object.fromEntries(labels.map(a=>{let ds=rows.flatMap(r=>r.out[a].delays);return[a,{...Object.fromEntries([...fields,"map","postMap"].map(k=>[k,mean(rows.map(r=>r.out[a][k]))])),switches:ds.length,detected:sum(ds.map(x=>x[2])),cappedDelay:ds.length?mean(ds.map(x=>x[3])):null,work:Object.fromEntries(Object.keys(work()).map(k=>[k,mean(rows.map(r=>r.out[a].work[k]))]))}]}))}
  function offsets(rows){return [0,1,2,3].map(o=>{let es=[];for(let r of rows){let last=-1;for(let t=1;t<steps;t++){if(r.episodes[t].z!==r.episodes[t-1].z)last=t;if(t>=burn&&last>=0&&t-last===o)es.push(r.episodes[t])}}return{offset:o,n:es.length,arms:Object.fromEntries(labels.map(a=>[a,{expected:es.length?mean(es.map(r=>r.arms[a].expected)):null,map:es.length?mean(es.map(r=>Number(r.arms[a].pred===r.z))):null}]))}})}
  function effects(rows){return Object.fromEntries(specs.map(([a,b])=>{let v=rows.map(r=>diff(r,a,b));return[a+"-"+b,{mean:mean(v),wins:v.filter(x=>x>1e-12).length,ties:v.filter(x=>Math.abs(x)<=1e-12).length,losses:v.filter(x=>x< -1e-12).length}]}))}
  const pilot={schema_version:1,experiment_id:"SW-ROTATE-20",independent_unit:"dynamic-context procedural family; generator independence unaudited",alpha:"0.05",scientific_min_effect:"0.08",target_effect:"0.15",measurement_resolution:"0.000001",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:8,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:false,external_sham_floor:frac(external),external_sham_source:"64 separate calibration families; maximum absolute baseline H physical-tape resampling effect on identical context/code path; independence unaudited",pilot:dr.map(r=>({unit_id:String(r.seed),paired_effect:frac(diff(r,"M","H")),sham_effects:sh(r).map(frac)}))};
  return{summary:{dev:stats(dr),cal:stats(cr),devOffsets:offsets(dev),calOffsets:offsets(cal),effects:effects(dr),calEffects:effects(cr),external,strata:Object.fromEntries([1/8,1/4].map(x=>[x,stats(dr.filter(r=>r.rho===x))])),noise:Object.fromEntries(eps.map(x=>[x,stats(dr.filter(r=>r.e===x))]))},pilot}
 }
 function independent(rows){
  let ck={roots:0,episodes:0,queries:0,actions:0,hmmMass:0,oracleBounds:0};for(let r of rows){ck.roots++;let m=make(r.e),states=Object.fromEntries(labels.map(a=>[a,uniform(C)]));
   for(let ep of r.episodes){ck.episodes++;for(let id of labels){let a=ep.arms[id];assert(a.trace.length===8,"dose");for(let x of a.trace){assert(Number.isInteger(x)&&x>=0&&x<68*17,"trace");ck.queries++}
    let l=norm(Array.from({length:H},(_,h)=>a.trace.reduce((s,x)=>{let q=m.qs[Math.floor(x/17)];return s*q.l[q.cls[h]][x%17]},1))),po=posterior(truthPrior(ep.z,lambdaConst),l);
    function payoff(p,v){let c=v>>2,s=v&3,k=0;for(let h=0;h<4;h++)k+=p[4*c+h]*(sgA[s]*sgA[h]+sgB[s]*sgB[h]);return .5+.1875*k}
    let v=payoff(po,a.action),o=Math.max(...Array.from({length:H},(_,h)=>payoff(po,h)));assertClose(v,a.expected,"score");assertClose(o,a.oracle,"oracle");assertClose(a.reward,realized(ep.latent,a.action),"realized");assert(a.exact===Number(ep.latent===a.action),"exact");assert(v<=o+2e-12,"bound");ck.actions++;ck.oracleBounds++;
    let pre=id==="O"?Array.from({length:C},(_,c)=>Number(c===ep.z)):Array.from({length:C},(_,j)=>sum(states[id].map((x,i)=>x*((i===j?1-r.rho:0)+r.rho/C)))),ee=Array.from({length:C},(_,j)=>sum(l.map((x,h)=>x*truthPrior(j,lambdaConst)[h>>2]))),post=norm(pre.map((x,j)=>x*ee[j]));assertClose(pre[ep.z],a.mass,"pre mass");assertClose(post[ep.z],a.postMass,"post mass");assert(pick(pre)===a.pred&&pick(post)===a.postPred,"MAP");states[id]=post;ck.hmmMass+=2
   }}
  }return ck
 }
 function encode(rows){let fs=["trace","action","expected","reward","exact","oracle","pred","mass","postPred","postMass","logLoss","favoredCell","favoredGroup","work","scores"];return JSON.stringify({schema:"sw20-v1",labels,fields:fs,rows:rows.map(r=>[r.seed,r.rho,r.e,r.episodes.map(e=>[e.z,e.latent,labels.map(a=>fs.map(k=>e.arms[a][k]))]),r.checks])})+"\n"}
 function decode(s){let x=JSON.parse(s);assert(x.schema==="sw20-v1"&&JSON.stringify(x.labels)===JSON.stringify(labels),"codec");return x.rows.map(([seed,rho,e,episodes,checks])=>({seed,rho,e,episodes:episodes.map(([z,latent,aa])=>({z,latent,arms:Object.fromEntries(labels.map((a,i)=>[a,Object.fromEntries(x.fields.map((k,j)=>[k,aa[i][j]]))]))})),checks}))}
 return{shard,summarize,independent,encode,decode,labels,root};

}
if(require.main===module){const [co,start,count]=process.argv.slice(2),lib=library();process.stdout.write(lib.encode(lib.shard(co,+start,+count)));}
module.exports=library;
