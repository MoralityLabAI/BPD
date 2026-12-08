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
 function score(m,row,check){let {z,lambda,tapes,target}=row;let L=tapes.map(t=>t.map(ep=>cellLikelihood(likelihood(m,ep.trace)))),targets=target.map(ep=>({latent:ep.latent,lik:[likelihood(m,ep.trace.slice(0,4)),likelihood(m,ep.trace)]})),out={};
  if(check){for(let t of tapes)for(let ep of t){let l=likelihood(m,ep.trace),L=cellLikelihood(l);for(let c=0;c<C;c++){let direct=sum(l.map((x,h)=>x*truthPrior(c,lambda)[h>>2]));assert(close(direct,(1-lambda)/C+lambda*L[c]),"context evidence");check.evidence++}}}
  for(let [h,b] of settings){let pp=priors(...L.map(t=>t.slice(0,h)),lambda,z,check),actions=[],stats=Object.fromEntries(arms.map(a=>[a,{expected:0,reward:0,exact:0,regret:0}]));
   for(let t of targets){let l=t.lik[b===4?0:1],pB=posterior(pp.p.B,l),pO=posterior(pp.p.O,l),aB=act(pB),aO=act(pO),vB=expected(pB,aB),vO=expected(pO,aO),acts=[];
    if(check){let mix=norm(Array.from({length:H},(_,i)=>sum(filter(L[0].slice(0,h),lambda).w.map((w,c)=>w*truthPrior(c,lambda)[i>>2]*l[i]))));for(let i=0;i<H;i++){assert(close(mix[i],pB[i]),"predictive mixture");check.mixture++}}
    for(let a of arms){let v=act(posterior(pp.p[a],l));acts.push(v);let e=expected(pO,v),r=realized(t.latent,v),regret=vB-expected(pB,v);assert(regret>=-2e-12&&e<=vO+2e-12,"conditional optimality");stats[a].expected+=e/targets.length;stats[a].reward+=r/targets.length;stats[a].exact+=Number(v===t.latent)/targets.length;stats[a].regret+=regret/targets.length;if(check)check.bounds++}
    actions.push(acts)
   }
   out[h+"/"+b]={stats,actions,context:pp.context,work:pp.work};
  }return out
 }
 function family(seed,audit=false){let rr=rng(seed),z=Math.floor(rr()*C),e=eps[Math.floor(rr()*eps.length)],lambda=seed%2?.80:.55,m=make(e),checks=audit?{physicalRows:0,likelihood:0,context:0,evidence:0,mixture:0,bounds:0}:null;
  let tapes=Array.from({length:3},()=>Array.from({length:12},()=>ep(m,rr,z,lambda,16,checks))),target=Array.from({length:8},()=>ep(m,rr,z,lambda,8,checks)),row={seed,z,e,lambda,tapes,target};
  row.out=score(m,row,checks);if(checks)row.checks=checks;return row
 }
 function shard(co,start,count){let base=co==="dev"?171001:co==="cal"?172001:170001;return Array.from({length:count},(_,i)=>family(base+start+i,co==="audit"))}
 function summarize(dev,cal){
  const get=(r,key,a,k="expected")=>r.out[key].stats[a][k],diff=(r,key,a,b)=>get(r,key,a)-get(r,key,b),key="12/8",sh=r=>["S1","S2"].map(a=>diff(r,key,a,"B")),external=Math.max(...cal.flatMap(r=>sh(r).map(Math.abs))),round=x=>Math.round(x*1e9),frac=x=>`${round(x)}/1000000000`;
  function stats(rows){return Object.fromEntries(settings.map(([h,b])=>{let key=h+"/"+b;return[key,{arms:Object.fromEntries(arms.map(a=>[a,Object.fromEntries(["expected","reward","exact","regret"].map(k=>[k,mean(rows.map(r=>get(r,key,a,k)))]))])),context:Object.fromEntries(["mass","map","factorMass","factorMap"].map(k=>[k,mean(rows.map(r=>r.out[key].context[k]))])),work:rows[0].out[key].work}]}))}
  const specs=[["12/8","B","F"],["12/8","B","M"],["12/8","B","E"],["12/8","B","U"],["12/8","B","X"],["4/8","B","F"],["12/4","B","F"],["12/8","B","O"]];
  const effects=Object.fromEntries(specs.map(([k,a,b])=>{let v=dev.map(r=>diff(r,k,a,b));return[k+" "+a+"-"+b,{mean:mean(v),wins:v.filter(x=>x>1e-12).length,ties:v.filter(x=>Math.abs(x)<=1e-12).length,losses:v.filter(x=>x< -1e-12).length}]}));
  const strata=Object.fromEntries([.55,.8].map(l=>[l,{n:dev.filter(r=>r.lambda===l).length,stats:stats(dev.filter(r=>r.lambda===l))[key]}]));
  const noise=Object.fromEntries(eps.map(e=>[e,{n:dev.filter(r=>r.e===e).length,stats:stats(dev.filter(r=>r.e===e))[key]}]));
  const pilot={schema_version:1,experiment_id:"SW-ROTATE-17",independent_unit:"shared-context procedural family; generator independence unaudited",alpha:"0.05",scientific_min_effect:"0.08",target_effect:"0.15",measurement_resolution:"0.000001",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:8,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:false,external_sham_floor:frac(external),external_sham_source:"64 separate calibration families; max absolute same-context fresh-history resampling effect; independence unaudited",pilot:dev.map(r=>({unit_id:String(r.seed),paired_effect:frac(diff(r,key,"B","F")),sham_effects:sh(r).map(frac)}))};
  return{summary:{dev:stats(dev),cal:stats(cal),effects,strata,noise,external,calPrimary:mean(cal.map(r=>diff(r,key,"B","F")))},pilot}
 }
 return{shard,summarize,score,make,arms,settings};
}
if(require.main===module){const [co,start,count]=process.argv.slice(2);process.stdout.write(JSON.stringify(library().shard(co,+start,+count))+"\n");}
module.exports=library;
