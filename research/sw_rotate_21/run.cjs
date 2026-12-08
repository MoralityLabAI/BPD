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




 const Tn=40,burn=12,LAM=.8,ds=[1,3,5,7,9,11,13,15],J=ds.length,ids=["B","P","D","A","U","O","K","B1","B2"],fields=["trace","action","expected","reward","exact","oracle","pred","mass","postMass","modelMass","modelMAP","tv","mi","terms"];
 const eq=(a,b,msg)=>assert(close(a,b,3e-10),msg);
 function mat(s,m){return Array.from({length:C},(_,i)=>Array.from({length:C},(_,j)=>.05/C+s*Number(i===j)+(.95-s)*Number(j===(i+ds[m])%C)))}
 function pool(s){return Array.from({length:C},(_,i)=>Array.from({length:C},(_,j)=>.05/C+s*Number(i===j)+(.95-s)/J*ds.filter(d=>(i+d)%C===j).length))}
 function sparse(w,s,m){let a=.05*sum(w)/C,d=ds[m];return w.map((x,j)=>s*x+(.95-s)*w[(j-d+C)%C]+a)}
 function dense(w,A){return Array.from({length:C},(_,j)=>sum(w.map((x,i)=>x*A[i][j])))}
 function margins(j){return{model:j.map(sum),ctx:Array.from({length:C},(_,c)=>sum(j.map(r=>r[c])))}}
 function jnorm(j){let z=sum(j.map(sum));assert(z>0,"bank norm");return j.map(r=>r.map(x=>x/z))}
 function state(s){return{joint:Array.from({length:J},()=>Array(C).fill(1/(J*C))),w:uniform(C),counts:pool(s).map(r=>r.map(x=>4*x))}}
 function physical(m,rr,latent,ck){let cell=latent>>2,h=latent&3,A=m.qs[G+2*cell].bits,B=m.qs[G+2*cell+1].bits,par=(r,b)=>b.reduce((s,i)=>s^r[i],0),rows=[];
  for(let t=0;t<8;t++){let batch=[];for(let n=0;n<N;n++){let row=Array.from({length:D},()=>rr()<.5?0:1),a=rr()<(1+T*sgA[h])/2?0:1,b=rr()<(1+T*sgB[h])/2?0:1;if(par(row,A)!==a)row[A[3]]^=1;if(par(row,B)!==b)row[B[3]]^=1;assert(par(row,A)===a&&par(row,B)===b,"clean parity");for(let i=0;i<D;i++)if(rr()<m.e)row[i]^=1;batch.push(row)}rows.push(batch)}
  let cache=Array.from({length:8},()=>new Map());return(t,q)=>{if(cache[t].has(q))return cache[t].get(q);let b=m.qs[q].bits,k=rows[t].reduce((s,row)=>s+1-par(row,b),0);if(ck){let d=rows[t].filter(row=>b.reduce((s,i)=>s*(row[i]?-1:1),1)===1).length;assert(k===d,"count");ck.counts++}cache[t].set(q,k);return k}
 }
 const isBank=id=>["B","P","B1","B2"].includes(id);
 function run(m,id,st,s,model,z,h,t,obs,ck){let pre,j,A,terms=0;
  if(id==="K")pre=Array.from({length:C},(_,i)=>Number(i===z));
  else if(isBank(id)){j=st.joint.map((w,k)=>t?sparse(w,s,k):w.slice());pre=margins(j).ctx;terms=t?J*C*3:0;if(ck&&t)for(let k=0;k<J;k++){let d=dense(st.joint[k],mat(s,k));for(let c=0;c<C;c++){eq(d[c],j[k][c],"sparse transition");ck.bankTransition++}}}
  else if(id==="O"){pre=t?sparse(st.w,s,model):st.w.slice();terms=t?C*3:0}
  else if(id==="U"){pre=t?st.w.map(x=>s*x+(1-s)/C):st.w.slice();terms=t?C*2:0}
  else {A=id==="D"?st.counts.map(norm):pool(s);pre=t?dense(st.w,A):st.w.slice();terms=t?C*C:0}
  eq(sum(pre),1,"pre norm");
  let p0=predictive(pre,LAM),p=posterior(p0,uniform(H)),tr=[];for(let qn=0;qn<8;qn++){let q=pick(variance(m,p)),k=obs(qn,q);tr.push(17*q+k);p=update(m,p,q,k)}
  let l=likelihood(m,tr),ref=posterior(p0,l);for(let i=0;i<H;i++)eq(p[i],ref[i],"posterior");
  if(ck){let raw=norm(Array.from({length:H},(_,i)=>tr.reduce((v,x)=>{let q=m.qs[Math.floor(x/17)];return v*q.l[q.cls[i]][x%17]},1)));for(let i=0;i<H;i++){eq(raw[i],l[i],"likelihood");ck.likelihood++}}
  let E=cellLikelihood(l).map(x=>(1-LAM)/C+LAM*x),post=norm(pre.map((x,c)=>x*E[c])),mm=null,mi=null,tv=null;
  if(isBank(id)){let joint=jnorm(j.map(r=>r.map((x,c)=>x*E[c]))),ma=margins(joint);for(let c=0;c<C;c++){eq(post[c],ma.ctx[c],"bank marginal");if(ck)ck.bankMarginal++}
   mm=ma.model;mi=0;for(let i=0;i<J;i++)for(let c=0;c<C;c++){let x=joint[i][c];if(x>0)mi+=x*Math.log(x/(ma.model[i]*ma.ctx[c]))}assert(mi>=-1e-10,"MI");mi=Math.max(0,mi);
   if(id==="P"){joint=ma.model.map(x=>ma.ctx.map(y=>x*y));if(ck){let a=margins(joint);for(let i=0;i<J;i++){eq(a.model[i],mm[i],"projection model");ck.projection++}for(let c=0;c<C;c++){eq(a.ctx[c],post[c],"projection context");ck.projection++}}}st.joint=joint;terms+=J*C;tv=(.95-s)*(1-mm[model]);
  }else if(id==="D"){if(t){let xi=st.w.map((x,i)=>A[i].map((a,j)=>x*a*E[j])),z=sum(xi.map(sum)),inc=0;assert(z>0,"xi");for(let i=0;i<C;i++)for(let j=0;j<C;j++){let a=xi[i][j]/z;st.counts[i][j]+=a;inc+=a}eq(inc,1,"xi total");if(ck)ck.dirichlet++;terms+=C*C;}let a=mat(s,model);tv=mean(st.counts.map((r,i)=>.5*sum(norm(r).map((v,j)=>Math.abs(v-a[i][j])))))}
  else if(id==="A")tv=(.95-s)*(1-1/J);else if(id==="O")tv=0;else if(id==="U"){let a=mat(s,model);tv=mean(a.map((r,i)=>.5*sum(r.map((v,j)=>Math.abs(v-(s*Number(i===j)+(1-s)/C))))))}
  st.w=post;let a=act(p),po=posterior(truthPrior(z,LAM),l),v=expected(po,a),o=expected(po,act(po));assert(v<=o+2e-12,"oracle");
  return[tr,a,v,realized(h,a),Number(a===h),o,pick(pre),pre[z],post[z],mm?mm[model]:null,mm?Number(pick(mm)===model):null,tv,mi,terms]
 }
 function family(seed,audit=false){let rr=rng(seed),s=seed%2?.50:.25,e=eps[Math.floor(rr()*eps.length)],model=Math.floor(rr()*J),z=Math.floor(rr()*C),m=make(e),path=[];
  for(let t=0;t<Tn;t++){if(t){let u=rr();if(u>=s){if(u<.95)z=(z+ds[model])%C;else z=Math.floor(rr()*C)}}path.push([z,4*draw(truthPrior(z,LAM),rr())+Math.floor(rr()*4)])}
  let st=Object.fromEntries(ids.map(a=>[a,state(s)])),streams=[rng(seed+0x10000000),rng(seed+0x20000000),rng(seed+0x30000000)],ck=audit?{counts:0,likelihood:0,bankTransition:0,bankMarginal:0,projection:0,dirichlet:0}:null,episodes=[];
  for(let t=0;t<Tn;t++){let [z,h]=path[t],ob=streams.map(r=>physical(m,r,h,ck));episodes.push([z,h,ids.map(a=>run(m,a,st[a],s,model,z,h,t,ob[a==="B1"?1:a==="B2"?2:0],ck))])}return{seed,s,e,model,episodes,checks:ck}
 }
 function shard(co,start,n){assert(["dev","cal","audit"].includes(co),"cohort");let b=co==="dev"?211001:co==="cal"?212001:210001;return Array.from({length:n},(_,i)=>family(b+start+i,co==="audit"))}
 function root(r){let es=r.episodes.slice(burn),avg=(i,j)=>es[0][2][i][j]===null?null:mean(es.map(x=>x[2][i][j])),out=Object.fromEntries(ids.map((a,i)=>[a,{expected:avg(i,2),reward:avg(i,3),exact:avg(i,4),oracle:avg(i,5),map:mean(es.map(x=>Number(x[2][i][6]===x[0]))),mass:avg(i,7),postMass:avg(i,8),modelMass:avg(i,9),modelMAP:avg(i,10),tv:avg(i,11),mi:avg(i,12),terms:avg(i,13),lastModelMass:r.episodes.at(-1)[2][i][9],lastModelMAP:r.episodes.at(-1)[2][i][10]}]));
  let bins=[0,10,20,30].map(start=>Object.fromEntries(ids.map((a,i)=>{let x=r.episodes.slice(start,start+10);return[a,{expected:mean(x.map(e=>e[2][i][2])),modelMass:x[0][2][i][9]===null?null:mean(x.map(e=>e[2][i][9])),modelMAP:x[0][2][i][10]===null?null:mean(x.map(e=>e[2][i][10]))}]})));
  let switches=[false,true].map(sw=>{let x=es.filter((e,i)=>(e[0]!==r.episodes[i+burn-1][0])===sw);return{n:x.length,sums:Object.fromEntries(ids.map((a,i)=>[a,sum(x.map(e=>e[2][i][2]))]))}});return{seed:r.seed,s:r.s,e:r.e,model:r.model,out,bins,switches}}
 function independent(rows){let ck={roots:0,episodes:0,queries:0,actions:0,bankReplay:0};for(let r of rows){ck.roots++;let m=make(r.e),st=Object.fromEntries(["B","P"].map(a=>[a,Array.from({length:J},()=>Array(C).fill(1/(J*C)))]));
   for(let t=0;t<Tn;t++){let [z,h,aa]=r.episodes[t];ck.episodes++;for(let i=0;i<ids.length;i++){let a=aa[i];assert(a[0].length===8,"dose");for(let v of a[0]){assert(Number.isInteger(v)&&v>=0&&v<68*17,"query");ck.queries++}
    let l=norm(Array.from({length:H},(_,h)=>a[0].reduce((v,x)=>{let q=m.qs[Math.floor(x/17)];return v*q.l[q.cls[h]][x%17]},1))),p=posterior(truthPrior(z,LAM),l),v=a[1];assert(Number.isInteger(v)&&v>=0&&v<H,"action");let payoff=b=>{let c=b>>2,s=b&3,x=0;for(let k=0;k<4;k++)x+=p[4*c+k]*(sgA[s]*sgA[k]+sgB[s]*sgB[k]);return .5+.1875*x},o=Math.max(...Array.from({length:H},(_,j)=>payoff(j)));eq(payoff(v),a[2],"expected");eq(realized(h,v),a[3],"realized");assert(a[4]===Number(h===v),"exact");eq(o,a[5],"oracle");assert(a[2]<=o+2e-12,"bound");ck.actions++;
    let id=ids[i];if(r.checks&&(id==="B"||id==="P")){let old=st[id],pr=old.map((w,j)=>t?dense(w,mat(r.s,j)):w),pre=margins(pr).ctx,E=Array.from({length:C},(_,c)=>sum(l.map((x,h)=>x*truthPrior(c,LAM)[h>>2]))),post=jnorm(pr.map(row=>row.map((x,c)=>x*E[c]))),ma=margins(post);eq(pre[z],a[7],"bank pre");assert(pick(pre)===a[6],"bank MAP");eq(ma.ctx[z],a[8],"bank post");eq(ma.model[r.model],a[9],"bank model");assert(Number(pick(ma.model)===r.model)===a[10],"model MAP");st[id]=id==="P"?ma.model.map(x=>ma.ctx.map(y=>x*y)):post;ck.bankReplay++}
   }}
  }return ck}
 function encode(rows){return JSON.stringify({schema:"sw21-v1",ids,fields,rows})+"\n"}
 function decode(s){let r=JSON.parse(s);assert(r.schema==="sw21-v1"&&JSON.stringify(r.ids)===JSON.stringify(ids)&&JSON.stringify(r.fields)===JSON.stringify(fields),"schema");return r.rows}
 function summarize(dev,cal){
  const specs=[["B","P"],["B","D"],["B","A"],["B","U"],["B","O"],["B","K"],["P","A"],["D","A"]],diff=(r,a,b)=>r.out[a].expected-r.out[b].expected,sh=r=>["B1","B2"].map(a=>diff(r,a,"B")),external=Math.max(...cal.flatMap(r=>sh(r).map(Math.abs))),frac=x=>`${Math.round(x*1e9)}/1000000000`;
  function stats(rows){let keys=Object.keys(rows[0].out.B);return{arms:Object.fromEntries(ids.map(a=>[a,Object.fromEntries(keys.map(k=>[k,rows[0].out[a][k]===null?null:mean(rows.map(r=>r.out[a][k]))]))])),bins:[0,1,2,3].map(i=>Object.fromEntries(ids.map(a=>[a,Object.fromEntries(Object.keys(rows[0].bins[i][a]).map(k=>[k,rows[0].bins[i][a][k]===null?null:mean(rows.map(r=>r.bins[i][a][k]))]))]))),switches:[0,1].map(i=>{let n=sum(rows.map(r=>r.switches[i].n));return{n,arms:Object.fromEntries(ids.map(a=>[a,n?sum(rows.map(r=>r.switches[i].sums[a]))/n:null]))}})}}
  function effects(rows){return Object.fromEntries(specs.map(([a,b])=>{let v=rows.map(r=>diff(r,a,b));return[a+"-"+b,{mean:mean(v),wins:v.filter(x=>x>1e-12).length,ties:v.filter(x=>Math.abs(x)<=1e-12).length,losses:v.filter(x=>x< -1e-12).length}]}))}
  const pilot={schema_version:1,experiment_id:"SW-ROTATE-21",independent_unit:"recurring-transition procedural family; generator independence unaudited",alpha:"0.05",scientific_min_effect:"0.08",target_effect:"0.15",measurement_resolution:"0.000001",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:8,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:false,external_sham_floor:frac(external),external_sham_source:"64 separate calibration families; maximum absolute exact-bank tape resampling effect on identical context/code path; independence unaudited",pilot:dev.map(r=>({unit_id:String(r.seed),paired_effect:frac(diff(r,"B","P")),sham_effects:sh(r).map(frac)}))};
  return{summary:{dev:stats(dev),cal:stats(cal),effects:effects(dev),calEffects:effects(cal),external,strata:Object.fromEntries([.25,.5].map(s=>[s,stats(dev.filter(r=>r.s===s))])),noise:Object.fromEntries(eps.map(e=>[e,stats(dev.filter(r=>r.e===e))]))},pilot}
 }
 return{shard,root,independent,encode,decode,summarize,ids,fields};

}
if(require.main===module){const [co,start,count]=process.argv.slice(2),lib=library();process.stdout.write(lib.encode(lib.shard(co,+start,+count)));}
module.exports=library;
