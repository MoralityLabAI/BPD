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

 const acqs=["U","B","F","O","X","H","Z","S1","S2"],pairs={UU:["U","U"],UB:["U","B"],BU:["B","U"],BB:["B","B"],FF:["F","F"],OO:["O","O"],XB:["X","B"],HB:["H","B"],ZU:["Z","U"],S1S1:["S1","S1"],S2S2:["S2","S2"]},labels=Object.keys(pairs),budgets=[4,8];
 function work(){return{visits:0,affectedCells:0,outcomeTerms:0,posteriorEntries:0,realQueries:0}}
 function one(m,p,w){const cm=Array.from({length:C},(_,c)=>sum(signed(p,c).map(Math.abs))),gm=Array(G).fill(0);let best=-1,next=-1,imax=-1;
  for(let c=0;c<C;c++){let x=cm[c],g=Math.floor(c/K);gm[g]=Math.max(gm[g],x);if(x>best){next=best;best=x;imax=c}else next=Math.max(next,x)}
  return m.qs.map((q,j)=>{let base=q.type?(q.cells[0]===imax?next:best):Math.max(0,...gm.filter((_,g)=>g!==j)),s=0;
   for(let k=0;k<=N;k++){let b=base*q.l[0][k];for(let c of q.cells){let i=4*c,v=Array.from({length:4},(_,h)=>p[i+h]*q.l[q.cls[i+h]][k]);b=Math.max(b,Math.abs(v[0]+v[1]-v[2]-v[3])+Math.abs(v[0]-v[1]+v[2]-v[3]))}s+=b}
   if(w){w.visits++;w.affectedCells+=17*q.cells.length;w.outcomeTerms+=17}
   return .5+T/4*s
  })
 }
 function directOne(m,p,j){let q=m.qs[j],v=0;for(let k=0;k<=N;k++){let un=p.map((x,h)=>x*q.l[q.cls[h]][k]),z=sum(un),pp=norm(un);v+=z*expected(pp,act(pp))}return v}
 function targetWorld(m,rr,z,lambda,check){
  const cell=draw(truthPrior(z,lambda),rr()),h=Math.floor(rr()*4),s=[sgA[h],sgB[h]],A=m.qs[G+2*cell].bits,B=m.qs[G+2*cell+1].bits,rows=[];
  const parity=(row,bits)=>bits.reduce((a,i)=>a^row[i],0);
  for(let t=0;t<8;t++){let batch=[];for(let n=0;n<N;n++){let row=Array.from({length:D},()=>rr()<.5?0:1),a=rr()<(1+T*s[0])/2?0:1,b=rr()<(1+T*s[1])/2?0:1;if(parity(row,A)!==a)row[A[3]]^=1;if(parity(row,B)!==b)row[B[3]]^=1;assert(parity(row,A)===a&&parity(row,B)===b,"clean physical");for(let i=0;i<D;i++)if(rr()<m.e)row[i]^=1;batch.push(row)}rows.push(batch)}
  const count=(t,j)=>{let bits=m.qs[j].bits,k=rows[t].reduce((a,row)=>a+1-parity(row,bits),0);if(check){let d=rows[t].filter(row=>bits.reduce((a,i)=>a*(row[i]?-1:1),1)===1).length;assert(k===d,"independent physical count");check.targetCounts++}return k};
  return{latent:4*cell+h,count};
 }
 function trajectory(m,p,env,hybrid,check,firstTarget){let pp=posterior(p,uniform(H)),trace=[],w=work(),prefix={};
  for(let t=0;t<8;t++){let v;if(hybrid&&t===7){v=one(m,pp,w);if(check&&firstTarget)for(let j=0;j<v.length;j++){assert(close(v[j],directOne(m,pp,j),2e-10),"direct immediate reward");check.oneStep++}}
   else{v=variance(m,pp);w.visits+=m.qs.length;w.affectedCells+=m.qs.reduce((s,q)=>s+q.cells.length,0)}
   const q=pick(v),k=env.count(t,q);pp=update(m,pp,q,k);w.posteriorEntries+=H;w.realQueries++;trace.push(17*q+k);
   if(budgets.includes(t+1)){let l=likelihood(m,trace),direct=posterior(p,l);for(let h=0;h<H;h++)assert(close(pp[h],direct[h]),"sequential acquisition posterior");
    if(check){let raw=norm(Array.from({length:H},(_,h)=>trace.reduce((s,x)=>{let q=m.qs[Math.floor(x/17)];return s*q.l[q.cls[h]][x%17]},1)));for(let h=0;h<H;h++){assert(close(raw[h],l[h]),"direct target likelihood");check.targetLikelihood++}}
    prefix[t+1]={l,work:{...w}}
   }
  }
  return{trace,prefix}
 }
 function getPrior(pp,id){return pp.p[id==="H"?"B":id==="Z"?"U":id]}
 function family(seed,audit=false){
  let rr=rng(seed),z=Math.floor(rr()*C),e=eps[Math.floor(rr()*eps.length)],lambda=seed%2?.80:.55,m=make(e),checks=audit?{physicalRows:0,likelihood:0,context:0,targetCounts:0,targetLikelihood:0,oneStep:0,oracleBounds:0}:null;
  let tapes=Array.from({length:3},()=>Array.from({length:12},()=>ep(m,rr,z,lambda,16,checks))),L=tapes.map(t=>t.map(ep=>cellLikelihood(likelihood(m,ep.trace)))),pp=priors(...L,lambda,z,checks),out=Object.fromEntries(budgets.map(b=>[b,Object.fromEntries(labels.map(a=>[a,{expected:0,reward:0,exact:0,oracleReadout:0,favoredGroup:0,favoredCell:0,work:work()}]))])),targets=[];
  for(let i=0;i<8;i++){let env=targetWorld(m,rr,z,lambda,checks),tr=Object.fromEntries(acqs.map(a=>[a,trajectory(m,getPrior(pp,a),env,a==="H"||a==="Z",checks,i===0)])),actions={};
   for(let b of budgets){actions[b]={};for(let label of labels){let [ac,dec]=pairs[label],{l,work:w}=tr[ac].prefix[b],a=act(posterior(getPrior(pp,dec),l)),po=posterior(pp.p.O,l),vo=expected(po,act(po)),v=expected(po,a),st=out[b][label];assert(v<=vo+2e-12,"same-trace oracle ceiling");if(checks)checks.oracleBounds++;
    let qs=tr[ac].trace.slice(0,b).map(x=>Math.floor(x/17)),g=Math.floor(z/K);
    st.expected+=v/8;st.reward+=realized(env.latent,a)/8;st.exact+=Number(env.latent===a)/8;st.oracleReadout+=vo/8;st.favoredGroup+=qs.filter(q=>q<G?q===g:Math.floor(((q-G)>>1)/K)===g).length/(8*b);st.favoredCell+=qs.filter(q=>q>=G&&((q-G)>>1)===z).length/(8*b);for(let k of Object.keys(w))st.work[k]+=w[k]/8;
    actions[b][label]=a
   }}
   targets.push({latent:env.latent,traces:Object.fromEntries(acqs.map(a=>[a,tr[a].trace])),actions});
  }
  let row={seed,z,e,lambda,tapes,targets,context:pp.context,out};if(checks)row.checks=checks;return row
 }
 function shard(co,start,count){let base=co==="dev"?181001:co==="cal"?182001:180001;return Array.from({length:count},(_,i)=>family(base+start+i,co==="audit"))}
 function summarize(dev,cal){
  const get=(r,b,a,k="expected")=>r.out[b][a][k],diff=(r,a,b)=>get(r,8,a)-get(r,8,b),interaction=r=>diff(r,"BB","UB")-diff(r,"BU","UU"),sh=r=>["S1S1","S2S2"].map(a=>diff(r,a,"BB")),external=Math.max(...cal.flatMap(r=>sh(r).map(Math.abs))),frac=x=>`${Math.round(x*1e9)}/1000000000`;
  function stats(rows){return Object.fromEntries(budgets.map(b=>[b,Object.fromEntries(labels.map(a=>[a,{...Object.fromEntries(["expected","reward","exact","oracleReadout","favoredGroup","favoredCell"].map(k=>[k,mean(rows.map(r=>get(r,b,a,k)))])),work:Object.fromEntries(Object.keys(work()).map(k=>[k,mean(rows.map(r=>r.out[b][a].work[k]))]))}]))]))}
  const specs=[["BB-UB",r=>diff(r,"BB","UB")],["BB-UU",r=>diff(r,"BB","UU")],["BU-UU",r=>diff(r,"BU","UU")],["UB-UU",r=>diff(r,"UB","UU")],["interaction",interaction],["BB-FF",r=>diff(r,"BB","FF")],["HB-BB",r=>diff(r,"HB","BB")],["BB-XB",r=>diff(r,"BB","XB")],["HB-ZU",r=>diff(r,"HB","ZU")],["BB-OO",r=>diff(r,"BB","OO")]];
  function effects(rows){return Object.fromEntries(specs.map(([k,fn])=>{let v=rows.map(fn);return[k,{mean:mean(v),wins:v.filter(x=>x>1e-12).length,ties:v.filter(x=>Math.abs(x)<=1e-12).length,losses:v.filter(x=>x< -1e-12).length}]}))}
  const strata=Object.fromEntries([.55,.8].map(l=>[l,{n:dev.filter(r=>r.lambda===l).length,stats:stats(dev.filter(r=>r.lambda===l))[8]}])),noise=Object.fromEntries(eps.map(e=>[e,{n:dev.filter(r=>r.e===e).length,stats:stats(dev.filter(r=>r.e===e))[8]}]));
  const context=Object.fromEntries([["dev",dev],["cal",cal]].map(([k,r])=>[k,Object.fromEntries(["mass","map","factorMass","factorMap"].map(a=>[a,mean(r.map(x=>x.context[a]))]))]));
  const pilot={schema_version:1,experiment_id:"SW-ROTATE-18",independent_unit:"shared-context procedural family; generator independence unaudited",alpha:"0.05",scientific_min_effect:"0.08",target_effect:"0.15",measurement_resolution:"0.000001",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:10,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:false,external_sham_floor:frac(external),external_sham_source:"64 separate calibration families; max absolute matched fresh-history full-controller resampling effect; independence unaudited",pilot:dev.map(r=>({unit_id:String(r.seed),paired_effect:frac(diff(r,"BB","UB")),sham_effects:sh(r).map(frac)}))};
  return{summary:{dev:stats(dev),cal:stats(cal),effects:effects(dev),calEffects:effects(cal),strata,noise,context,external},pilot}
 }
 function independent(rows){
  let checks={roots:0,episodes:0,queries:0,actions:0,scoreFields:0,oracleBounds:0};
  const raw=(m,tr,b)=>norm(Array.from({length:H},(_,h)=>tr.slice(0,b).reduce((s,x)=>{let q=m.qs[Math.floor(x/17)];return s*q.l[q.cls[h]][x%17]},1)));
  function reward(p,a){let c=a>>2,s=a&3,v=0;for(let h=0;h<4;h++)v+=p[4*c+h]*(sgA[h]*sgA[s]+sgB[h]*sgB[s]);return .5+.1875*v}
  for(let r of rows){checks.roots++;let m=make(r.e),truth=truthPrior(r.z,r.lambda);
   assert(r.tapes.length===3&&r.tapes.every(t=>t.length===12)&&r.targets.length===8,"episode count");
   for(let ep of r.tapes.flat()){checks.episodes++;assert(ep.trace.length===16,"history dose");for(let x of ep.trace){assert(Number.isInteger(x)&&x>=0&&x<68*17,"history query");checks.queries++}}
   for(let target of r.targets){checks.episodes++;for(let ac of acqs){let tr=target.traces[ac];assert(tr.length===8,"target dose");for(let x of tr){assert(Number.isInteger(x)&&x>=0&&x<68*17,"target query");checks.queries++}}assert(JSON.stringify(target.traces.H.slice(0,7))===JSON.stringify(target.traces.B.slice(0,7))&&JSON.stringify(target.traces.Z.slice(0,7))===JSON.stringify(target.traces.U.slice(0,7)),"hybrid common prefix")}
   for(let b of budgets){let st=Object.fromEntries(labels.map(a=>[a,{expected:0,reward:0,exact:0,oracleReadout:0,favoredGroup:0,favoredCell:0}]));
    for(let t of r.targets){let p=Object.fromEntries(acqs.map(ac=>[ac,posterior(truth,raw(m,t.traces[ac],b))]));
     let oracle=Object.fromEntries(acqs.map(ac=>[ac,Math.max(...Array.from({length:H},(_,a)=>reward(p[ac],a)))]));
     for(let a of labels){let ac=pairs[a][0],v=t.actions[b][a],s=st[a];assert(Number.isInteger(v)&&v>=0&&v<H,"action");s.expected+=reward(p[ac],v)/8;s.reward+=realized(t.latent,v)/8;s.exact+=Number(t.latent===v)/8;s.oracleReadout+=oracle[ac]/8;
      let qs=t.traces[ac].slice(0,b).map(x=>Math.floor(x/17)),g=Math.floor(r.z/K);s.favoredGroup+=qs.filter(q=>q<G?q===g:Math.floor(((q-G)>>1)/K)===g).length/(8*b);s.favoredCell+=qs.filter(q=>q>=G&&((q-G)>>1)===r.z).length/(8*b);assert(reward(p[ac],v)<=oracle[ac]+2e-12,"direct oracle bound");checks.actions++;checks.oracleBounds++
     }
    }
    for(let a of labels)for(let k of Object.keys(st[a])){assert(close(st[a][k],r.out[b][a][k],2e-10),"independent score "+a+" "+k);checks.scoreFields++}
   }
  }return checks
 }
 return{shard,summarize,independent,labels,acqs,budgets};

}
if(require.main===module){const [co,start,count]=process.argv.slice(2);process.stdout.write(JSON.stringify(library().shard(co,+start,+count))+"\n");}
module.exports=library;
