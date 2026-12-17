"use strict";
function library(){
 const T=.75,N=16,eps=[0,1/16,1/8],sgA=[1,1,-1,-1],sgB=[1,-1,1,-1],assert=(c,m)=>{if(!c)throw Error(m)},mean=a=>a.reduce((s,x)=>s+x,0)/a.length,close=(a,b)=>Math.abs(a-b)<2e-10;
 const configs={tiny:[2,2,12,8,161001,162001],small:[4,8,26,16,163001,164001]},arms={tiny:["V","T1","T2","T3","R","L","S1","S2"],small:["V","T1","T2","R","S1","S2"]};
 function rng(s){return()=>{s=(s+0x6D2B79F5)|0;let t=Math.imul(s^(s>>>15),1|s);t^=t+Math.imul(t^(t>>>7),61|t);return((t^(t>>>14))>>>0)/4294967296}}
 function shuffle(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
 function bin(u){let c=1;const a=[];for(let k=0;k<=N;k++){a.push(c*((1+u)/2)**k*((1-u)/2)**(N-k));c=c*(N-k)/(k+1)}assert(close(a.reduce((s,x)=>s+x,0),1),"binomial");return a}
 function work(){return{visits:0,affectedCellTerms:0,outcomeTerms:0,hypotheses:0,simulated:0,drawTerms:0,exactNodes:0}}
 function make(G,K,d,e){
  const C=G*K,H=4*C,qs=[],cores=[],mu=[T*T*(1-2*e)**2,T*(1-2*e)**4],ls=mu.map(x=>[bin(0),bin(x),bin(-x)]);
  for(let a=2*G;a<d-2;a++)for(let b=a+1;b<d-2;b++)for(let c=b+1;c<d-2;c++)if(cores.length<K)cores.push([a,b,c]);
  function add(g,c,bits,side){const type=c<0?0:1,cells=c<0?Array.from({length:K},(_,i)=>g*K+i):[c],sign=c<0?[1,-1,-1,1]:side?sgB:sgA,set=new Set(cells),cls=Array.from({length:H},(_,h)=>set.has(h>>2)?(sign[h&3]>0?1:2):0);qs.push({g,c,bits,type,cells,sign,set,cls,l:ls[type]})}
  for(let g=0;g<G;g++)add(g,-1,[2*g,2*g+1],0);
  for(let c=0;c<C;c++){let g=Math.floor(c/K),core=cores[c%K];add(g,c,[...core,2*g],0);add(g,c,[...core,2*g+1],1)}
  assert(new Set(qs.map(q=>q.bits.slice().sort((a,b)=>a-b).join(","))).size===qs.length,"distinct roster");
  return{G,K,C,H,d,e,qs,mu,order:qs.map((_,i)=>i)};
 }
 const sum=p=>p.reduce((s,x)=>s+x,0),prior=m=>new Float64Array(m.H).fill(1/m.H);
 function signed(p,c){const i=4*c,x=p[i],y=p[i+1],z=p[i+2],u=p[i+3];return [x+y-z-u,x-y+z-u]}
 function mass(p,c){const i=4*c,x=p[i],y=p[i+1],z=p[i+2],u=p[i+3];return Math.abs(x+y-z-u)+Math.abs(x-y+z-u)}
 function term(m,p){let b=0;for(let c=0;c<m.C;c++)b=Math.max(b,mass(p,c));return b}
 function decision(m,p){let c=0,b=-1;for(let j=0;j<m.C;j++){let v=mass(p,j);if(v>b+1e-12){c=j;b=v}}return{cell:c,signs:signed(p,c).map(x=>x< -1e-12?-1:1),value:.5+T*b/4}}
 function child(m,p,id,k,w){let q=m.qs[id],v=new Float64Array(m.H);for(let h=0;h<m.H;h++)v[h]=p[h]*q.l[q.cls[h]][k];if(w)w.hypotheses+=m.H;return v}
 function norm(p){let z=sum(p);assert(z>0&&Number.isFinite(z),"normalizer");for(let i=0;i<p.length;i++)p[i]/=z;return p}
 function reps(m,hist){const gs=new Set(),cs=new Set();for(let id of hist){let q=m.qs[id];gs.add(q.g);if(q.c>=0)cs.add(q.c)}for(let g=0;g<m.G;g++)if(!gs.has(g)){gs.add(g);break}let out=[];for(let g of gs){out.push(g);let untouched=false;for(let k=0;k<m.K;k++){let c=g*m.K+k;if(cs.has(c))out.push(m.G+2*c,m.G+2*c+1);else if(!untouched){out.push(m.G+2*c);untouched=true}}}return out.sort((a,b)=>a-b)}
 function orbit(m,id,hist){const gs=new Set(),cs=new Set();for(let j of hist){let q=m.qs[j];gs.add(q.g);if(q.c>=0)cs.add(q.c)}let q=m.qs[id],g=q.g;if(!gs.has(g)){for(g=0;gs.has(g);g++);return q.type?m.G+2*g*m.K:g}if(!q.type||cs.has(q.c))return id;let c=g*m.K;while(cs.has(c))c++;return m.G+2*c}
 function variance(m,p,w){let z=sum(p),v=new Float64Array(m.qs.length);for(let id of m.order){let q=m.qs[id],a=0,b=0;for(let c of q.cells)for(let h=0;h<4;h++){let x=p[4*c+h];a+=x;b+=q.sign[h]*x}v[id]=m.mu[q.type]**2*(a/z-(b/z)**2);if(w){w.visits++;w.affectedCellTerms+=q.cells.length}}return v}
 function pick(v,ids,tol=1e-12){let b=ids[0];for(let id of ids)if(v[id]>v[b]+tol)b=id;return b}
 function oneAll(m,p,ids,w){
  const cm=Array.from({length:m.C},(_,c)=>mass(p,c)),gm=new Float64Array(m.G);let best=-1,next=-1,imax=-1;
  for(let c=0;c<m.C;c++){let v=cm[c];gm[Math.floor(c/m.K)]=Math.max(gm[Math.floor(c/m.K)],v);if(v>best){next=best;best=v;imax=c}else next=Math.max(next,v)}
  const outside=Array.from({length:m.G},(_,g)=>Math.max(0,...gm.filter((_,j)=>j!==g))),out=new Float64Array(m.qs.length);
  for(let id of ids){let q=m.qs[id],base=q.type?(q.c===imax?next:best):outside[q.g],s=0,l=q.l;
   for(let k=0;k<=N;k++){let b=base*l[0][k],lp=l[1][k],lm=l[2][k];
    for(let c of q.cells){let i=4*c,x=p[i]*(q.sign[0]>0?lp:lm),y=p[i+1]*(q.sign[1]>0?lp:lm),z=p[i+2]*(q.sign[2]>0?lp:lm),u=p[i+3]*(q.sign[3]>0?lp:lm);b=Math.max(b,Math.abs(x+y-z-u)+Math.abs(x-y+z-u))}
    s+=b}
   out[id]=s;if(w){w.visits++;w.outcomeTerms+=17;w.affectedCellTerms+=17*q.cells.length}
  }return out
 }
 function directOne(m,p,id){let s=0;for(let k=0;k<=N;k++)s+=term(m,child(m,p,id,k));return s}
 function opt(m,p,h,hist,w,full=false){if(!h)return term(m,p);if(w)w.exactNodes++;let ids=full?m.order:reps(m,hist);if(h===1){let v=oneAll(m,p,ids,w);return Math.max(...ids.map(id=>v[id]))}
  let b=0;for(let id of ids)b=Math.max(b,first(m,p,h,hist,id,w,full));return b}
 function first(m,p,h,hist,id,w,full=false){if(h===1)return oneAll(m,p,[id],w)[id];if(w)w.visits++;let s=0;for(let k=0;k<=N;k++)s+=opt(m,child(m,p,id,k,w),h-1,[...hist,id],w,full);return s}
 function exact(m,p,h,hist,w,ord){let ids=ord||reps(m,hist),v=h===1?oneAll(m,p,ids,w):new Float64Array(m.qs.length);if(h>1)for(let id of ids)v[id]=first(m,p,h,hist,id,w);return{q:pick(v,ids,1e-12*sum(p)*4/T),v,ids}}
 function evalPolicy(m,p,h,kind){if(!h)return term(m,p);let id=kind==="T1"&&h===1?pick(oneAll(m,p,m.order),m.order,1e-12*sum(p)*4/T):pick(variance(m,p),m.order);
  if(h===1)return directOne(m,p,id);let s=0;for(let k=0;k<=N;k++)s+=evalPolicy(m,child(m,p,id,k),h-1,kind);return s}
 function draw(p,u,w){let a=0;for(let i=0;i<p.length;i++){a+=p[i];if(w)w.drawTerms++;if(u<a||i===p.length-1)return i}}
 function plan(m,p,h,seed,t,w){const v=variance(m,p,w),v0=pick(v,m.order),r=pick(oneAll(m,p,m.order,w),m.order,1e-12*4/T);if(h===1)return r;
  const ids=[...new Set([v0,pick(v,m.order.slice(0,m.G)),pick(v,m.order.slice(m.G)),r])],rr=rng((seed+0x6a09e667+(t+1)*0x9e3779b1)|0);
  const cases=Array.from({length:8},()=>({latent:draw(p,rr(),w),u:Array.from({length:16},()=>rr())})),vals=ids.map(id=>mean(cases.map(s=>{let pp=p,q=id;for(let i=0;i<Math.min(h,3);i++){if(i)q=pick(variance(m,pp,w),m.order);let k=draw(m.qs[q].l[m.qs[q].cls[s.latent]],s.u[i],w);w.simulated++;pp=norm(child(m,pp,q,k,w))}return decision(m,pp).value})));
  let b=pick(vals,ids.map((_,i)=>i));return vals[b]>vals[0]+.01?ids[b]:v0
 }
 function family(label,seed,audit=false){
  let [G,K,d,steps]=configs[label],rr=rng(seed),cell=Math.floor(rr()*G*K),signs=[rr()<.5?1:-1,rr()<.5?1:-1],e=eps[Math.floor(rr()*eps.length)],m=make(G,K,d,e),A=m.qs[G+2*cell].bits,B=m.qs[G+2*cell+1].bits,rows=[],checks={counts:0,posterior:0,oneStep:0,orbit:0,fullH2:0},data={seed,cell,signs,e,arms:{},diag:null};
  const parity=(row,bits)=>bits.reduce((s,i)=>s^row[i],0);
  for(let t=0;t<steps;t++){let batch=[];for(let n=0;n<N;n++){let row=Array.from({length:d},()=>rr()<.5?0:1),a=rr()<(1+T*signs[0])/2?0:1,b=rr()<(1+T*signs[1])/2?0:1;if(parity(row,A)!==a)row[A[3]]^=1;if(parity(row,B)!==b)row[B[3]]^=1;assert(parity(row,A)===a&&parity(row,B)===b,"clean parity");for(let i=0;i<d;i++)if(rr()<e)row[i]^=1;batch.push(row)}rows.push(batch)}
  function count(t,id){let bits=m.qs[id].bits,z=rows[t].reduce((s,row)=>s+1-parity(row,bits),0);if(audit){let direct=rows[t].filter(row=>bits.reduce((s,i)=>s*(row[i]?-1:1),1)===1).length;assert(z===direct,"count");checks.counts++}return z}
  for(let arm of arms[label]){let p=prior(m),hist=[],trace=[],w=work(),ord=arm==="S1"||arm==="S2"?shuffle(m.order,rng(seed+(arm==="S1"?1000000:2000000))):m.order;
   for(let t=0;t<steps;t++){let h=steps-t,q,tail=arm==="T3"?3:arm==="T2"?2:arm==="T1"||arm.startsWith("S")?1:0;
    if(arm==="R")q=exact(m,p,1,hist,w,m.order).q;
    else if(arm==="L")q=plan(m,p,h,seed,t,w);
    else if(h<=tail){let r=exact(m,p,h,hist,w,arm.startsWith("S")?ord:undefined);q=r.q;
     if(h===tail&&tail===(label==="tiny"?3:2)){let best=Math.max(...r.ids.map(id=>r.v[id])),vq=pick(variance(m,p),m.order),vrep=orbit(m,vq,hist),lv=label==="tiny"?plan(m,p,h,seed,t,work()):null,lrep=lv===null?null:orbit(m,lv,hist);let ev=evalPolicy(m,p,h,"V"),et=evalPolicy(m,p,h,"T1");assert(best+2e-10>=Math.max(ev,et)&&best<=2+2e-10,"conditional bounds");
      data.diag={h,optimal:.5+T*best/4,V:.5+T*ev/4,T1:.5+T*et/4,VfirstRegret:T*(best-r.v[vrep])/4,LfirstRegret:lrep===null?null:T*(best-r.v[lrep])/4,first:q,Vfirst:vq,Lfirst:lv,actions:r.ids.length};
     }
    }else q=pick(variance(m,p,w),m.order);
    if(audit){let v=oneAll(m,p,m.order),z=sum(p);for(let j of m.order){assert(close(v[j],directOne(m,p,j)),"one step direct");checks.oneStep++;let k=orbit(m,j,hist);assert(reps(m,hist).includes(k)&&close(v[j],v[k]),"orbit");checks.orbit++}
     if(arm==="T3"&&h===3){assert(close(opt(m,p,2,hist,work()),opt(m,p,2,hist,work(),true)),"full h2");checks.fullH2++}
    }
    const k=count(t,q);p=norm(child(m,p,q,k,w));hist.push(q);trace.push([q,k]);
   }
   if(audit){let pp=prior(m);for(let [q,k] of trace)pp=child(m,pp,q,k);norm(pp);for(let h=0;h<m.H;h++){assert(close(p[h],pp[h]),"posterior direct");checks.posterior++}}
   const a=decision(m,p),z=a.cell===cell?a.signs[0]*signs[0]+a.signs[1]*signs[1]:0;
   data.arms[arm]={trace,cell:a.cell,signs:a.signs,reward:.5+T*z/4,exact:Number(a.cell===cell&&z===2),value:a.value,work:w};
  }
  let prefix=steps-(label==="tiny"?3:2),main=label==="tiny"?"T3":"T2";assert(JSON.stringify(data.arms[main].trace.slice(0,prefix))===JSON.stringify(data.arms.V.trace.slice(0,prefix)),"shared prefix");
  if(audit)data.checks=checks;return data
 }
 function shard(label,co,start,count){const cfg=configs[label],seed=co==="dev"?cfg[4]:co==="cal"?cfg[5]:160001;return Array.from({length:count},(_,i)=>family(label,seed+start+i,co==="audit"))}
 function summarize(dev,cal){
  const delta=(r,a,b)=>r.arms[a].reward-r.arms[b].reward,sh=r=>["S1","S2"].map(a=>delta(r,a,"T1")),frac=x=>`${Math.round(x*16)}/16`,external=Math.max(...cal.tiny.flatMap(r=>sh(r).map(Math.abs)));
  const specs=[["tiny","T3","T1"],["tiny","T3","V"],["tiny","T3","T2"],["tiny","T3","L"],["tiny","T1","V"],["small","T2","T1"],["small","T2","V"],["small","T1","V"]];
  const effects=Object.fromEntries(specs.map(([l,a,b])=>{let x=dev[l].map(r=>delta(r,a,b));return[l+" "+a+"-"+b,{mean:mean(x),wins:x.filter(v=>v>0).length,ties:x.filter(v=>v===0).length,losses:x.filter(v=>v<0).length}]}));
  const stats=rows=>({arms:Object.fromEntries(Object.keys(rows[0].arms).map(a=>[a,{reward:mean(rows.map(r=>r.arms[a].reward)),exact:mean(rows.map(r=>r.arms[a].exact)),work:Object.fromEntries(Object.keys(work()).map(k=>[k,mean(rows.map(r=>r.arms[a].work[k]))]))}])),diag:Object.fromEntries(["optimal","V","T1","VfirstRegret","LfirstRegret","actions"].map(k=>[k,rows[0].diag[k]===null?null:mean(rows.map(r=>r.diag[k]))])),noise:eps.map(e=>{let rr=rows.filter(r=>r.e===e);return{e,n:rr.length,optimal:mean(rr.map(r=>r.diag.optimal)),V:mean(rr.map(r=>r.diag.V)),T1:mean(rr.map(r=>r.diag.T1))}})});
  const pilot={schema_version:1,experiment_id:"SW-ROTATE-16-exact-tail",independent_unit:"procedural active-sampling family; generator independence unaudited",alpha:"0.05",scientific_min_effect:"0.08",target_effect:"0.15",measurement_resolution:"1/16",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:8,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:false,external_sham_floor:frac(external),external_sham_source:"64 separate tiny calibration roots; maximum absolute exact final-query tie-order effect; independence unaudited",pilot:dev.tiny.map(r=>({unit_id:String(r.seed),paired_effect:frac(delta(r,"T3","T1")),sham_effects:sh(r).map(frac)}))};
  return{summary:{dev:Object.fromEntries(Object.entries(dev).map(([l,r])=>[l,stats(r)])),cal:Object.fromEntries(Object.entries(cal).map(([l,r])=>[l,stats(r)])),effects,external},pilot}
 }
 return{shard,summarize};
}
if(require.main===module){const [mode,label,co,start,count]=process.argv.slice(2);if(mode!=="shard")throw Error("shard mode");process.stdout.write(JSON.stringify(library().shard(label,co,+start,+count))+"\n");}
module.exports=library;
