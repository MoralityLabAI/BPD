"use strict";
function run(){
 const ROOTS=64,D=16,K=4,C=4,V=4,T=16,SH=4,L=.15,SIZES=[8,16,24],NAMES=["learned_block","matched_random_0","matched_random_1","matched_random_2","matched_random_3","random_block_raw","static_learned_prior","current_diagonal","full_solve","delta"];
 function rng(seed){let s=seed>>>0;return ()=>{s^=s<<13;s^=s>>>17;s^=s<<5;return(s>>>0)/4294967296}}
 const dot=(x,y)=>x.reduce((s,v,i)=>s+v*y[i],0),norm=x=>Math.sqrt(dot(x,x)),mul=(x,s)=>x.map(v=>v*s),add=(x,y)=>x.map((v,i)=>v+y[i]),sub=(x,y)=>x.map((v,i)=>v-y[i]),zero=n=>Array(n).fill(0),mat=(n,m)=>Array.from({length:n},()=>zero(m)),unit=x=>mul(x,1/norm(x)),mean=xs=>mul(xs.reduce(add,zero(xs[0].length)),1/xs.length),argmax=x=>x.indexOf(Math.max(...x)),hot=y=>Array.from({length:C},(_,i)=>+(i===y)),logits=(w,x)=>w.map(v=>dot(v,x)),pred=(w,x)=>argmax(logits(w,x)),rand=(n,r)=>unit(Array.from({length:n},()=>2*r()-1));
 let checks=0, maxDose=0,maxResponse=0,maxIdentity=0,minGap=Infinity;
 function check(c,m){if(!c)throw Error(m);checks++}
 function orth(xs){let B=[];for(let v of xs){for(const b of B)v=sub(v,mul(b,dot(b,v)));check(norm(v)>1e-10,"rank");B.push(unit(v))}return B}
 function solve(A,b){let a=A.map((v,i)=>[...v,b[i]]),n=b.length;for(let i=0;i<n;i++){let j=i;for(let k=i+1;k<n;k++)if(Math.abs(a[k][i])>Math.abs(a[j][i]))j=k;[a[i],a[j]]=[a[j],a[i]];let t=a[i][i];check(Math.abs(t)>1e-12,"singular");for(let h=i;h<=n;h++)a[i][h]/=t;for(let k=0;k<n;k++)if(k!==i){t=a[k][i];for(let h=i;h<=n;h++)a[k][h]-=t*a[i][h]}}return a.map(v=>v[n])}
 function gram(xs,n,lambda=0){let A=mat(n,n);for(let i=0;i<n;i++)A[i][i]=lambda;for(const x of xs)for(let i=0;i<n;i++)for(let j=0;j<n;j++)A[i][j]+=x[i]*x[j];return A}
 const project=(B,x)=>B.map(b=>dot(b,x)),lift=(B,y)=>B.reduce((s,b,i)=>add(s,mul(b,y[i])),zero(D)),normal=(v,x)=>mul(v,1/dot(v,x));
 function block(B,G,n,x){let bx=project(B,x),res=Math.max(0,n-G.reduce((s,g,i)=>s+g[i],0))/(D-K);let H=G.map((g,i)=>g.map((v,j)=>v+(i===j?L:0)));let v=add(lift(B,solve(H,bx)),mul(sub(x,lift(B,bx)),1/(L+res)));return normal(v,x)}
 function match(x,v,t){let a=sub(v,mul(x,dot(v,x))),b=sub(t,mul(x,dot(t,x)));check(norm(a)>1e-12,"zero tangent");return add(x,mul(a,norm(b)/norm(a)))}
 function fit(xs,ys){let A=gram(xs,D,.03);return Array.from({length:C},(_,c)=>solve(A,Array.from({length:D},(_,j)=>xs.reduce((s,x,i)=>s+(ys[i]===c?x[j]:0),0))))}
 function edited(w,x,y,v){let d=sub(hot(y),logits(w,x));return w.map((a,i)=>add(a,mul(v,d[i])))}
 function dose(w,b){return Math.sqrt(w.reduce((s,x,i)=>s+dot(sub(x,b[i]),sub(x,b[i])),0))}
 const objective=(v,z)=>L*dot(v,v)+z.reduce((s,x)=>s+dot(v,x)**2,0);
 let rows=[];
 for(let root=0;root<ROOTS;root++){
  let seed=(Math.imul(root+1,0x9e3779b1)^0x4b433033)>>>0,r=rng(seed),train=rng(seed^0x6134ac23),test=rng(seed^0x34a6ce01),sham=rng(seed^0x591b4a92);
  let U=orth(Array.from({length:D},()=>rand(D,r)));
  // Shared hidden anisotropy; fresh context-specific scale changes.
  function entity(q,g){return unit(U.reduce((s,u,i)=>add(s,mul(u,(2*q()-1)*(i<K?3*g[i]:1))),zero(D)))}
  function view(z,q){return unit(add(z,mul(rand(D,q),.22)))}
  const drawG=q=>Array.from({length:K},()=>.6+q()*.8);
  let training=[];
  for(let j=0;j<256;j++){let z=entity(train,drawG(train));training.push(unit(mean(Array.from({length:V},()=>view(z,train)))))}
  let A=gram(training,D),B=orth(Array.from({length:K},()=>rand(D,train)));
  for(let j=0;j<20;j++)B=orth(B.map(b=>A.map(a=>dot(a,b))));
  const prior=gram(training.map(x=>project(B,x)),K);
  let overlap=U.slice(0,K).reduce((s,u)=>s+B.reduce((t,b)=>t+dot(u,b)**2,0),0)/K;
  let randoms=Array.from({length:SH},()=>orth(Array.from({length:K},()=>rand(D,sham))));
  let phases=[];
  for(const n of SIZES){
   let g=drawG(test),z=Array.from({length:n},()=>entity(test,g)),ys=z.map(()=>Math.floor(test()*C)),addresses=z.map(x=>unit(mean(Array.from({length:V},()=>view(x,test))))),Q=z.map(x=>Array.from({length:V},()=>view(x,test))),W=fit(addresses,ys);
   const caches=[B,...randoms].map(b=>addresses.map(x=>project(b,x)));
   let stats=NAMES.map(arm=>({arm,old_correct:0,corrupt:0,recover:0,new_correct:0,dose_sum:0,objective_ratio_sum:0})),before=0;
   for(let t=0;t<T;t++){
    let i=t%n,y=(ys[i]+1+Math.floor(test()*(C-1)))%C,x=view(z[i],test);
    let old=addresses.filter((_,j)=>j!==i),G=gram(old,D,L);
    let full=normal(solve(G,x),x),opt=objective(full,old);
    let dirs=[B,...randoms].map((b,k)=>block(b,gram(caches[k].filter((_,j)=>j!==i),K),n-1,x));
    let staticPrior=prior.map(row=>mul(row,(n-1)/training.length));
    let diagonal=normal(x.map((v,j)=>v/G[j][j]),x);
    let all=[dirs[0],...dirs.slice(1).map(v=>match(x,v,dirs[0])),dirs[1],block(B,staticPrior,n-1,x),diagonal,full,x];
    let models=all.map(v=>edited(W,x,y,v)),d0=dose(models[0],W);
    for(let k=0;k<all.length;k++){
     let v=all[k],w=models[k],obj=objective(v,old),dv=sub(v,full),gap=obj-opt,id=objective(dv,old);
     maxIdentity=Math.max(maxIdentity,Math.abs(gap-id));minGap=Math.min(minGap,gap);
     check(Math.abs(gap-id)<1e-8&&gap>=-1e-9,"exact objective gap identity");
     let d=dose(w,W),e=norm(sub(logits(w,x),hot(y)));maxResponse=Math.max(maxResponse,e);check(e<1e-8,"response");
     if(k>=1&&k<=SH){maxDose=Math.max(maxDose,Math.abs(d-d0));check(Math.abs(d-d0)<1e-8,"dose")}
     stats[k].dose_sum+=d;stats[k].objective_ratio_sum+=obj/opt;
     for(const q of Q[i])stats[k].new_correct+=+(pred(w,q)===y);
    }
    for(let j=0;j<n;j++)if(j!==i)for(const q of Q[j]){
     let a=+(pred(W,q)===ys[j]);before+=a;models.forEach((w,k)=>{let b=+(pred(w,q)===ys[j]);stats[k].old_correct+=b;stats[k].corrupt+=a&&!b?1:0;stats[k].recover+=!a&&b?1:0})
    }
   }
   phases.push({n,old_den:T*(n-1)*V,new_den:T*V,before,stats});
  }
  rows.push({root,seed,overlap,phases});
 }
 let phases=SIZES.map((n,i)=>{let sum=f=>rows.reduce((s,r)=>s+f(r.phases[i]),0);return {n,old_den:sum(x=>x.old_den),new_den:sum(x=>x.new_den),before:sum(x=>x.before),stats:NAMES.map((arm,k)=>({arm,...Object.fromEntries(["old_correct","corrupt","recover","new_correct","dose_sum","objective_ratio_sum"].map(key=>[key,sum(x=>x.stats[k][key])]))}))}});
 return {schema:"KCCL-03/development-v1",roots:ROOTS,D,K,C,lambda:L,trials_per_size:T,mean_top_subspace_overlap:rows.reduce((s,r)=>s+r.overlap,0)/ROOTS,checks,maxDose,maxResponse,maxIdentity,minGap,phases,rows};
}
console.log(JSON.stringify(run(),null,2));
