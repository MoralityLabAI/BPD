function pilotB(){
 "use strict";
 const T=14,E=40,N=48,B=32,D=24,STEPS=24,ROOTS=8;
 function assert(x,m){if(!x)throw Error(m);}
 function rng(seed){let x=seed>>>0;return ()=>{x=(x+0x6D2B79F5)>>>0;let t=x;t=Math.imul(t^(t>>>15),t|1);t^=t+Math.imul(t^(t>>>7),t|61);return ((t^(t>>>14))>>>0)/4294967296;};}
 function int(r,n){return Math.floor(r()*n);}
 function sign(r){return r()<.5?-1:1;}
 function dot(a,b){return a.reduce((v,x,i)=>v+x*b[i],0);}
 function graph(d,s,p,kind="cancel"){let edges=[],next=2;
   function path(k,w){let u=0;for(let j=1;j<=k;j++){let v=j===k?1:next++;edges.push([u,v,j===k?w:1]);u=v;}}
   path(d,p);path(s,1);path(s,kind==="cancel"?-1:1);
   while(edges.length<E)edges.push([46,47,1]);assert(next<=46&&edges.length===E,"capacity");
   return edges;
 }
 function reverse(edges,k){let a=Array(N).fill(0),v=0;a[1]=1;
   for(let t=0;t<k;t++){let b=Array(N).fill(0);for(const [u,w,c] of edges)b[u]+=c*a[w];v+=b[0];b[0]=0;a=b;}
   return v;
 }
 function forward(edges,z){let h=Array(N).fill(0);h[0]=z;
   for(let t=0;t<T;t++){let b=Array(N).fill(0);for(const [u,v,c] of edges)b[v]+=c*h[u];b[0]=z;h=b;}return h[1];
 }
 // Count construction and each edge examined by a nonzero frontier.
 // The frontier is signed and cancellation takes place before expansion.
 function sparse(edges){let adj=Array.from({length:N},()=>[]),scans=0;
   for(const [u,v,c] of edges){adj[u].push([v,c]);scans++;}
   let a=new Map([[0,1]]),sum=0,gain=[0];
   for(let t=1;t<=T;t++){let b=new Map();
     for(const [u,w] of a)if(w!==0)for(const [v,c] of adj[u]){scans++;b.set(v,(b.get(v)||0)+w*c);}
     sum+=b.get(1)||0;gain.push(sum);b.delete(1);a=b;
   }return {gain,scans,first:gain.findIndex(x=>x!==0)};
 }
 let checks=0,scanMin=Infinity,scanMax=0;
 for(let d=2;d<=T;d++)for(let s=1;s<d;s++)for(const p of [-1,1])for(const kind of ["cancel","reinforce"]){
   let e=graph(d,s,p,kind),f=sparse(e);for(let k=0;k<=T;k++){assert(f.gain[k]===reverse(e,k),"sparse/dense parity");checks++;}
   scanMin=Math.min(scanMin,f.scans);scanMax=Math.max(scanMax,f.scans);
 }
 function example(r,truth,lo,hi,kind){
   let d=lo+int(r,hi-lo+1),s=1+int(r,d-1),p=sign(r),e=graph(d,s,p,kind),x=Array.from({length:D},()=>sign(r));
   // Teacher from fixture definition, independent of profiler implementation.
   let gain=p+(kind==="reinforce"?2:0),y=gain*dot(x,truth)>=0?1:-1;
   return {e,x,y,priority:r(),gain};
 }
 function select(rows,mode,r){
   const limit=B*4*E;
   if(mode==="full")return {h:rows.map(()=>T),prof:0};
   if(mode==="fixed")return {h:rows.map(()=>4),prof:0};
   let prof=0;
   let order=rows.map((row,i)=>{
     if(mode==="random"){return {i,cost:6,p:r()};}
     const f=sparse(row.e);prof+=f.scans;return {i,cost:f.first,p:row.priority};
   }).sort((a,b)=>a.cost-b.cost||a.p-b.p);
   let remaining=Math.floor((limit-prof)/E),h=rows.map(()=>0);assert(remaining>=0,"profiling budget");
   for(const q of order)if(q.cost>0&&q.cost<=remaining){h[q.i]=q.cost;remaining-=q.cost;}
   for(const q of order){let n=Math.min(remaining,T-h[q.i]);h[q.i]+=n;remaining-=n;}
   assert(remaining===0,"allocation");
   if(mode==="shuffle")for(let i=h.length-1;i>0;i--){let j=int(r,i+1);[h[i],h[j]]=[h[j],h[i]];}
   assert(prof+E*h.reduce((a,b)=>a+b,0)<=limit,"charged cap");return {h,prof};
 }
 function evaluate(w,rows){let hit=0;for(const e of rows){let z=forward(e.e,dot(w,e.x));if((z>=0?1:-1)===e.y)hit++;}return hit/rows.length;}
 const modes=["fixed","random","shuffle","sparse","full"],results=[];
 for(const kind of ["cancel","reinforce"]){
   for(let root=0;root<ROOTS;root++){
     let r=rng(60109+root),truth=Array.from({length:D},()=>r()*2-1);
     let train=Array.from({length:STEPS},()=>Array.from({length:B},()=>example(r,truth,2,8,kind)));
     let iid=Array.from({length:512},()=>example(r,truth,2,8,kind)),ood=Array.from({length:512},()=>example(r,truth,9,14,kind));
     for(const mode of modes){let w=Array(D).fill(0),rounds=0,prof=0,credited=0,opposite=0,sh=rng(41011+root);
       for(const batch of train){
         let sel=select(batch,mode,sh),grad=Array(D).fill(0);prof+=sel.prof;
         for(let i=0;i<B;i++){let row=batch[i],k=sel.h[i],z=forward(row.e,dot(w,row.x)),a=reverse(row.e,k);
           rounds+=k;if(a!==0)credited++;if(a*row.gain<0)opposite++;
           let scalar=-row.y*a/(1+Math.exp(Math.max(-60,Math.min(60,row.y*z))));
           for(let j=0;j<D;j++)grad[j]+=scalar*row.x[j]/B;
         }
         for(let j=0;j<D;j++)w[j]-=.35*grad[j];
       }
       const back=rounds*E,forwardScans=STEPS*B*T*E;
       results.push({kind,root,mode,credited,opposite,rounds,profiler_edge_scans:prof,backward_edge_scans:back,forward_edge_scans:forwardScans,charged_total:prof+back+forwardScans,iid:evaluate(w,iid),ood:evaluate(w,ood)});
     }
   }
 }
 const means={},paired={};for(const kind of ["cancel","reinforce"]){means[kind]={};paired[kind]={};for(const mode of modes){let rows=results.filter(x=>x.kind===kind&&x.mode===mode),m={};for(const k of ["credited","opposite","rounds","profiler_edge_scans","backward_edge_scans","forward_edge_scans","charged_total","iid","ood"])m[k]=rows.reduce((a,b)=>a+b[k],0)/ROOTS;means[kind][mode]=m;
 if(mode!=="sparse"){let ds=results.filter(x=>x.kind===kind&&x.mode==="sparse").map(x=>x.ood-results.find(y=>y.root===x.root&&y.kind===kind&&y.mode===mode).ood);paired[kind][mode]={mean:ds.reduce((a,b)=>a+b,0)/ROOTS,wins:ds.filter(d=>d>0).length,ties:ds.filter(d=>d===0).length,root_deltas:ds};}
 }}
 return {schema:"TRMP-GYM-01B/v1",scope:"constructed linear fixed-operator graph; source encoder fit; explicit truncated reverse; sparse profiling charged; no native TRMP or BPD",config:{T,E,N,B,D,STEPS,ROOTS,train_depth:[2,8],ood_depth:[9,14],eval_per_split:512},checks:{sparse_dense_parity:checks,profiler_scan_min:scanMin,profiler_scan_max:scanMax},means,paired,results};
}

console.log(JSON.stringify(pilotB(), null, 2));
