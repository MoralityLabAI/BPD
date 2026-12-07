function pilot(){
  "use strict";
  const T=14,E=40,N=48,B=32,D=24,STEPS=24,ROOTS=8;
  function assert(x,m){if(!x)throw Error(m);}
  function rng(seed){let x=seed>>>0;return ()=>{x=(x+0x6D2B79F5)>>>0;let t=x;t=Math.imul(t^(t>>>15),t|1);t^=t+Math.imul(t^(t>>>7),t|61);return ((t^(t>>>14))>>>0)/4294967296;};}
  function int(r,n){return Math.floor(r()*n);}
  function sign(r){return r()<.5?-1:1;}
  function dot(a,b){return a.reduce((v,x,i)=>v+x*b[i],0);}
  function graph(d,s,p){let edges=[],next=2;
    function path(k,w){let u=0;for(let j=1;j<=k;j++){let v=j===k?1:next++;edges.push([u,v,j===k?w:1]);u=v;}}
    path(d,p);path(s,1);path(s,-1);
    // Disconnected padding keeps the dense edge-scan budget identical.
    while(edges.length<E)edges.push([46,47,1]);
    assert(next<=46&&edges.length===E,"capacity");
    return {edges,d,s,p};
  }
  function profile(g){let a=Array(N).fill(0),v=[0];a[1]=1;
    for(let k=1;k<=T;k++){let b=Array(N).fill(0);for(const [u,w,c] of g.edges)b[u]+=c*a[w];v.push(v[k-1]+b[0]);b[0]=0;a=b;}
    return v;
  }
  function forward(g,z,cut=T,delta=0){let h=Array(N).fill(0);h[0]=z+(cut===T?delta:0);
    for(let t=1;t<=T;t++){let b=Array(N).fill(0);for(const [u,v,c] of g.edges)b[v]+=c*h[u];b[0]=z+(t>=T-cut?delta:0);h=b;}
    return h[1];
  }
  function shortest(g){let q=[0],dist=Array(N).fill(Infinity);dist[0]=0;for(let i=0;i<q.length;i++)for(const [u,v] of g.edges)if(u===q[i]&&dist[v]===Infinity){dist[v]=dist[u]+1;q.push(v);}return dist[1];}
  let checks=0,maxError=0;
  for(let d=2;d<=T;d++)for(let s=1;s<d;s++)for(const p of [-1,1]){
    const g=graph(d,s,p),v=profile(g);assert(shortest(g)===s,"shortest");
    for(let k=0;k<=T;k++){let expected=k>=d?p:0;assert(v[k]===expected,"signed horizon");
      let fd=(forward(g,.3,k,1e-4)-forward(g,.3,k,-1e-4))/(2e-4);
      maxError=Math.max(maxError,Math.abs(fd-v[k]));assert(Math.abs(fd-v[k])<1e-8,"finite difference");checks++;}
    assert(Math.abs(forward(g,.3)-p*.3)<1e-10,"forward");
  }
  function example(r,truth,lo,hi){
    const d=lo+int(r,hi-lo+1),s=1+int(r,d-1),p=sign(r),g=graph(d,s,p);
    const x=Array.from({length:D},()=>sign(r));
    const gain=profile(g),y=p*dot(x,truth)>=0?1:-1;
    return {x,y,g,gain,priority:r(),shortest:shortest(g)};
  }
  function allocate(batch,mode,r){
    if(mode==="full")return batch.map(()=>T);
    if(mode==="fixed")return batch.map(()=>4);
    const order=batch.map((ex,i)=>({i,priority:ex.priority,cost:mode==="topology"?ex.shortest:ex.gain.findIndex(z=>Math.abs(z)>1e-9)})).sort((a,b)=>a.cost-b.cost||a.priority-b.priority);
    let h=batch.map(()=>0),remaining=B*4;
    for(const a of order)if(a.cost<=remaining){h[a.i]=a.cost;remaining-=a.cost;}
    // Spend any residual budget deterministically without crossing the per-example cap.
    for(const a of order){let n=Math.min(T-h[a.i],remaining);h[a.i]+=n;remaining-=n;}
    assert(remaining===0&&h.reduce((a,b)=>a+b,0)===B*4,"budget");
    if(mode==="shuffled")for(let i=h.length-1;i>0;i--){let j=int(r,i+1);[h[i],h[j]]=[h[j],h[i]];}
    return h;
  }
  function evaluate(w,rows){let hit=0;for(const e of rows){let z=e.gain[T]*dot(w,e.x);if((z>=0?1:-1)===e.y)hit++;}return hit/rows.length;}
  const modes=["fixed","topology","shuffled","signed","full"],results=[];
  for(let root=0;root<ROOTS;root++){
    const r=rng(50109+root),truth=Array.from({length:D},()=>r()*2-1);
    const train=Array.from({length:STEPS},()=>Array.from({length:B},()=>example(r,truth,2,8)));
    const iid=Array.from({length:512},()=>example(r,truth,2,8));
    const ood=Array.from({length:512},()=>example(r,truth,9,14));
    for(const mode of modes){
      let w=Array(D).fill(0),rounds=0,credited=0,profileScans=0;
      let sh=rng(31011+root);
      for(const batch of train){
        const h=allocate(batch,mode,sh),grad=Array(D).fill(0);
        for(let i=0;i<B;i++){
          const e=batch[i],k=h[i],z=forward(e.g,dot(w,e.x)),a=e.gain[k];
          assert(Math.abs(z-e.gain[T]*dot(w,e.x))<1e-9,"forward parity");
          rounds+=k;if(a!==0)credited++;
          const scalar=-e.y*a/(1+Math.exp(Math.max(-60,Math.min(60,e.y*z))));
          for(let j=0;j<D;j++)grad[j]+=scalar*e.x[j]/B;
          if(mode==="signed"||mode==="shuffled")profileScans+=E*T;
          // Charged upper bound: full edge scan per discovered vertex.
          if(mode==="topology")profileScans+=E*N;
        }
        for(let j=0;j<D;j++)w[j]-=.35*grad[j];
      }
      results.push({root,mode,rounds,credited,forward_edge_scans:STEPS*B*T*E,backward_edge_scan_budget:rounds*E,profiling_edge_scan_upper_bound:profileScans,iid:evaluate(w,iid),ood:evaluate(w,ood)});
    }
  }
  const means={};
  for(const m of modes){const rows=results.filter(x=>x.mode===m);means[m]={};for(const k of ["rounds","credited","forward_edge_scans","backward_edge_scan_budget","profiling_edge_scan_upper_bound","iid","ood"])means[m][k]=rows.reduce((a,b)=>a+b[k],0)/ROOTS;}
  const paired={};for(const m of ["fixed","topology","shuffled","full"]){const ds=results.filter(x=>x.mode==="signed").map(x=>x.ood-results.find(y=>y.root===x.root&&y.mode===m).ood);paired[m]={mean:ds.reduce((a,b)=>a+b,0)/ROOTS,wins:ds.filter(d=>d>0).length,ties:ds.filter(d=>d===0).length,root_deltas:ds};}
  return {schema:"TRMP-GYM-01A/v1",scope:"constructed signed linear message-passing fixture; learned source encoder only; no native TRMP or BPD fit",config:{T,E,N,B,D,STEPS,ROOTS,train_depth:[2,8],ood_depth:[9,14],eval_per_split:512},checks:{finite_difference_cases:checks,max_abs_error:maxError},means,paired,results};
}

console.log(JSON.stringify(pilot(), null, 2));
