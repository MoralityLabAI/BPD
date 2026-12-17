// SDA-BPD-03 adaptive geometry DEVELOPMENT registration before scoring.
// 64 distinct roots x local, hidden randomly relabeled quartets, unrestricted
// signed permutation; 128 calibration pairs, 64 calibration-validation pairs,
// 256 fresh training pairs, 64 clean unseen queries. Training labels 20% noise.
// Infer map by ridge regression from calibration only; greedy disjoint quartets,
// then six ordered pairing candidates per quartet selected on calibration-val.
// Final fits all 448 observed pairs from identity, except dense prefix control
// 56 examples (equal leading final-fit pair visits only, not total cost).
// 14 arms; four shuffled calibration-label routing shams fit actual labels
// in final training. Primary hidden learned_block4 minus fixed_block4, +8pp
// minimum, +15pp target, four sham effects vs same fixed baseline, 95/95 floor.
// Other regimes/arms exploratory; confirmation unsealed, not authorized.
// Sparse 128 weights + shared 64-word explicit routing allowance; dense 1024.
// Two factors have 128 forward pair visits, tied depth4 256, dense 1024.
// Routing discovery and calibration selection add training cost. No measured
// CPU-time/heap equality, native BPD or LLM generalization.
// Node >=18: node routing.mjs > routing_full.json
function routingCampaign(){
  const D=32,R=64,C=128,V=64,W=256,Q=64,LR=.65;
  function rng(seed){let x=seed>>>0||1;return()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return(x>>>0)/4294967296;};}
  const ids=Array.from({length:D},(_,i)=>i);
  function dot(a,b){let s=0;for(let i=0;i<a.length;i++)s+=a[i]*b[i];return s;}
  const unit=x=>{const n=Math.sqrt(dot(x,x));return x.map(v=>v/n);};
  const vec=r=>unit(ids.map(()=>2*r()-1));
  const sub=(a,b)=>a.map((x,i)=>x-b[i]);
  const mse=(a,b)=>{const d=sub(a,b);return dot(d,d);};
  function shuffle(a,r){a=a.slice();for(let i=a.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]];}return a;}
  const quartets=order=>Array.from({length:D/4},(_,i)=>order.slice(4*i,4*i+4));
  const fixed=quartets(ids);
  function pair(g,i){const [a,b,c,d]=g;return i===0?[[a,b],[c,d]]:i===1?[[a,c],[b,d]]:[[a,d],[b,c]];}
  function makeTeacher(reg,r){
    if(reg==="unstructured"){
      const p=shuffle(ids,r),s=ids.map(()=>r()<.5?-1:1);return{groups:null,stages:null,f:k=>p.map((j,i)=>s[i]*k[j])};
    }
    const groups=reg==="local"?fixed:quartets(shuffle(ids,r)),first=[],second=[];
    for(const g of groups){const a=Math.floor(r()*3),b=(a+1+Math.floor(r()*2))%3;first.push(...pair(g,a));second.push(...pair(g,b));}
    const stages=[first,second],rotations=stages.map(gs=>gs.map(g=>({g,t:(.45+.85*r())*(r()<.5?-1:1)})));
    function f(k){let z=k.slice();for(const stage of rotations){const y=z.slice();for(const {g:[i,j],t} of stage){const c=Math.cos(t),s=Math.sin(t);y[i]=c*z[i]-s*z[j];y[j]=s*z[i]+c*z[j];}z=y;}return z;}
    return{groups,stages,f};
  }
  // Ridge regression estimates the input/output map from calibration pairs only.
  function mapFit(data){
    const gram=Array.from({length:D},()=>new Float64Array(D)),yx=Array.from({length:D},()=>new Float64Array(D));
    for(const [k,v] of data)for(let i=0;i<D;i++)for(let j=0;j<D;j++){gram[i][j]+=k[i]*k[j];yx[i][j]+=v[i]*k[j];}
    const L=Array.from({length:D},()=>new Float64Array(D));
    for(let i=0;i<D;i++)for(let j=0;j<=i;j++){let s=gram[i][j]+(i===j?.02:0);for(let k=0;k<j;k++)s-=L[i][k]*L[j][k];L[i][j]=i===j?Math.sqrt(s):s/L[j][j];}
    const A=[];
    for(let row=0;row<D;row++){const z=new Float64Array(D),x=new Float64Array(D);for(let i=0;i<D;i++){let s=yx[row][i];for(let j=0;j<i;j++)s-=L[i][j]*z[j];z[i]=s/L[i][i];}for(let i=D-1;i>=0;i--){let s=z[i];for(let j=i+1;j<D;j++)s-=L[j][i]*x[j];x[i]=s/L[i][i];}A.push(x);}
    return A;
  }
  // Capacity-constrained greedy quartet matching: strongest remaining pair,
  // then the two remaining coordinates maximizing total six-edge weight.
  function match(data){
    const a=mapFit(data),s=(i,j)=>a[i][j]**2+a[j][i]**2,left=ids.slice(),groups=[];
    while(left.length){
      let best=-Infinity,p=[];
      for(let i=0;i<left.length;i++)for(let j=i+1;j<left.length;j++){const x=left[i],y=left[j],v=s(x,y);if(v>best){best=v;p=[x,y];}}
      const rest=left.filter(x=>!p.includes(x));best=-Infinity;let q=[];
      for(let i=0;i<rest.length;i++)for(let j=i+1;j<rest.length;j++){const x=rest[i],y=rest[j],v=s(p[0],x)+s(p[0],y)+s(p[1],x)+s(p[1],y)+s(x,y);if(v>best){best=v;q=[x,y];}}
      const g=p.concat(q);if(g.length!==4)throw Error("matching incomplete");groups.push(g);for(const x of g)left.splice(left.indexOf(x),1);
    }
    return groups;
  }
  function model(dim,groups,seq){
    const mats=groups.map(gs=>gs.map(g=>{const n=g.length,a=new Float64Array(n*n);for(let i=0;i<n;i++)a[i*n+i]=1;return a;}));
    function forward(k){const xs=[k];for(const ix of seq){const z=xs[xs.length-1],y=Array(dim).fill(0);for(let h=0;h<groups[ix].length;h++){const g=groups[ix][h],a=mats[ix][h],n=g.length;for(let j=0;j<n;j++)for(let i=0;i<n;i++)y[g[j]]+=a[j*n+i]*z[g[i]];}xs.push(y);}return xs;}
    function train(k,v){const xs=forward(k),grads=mats.map(gs=>gs.map(a=>new Float64Array(a.length)));let d=sub(xs[xs.length-1],v),g2=0;
      for(let l=seq.length-1;l>=0;l--){const ix=seq[l],z=xs[l],dz=Array(dim).fill(0);for(let h=0;h<groups[ix].length;h++){const g=groups[ix][h],a=mats[ix][h],grad=grads[ix][h],n=g.length;for(let j=0;j<n;j++)for(let i=0;i<n;i++){grad[j*n+i]+=d[g[j]]*z[g[i]];dz[g[i]]+=a[j*n+i]*d[g[j]];}}d=dz;}
      for(const gs of grads)for(const a of gs)for(const x of a)g2+=x*x;
      const rate=LR/Math.max(1,Math.sqrt(g2));for(let l=0;l<mats.length;l++)for(let h=0;h<mats[l].length;h++)for(let i=0;i<mats[l][h].length;i++)mats[l][h][i]-=rate*grads[l][h][i];
    }
    return{read:k=>{const a=forward(k);return a[a.length-1];},train};
  }
  // Each quartet chooses among all six distinct ordered pairings using a
  // separate calibration-validation stream. No test keys or teacher routing.
  function select(groups,cal,val){
    const first=[],second=[],choices=[];
    for(const g of groups){
      const local=[0,1,2,3],project=x=>g.map(i=>x[i]),c=cal.map(([k,v])=>[project(k),project(v)]),v=val.map(([k,y])=>[project(k),project(y)]);
      let best=Infinity,choice=[0,1];
      for(let a=0;a<3;a++)for(let b=0;b<3;b++)if(a!==b){
        const m=model(4,[pair(local,a),pair(local,b)],[0,1]);for(const [k,y] of c)m.train(k,y);
        let err=0;for(const [k,y] of v)err+=mse(m.read(k),y);
        if(err<best){best=err;choice=[a,b];}
      }
      first.push(...pair(g,choice[0]));second.push(...pair(g,choice[1]));choices.push(choice);
    }
    return{stages:[first,second],choices};
  }
  const signature=g=>g.slice().sort((a,b)=>a-b).join(",");
  function recallGroups(pred,truth){if(!truth)return null;const t=new Set(truth.map(signature));return pred.filter(g=>t.has(signature(g))).length/truth.length;}
  function recallStages(pred,truth){if(!truth)return null;return (recallGroups(pred[0],truth[0])+recallGroups(pred[1],truth[1]))/2;}
  function world(seed,reg){
    const r=rng(seed),teacher=makeTeacher(reg,r),make=(n,noise)=>Array.from({length:n},()=>{const k=vec(r);return[k,noise&&r()<.20?vec(r):teacher.f(k)];});
    const cal=make(C,true),val=make(V,true),writes=make(W,true),queries=make(Q,false);
    const groups=match(cal),selection=select(groups,cal,val),randomGroups=quartets(shuffle(ids,r));
    const shamGroups=[];
    for(let i=0;i<4;i++){const vs=shuffle(cal.map(x=>x[1]),r);shamGroups.push(match(cal.map((x,j)=>[x[0],vs[j]])));}
    const randomStages=[[],[]];for(const g of groups){const a=Math.floor(r()*3),b=(a+1+Math.floor(r()*2))%3;randomStages[0].push(...pair(g,a));randomStages[1].push(...pair(g,b));}
    const fixedStages=[fixed.flatMap(g=>pair(g,0)),fixed.flatMap(g=>pair(g,1))];
    const train=cal.concat(val,writes);
    const arms=[
      ["dense",[[ids]],[0],train.length],
      ["dense_final_pair_budget",[[ids]],[0],train.length/8],
      ["fixed_block4",[fixed],[0],train.length],
      ["random_block4",[randomGroups],[0],train.length],
      ["learned_block4",[groups],[0],train.length],
      ["fixed_product",fixedStages,[0,1],train.length],
      ["learned_product",selection.stages,[0,1],train.length],
      ["learned_group_random_product",randomStages,[0,1],train.length],
      ["learned_tied_depth4",selection.stages,[0,1,0,1],train.length],
      ["oracle_product",teacher.stages||fixedStages,[0,1],train.length],
      ...shamGroups.map((g,i)=>["sham"+i,[g],[0],train.length])
    ];
    const out={};
    for(const [name,gs,seq,n] of arms){
      const m=model(D,gs,seq);for(let i=0;i<n;i++)m.train(...train[i]);
      let good=0,error=0;const bits=[];
      for(const [k,v] of queries){const e=mse(m.read(k),v),ok=+(e<=.25);if(!Number.isFinite(e))throw Error("nonfinite");good+=ok;error+=e;bits.push(ok);}
      const weights=gs.reduce((s,x)=>s+x.reduce((t,g)=>t+g.length*g.length,0),0);
      out[name]={good,error,bits:bits.join(""),weights,forward_pair_visits:seq.reduce((s,i)=>s+gs[i].reduce((t,g)=>t+g.length*g.length,0),0),training_examples:n,route_words:weights===D*D?0:64};
    }
    return{groups,stages:selection.stages,choices:selection.choices,trueGroups:teacher.groups,trueStages:teacher.stages,groupRecovery:recallGroups(groups,teacher.groups),stageRecovery:recallStages(selection.stages,teacher.stages),arms:out};
  }
  const regs=["local","hidden","unstructured"],roots=[];
  for(let i=0;i<R;i++){const row={id:"sda03-routing-dev-"+i,regimes:{}};for(let j=0;j<regs.length;j++)row.regimes[regs[j]]=world((0xa935bd17+i*15485863+j*32452843)>>>0,regs[j]);roots.push(row);}
  const summary={};
  for(const reg of regs){const rr=roots.map(x=>x.regimes[reg]);summary[reg]={groupRecovery:reg==="unstructured"?null:rr.reduce((s,x)=>s+x.groupRecovery,0)/R,stageRecovery:reg==="unstructured"?null:rr.reduce((s,x)=>s+x.stageRecovery,0)/R,arms:{}};
    for(const name of Object.keys(rr[0].arms)){const rows=rr.map(x=>x.arms[name]),n=R*Q;summary[reg].arms[name]={success:rows.reduce((s,x)=>s+x.good,0)/n,nmse:rows.reduce((s,x)=>s+x.error,0)/n,weights:rows[0].weights,route_words:rows[0].route_words,forward_pair_visits:rows[0].forward_pair_visits,training_examples:rows[0].training_examples};}}
  const pilot=roots.map(r=>{const a=r.regimes.hidden.arms,base=a.fixed_block4.good;return{unit_id:r.id,paired_effect:String((a.learned_block4.good-base)/Q),sham_effects:[0,1,2,3].map(i=>String((a["sham"+i].good-base)/Q))};});
  return{schema:"sda-bpd-03-routing-v1",constants:{D,R,C,V,W,Q,LR},summary,pilot,roots};
}
console.log(JSON.stringify(routingCampaign(),null,2));
