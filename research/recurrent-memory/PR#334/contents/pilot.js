function run(){
  const N=8,C=3,D=32,K=4,R=64;
  const seq=n=>Array.from({length:n},(_,i)=>i);
  const check=(b,m)=>{if(!b)throw Error(m)};
  const rng=seed=>{let x=seed>>>0;return n=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)%n}};
  const perm=(n,r)=>{const a=seq(n);for(let i=n-1;i>0;i--){const j=r(i+1);[a[i],a[j]]=[a[j],a[i]]}return a};
  const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
  const norm=a=>Math.sqrt(dot(a,a));
  const unit=(a,fallback)=>{let n=norm(a);return n>1e-14?a.map(x=>x/n):fallback.slice()};
  const dist=(a,b)=>norm(a.map((x,i)=>x-b[i]));
  const mv=(w,x)=>w.map(row=>dot(row,x));
  const codes=(n,r)=>{const a=[],seen=new Set();while(a.length<n){const idx=perm(D,r).slice(0,K),v=seq(D).map(i=>idx.includes(i)?1/Math.sqrt(K):0),id=v.join(",");if(!seen.has(id)){seen.add(id);a.push(v)}}return a};
  const noise=(v,r)=>{let on=seq(D).filter(i=>v[i]>0),off=seq(D).filter(i=>v[i]===0);let u=v.slice();u[on[r(K)]]=0;u[off[r(D-K)]]=1/Math.sqrt(K);return u};
  const argmax=a=>a.reduce((i,v,j)=>v>a[i]?j:i,0);
  const scores=(v,book)=>book.map(p=>dot(v,p));
  const nearest=(v,book)=>argmax(scores(v,book));
  const relu=(w,x)=>unit(mv(w,x).map(x=>Math.max(0,x)),x);
  const linear=(w,x)=>unit(mv(w,x),x);
  const orth=(r,v)=>{const p=dot(r,v);let q=v.map((x,i)=>x-p*r[i]);if(norm(q)<1e-12){const j=argmax(r.map(x=>-Math.abs(x)));q=seq(D).map(i=>Number(i===j)-r[j]*r[i]);}return unit(q,r)};
  const arc=(r,d,v)=>{const c=Math.max(-1,Math.min(1,dot(r,d)));if(dist(r,d)<1e-12)return r.slice();const q=orth(r,v),s=Math.sqrt(Math.max(0,1-c*c));return r.map((x,i)=>c*x+s*q[i])};
  const roots=[],cases=[],logits=[],pilot=[];
  const names=["learned","linear","graph","ceiling"];
  const arms=()=>Object.fromEntries(names.map(n=>[n,{clean:0,noisy:0,old:0,latest:0}]));
  const agg=()=>({arms:arms(),context:0,bridge:0,donorBridge:0,donor:0,prototype:0,shams:[0,0,0,0],nativeDonorTarget:0,graphDonor:0,recoveries:0,corruptions:0,prototypeRecoveries:0,prototypeCorruptions:0,nonzero:0,lossBefore:0,lossAfter:0,maxRadiusError:0,maxDoseError:0,doseSum:0});
  for(let root=0;root<R;root++){
    const seed=20270201+root*104729,r=rng(seed),fit=rng(seed^0x85ebca6b),read=rng(seed^0xc2b2ae35),shamR=rng(seed^0x27d4eb2f);
    const book=codes(3*N,r),key=book.slice(0,N),bridge=book.slice(N,2*N),dest=book.slice(2*N),ctx=codes(C,r);
    const A=seq(C).map(()=>perm(N,r)),B=seq(C).map(()=>perm(N,r));
    const w=seq(C).map(()=>seq(D).map(()=>Array(D).fill(0)));
    const target=(c,i)=>B[c][A[c][i]];
    const edgeRows=c=>[...seq(N).map(i=>[key[i],bridge[A[c][i]]]),...seq(N).map(i=>[bridge[i],dest[B[c][i]]])];
    const loss=()=>seq(C).reduce((s,c)=>s+edgeRows(c).reduce((v,[x,y])=>v+dist(mv(w[c],x),y)**2,0),0)/(C*2*N);
    const z=agg();z.lossBefore=loss();
    for(let epoch=0;epoch<12;epoch++)for(let c=0;c<C;c++)for(const [clean,y] of edgeRows(c))for(const x of [clean,noise(clean,fit)]){
      const pred=mv(w[c],x);
      for(let i=0;i<D;i++){const step=.18*(y[i]-pred[i]);for(let j=0;j<D;j++)w[c][i][j]+=step*x[j]}
    }
    z.lossAfter=loss();
    for(let c=0;c<C;c++)for(let i=0;i<N;i++){
      const donor=(i+1)%N,y=target(c,i),dy=target(c,donor),cx=noise(ctx[c],read),x=noise(key[i],read),dx=noise(key[donor],read),g=nearest(cx,ctx),mat=w[g];
      const h=relu(mat,x),d=relu(mat,dx),hp=nearest(h,bridge),dp=nearest(d,bridge);
      const post=v=>scores(relu(mat,v),dest);
      const pred=argmax(post(h)),clean=argmax(scores(relu(w[c],relu(w[c],key[i])),dest));
      const lin=argmax(scores(linear(mat,linear(mat,x)),dest)),linClean=argmax(scores(linear(w[c],linear(w[c],key[i])),dest));
      const gx=nearest(x,key),gd=nearest(dx,key),graph=target(g,gx),graphDonor=target(g,gd);
      const proto=arc(h,d,bridge[dp]),sham=seq(4).map(()=>arc(h,d,seq(D).map(()=>shamR(2)?1:-1)));
      const v=[d,proto,...sham],radius=norm(h),dose=dist(h,d),radii=v.map(norm),doses=v.map(a=>dist(h,a)),radiusError=Math.max(...radii.map(n=>Math.abs(n-radius))),doseError=Math.max(...doses.map(n=>Math.abs(n-dose)));
      check(radiusError<1e-8&&doseError<1e-8,"radius/dose mismatch");
      const log=[post(h),...v.map(post)],out=log.map(argmax);
      check(out[0]===pred,"head parity");
      const vals={learned:[clean,pred],linear:[linClean,lin],graph:[target(c,i),graph],ceiling:[y,y]};
      for(const a of names){z.arms[a].clean+=Number(vals[a][0]===y);z.arms[a].noisy+=Number(vals[a][1]===y);z.arms[a][c===C-1?"latest":"old"]+=Number(vals[a][1]===y)}
      z.context+=Number(g===c);z.bridge+=Number(hp===A[c][i]);z.donorBridge+=Number(dp===A[c][donor]);
      z.donor+=Number(out[1]===dy);z.prototype+=Number(out[2]===dy);
      out.slice(3).forEach((v,j)=>z.shams[j]+=Number(v===dy));
      z.nativeDonorTarget+=Number(pred===dy);z.graphDonor+=Number(graphDonor===dy);
      z.recoveries+=Number(pred!==y&&out[1]===y);z.corruptions+=Number(pred===y&&out[1]!==y);
      z.prototypeRecoveries+=Number(pred!==y&&out[2]===y);z.prototypeCorruptions+=Number(pred===y&&out[2]!==y);
      z.nonzero+=Number(dose>1e-12);z.maxRadiusError=Math.max(z.maxRadiusError,radiusError);z.maxDoseError=Math.max(z.maxDoseError,doseError);z.doseSum+=dose;
      cases.push({root,c,i,y,dy,g,hp,dp,gx,gd,graphDonor,vals,out,radius,dose,radii,doses});
      logits.push({root,c,i,log});
    }
    const n=N*C,shamDiff=[];for(let a=0;a<4;a++)for(let b=a+1;b<4;b++)shamDiff.push(`${z.shams[a]-z.shams[b]}/${n}`);
    pilot.push({unit_id:`ram02-dev-${seed}`,paired_effect:`${z.donor-z.prototype}/${n}`,sham_effects:shamDiff});
    roots.push({root,seed,...z});
  }
  const totals=agg();for(const z of roots){for(const a of names)for(const k of Object.keys(totals.arms[a]))totals.arms[a][k]+=z.arms[a][k];for(const k of Object.keys(totals).filter(k=>!["arms","shams","maxRadiusError","maxDoseError"].includes(k)))totals[k]+=z[k];z.shams.forEach((v,j)=>totals.shams[j]+=v);totals.maxRadiusError=Math.max(totals.maxRadiusError,z.maxRadiusError);totals.maxDoseError=Math.max(totals.maxDoseError,z.maxDoseError)}
  check(cases.length===R*C*N&&totals.arms.ceiling.noisy===cases.length,"coverage");
  const spec={schema_version:1,experiment_id:"RAM-BPD-02",independent_unit:"independently generated synthetic world and fitted model",alpha:"0.05",scientific_min_effect:"0.08",target_effect:"0.20",measurement_resolution:"1/24",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:1,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:true,pilot};
  return {receipt:{evidence:"TRAINED_SYNTHETIC_DEVELOPMENT_ONLY",worlds:R,queries:cases.length,parameters:C*D*D,totals,roots,cases},logits,spec};
}
const a=run(),b=run();
if(JSON.stringify(a)!==JSON.stringify(b))throw Error("deterministic replay failed");
console.log(JSON.stringify(a));
