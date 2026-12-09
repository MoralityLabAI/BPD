function run(){
 const R=64,B=4,S=4,H=20,I=32,K=4,Q=4,L=15,rank=8,n=B*S*Q;
 const names=["oldNative","noisyNative","initialHard","initialLearned","stepHard","stepLearned","eqHard","eqLearned","sham0","sham1","sham2","sham3","fullDonor","fullDonorProto","eqDonor","eqDonorProto"],A=names.length;
 const range=k=>Array.from({length:k},(_,i)=>i),assert=(p,m)=>{if(!p)throw Error(m)};
 const rng=seed=>{let x=seed>>>0;return k=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)%k}};
 const perm=(k,r)=>{const a=range(k);for(let i=k-1;i>0;i--){const j=r(i+1);[a[i],a[j]]=[a[j],a[i]]}return a};
 function dot(a,b){let v=0;for(let i=0;i<a.length;i++)v+=a[i]*b[i];return v}
 const norm=a=>Math.sqrt(dot(a,a));
 function dist(a,b){let v=0;for(let i=0;i<a.length;i++)v+=(a[i]-b[i])**2;return Math.sqrt(v)}
 const e0=range(H).map(i=>+(i===0));
 const unit=a=>{const v=norm(a);return v>1e-14?a.map(x=>x/v):e0.slice()};
 const zeros=(d,k)=>range(d).map(()=>Array(k).fill(0)),mv=(w,x)=>w.map(a=>dot(a,x));
 function update(w,x,y){const p=mv(w,x);for(let i=0;i<w.length;i++){let t=.18*(y[i]-p[i]);for(let j=0;j<x.length;j++)w[i][j]+=t*x[j]}}
 const f=(w,x)=>unit(mv(w,x).map(v=>Math.max(0,v)));
 const argmax=a=>a.reduce((j,v,i)=>v>a[j]?i:j,0),nearest=(x,book)=>argmax(book.map(v=>dot(v,x)));
 const mask=a=>a.reduce((v,x,i)=>v|((x>=0?1:0)<<i),0);
 function pop(x){let k=0;while(x){x&=x-1;k++}return k}
 const word=range(L).map(i=>{let a=[];while(i>0){a.unshift((i-1)%2);i=Math.floor((i-1)/2)}return a});
 const sym=(m,s)=>word.reduce((z,w,j)=>{let x=s;for(const a of w)x=m.t[a][x];return z|(m.o[x]<<j)},0);
 function arc(r,v,chord){const d=dist(r,v);if(chord<=1e-12)return r.slice();if(Math.abs(d-chord)<1e-13)return v.slice();const theta=2*Math.asin(Math.min(1,d/2)),phi=2*Math.asin(Math.min(1,chord/2)),den=Math.sin(theta);return r.map((x,i)=>(Math.sin(theta-phi)*x+Math.sin(phi)*v[i])/den)}
 const totals=()=>({cases:0,hits:Array(A).fill(0),bits:Array(A).fill(0),prefix:Array.from({length:A},()=>Array(4).fill(0)),recover:Array(A).fill(0),corrupt:Array(A).fill(0),graph:0,ceiling:0,decoded:0,graphDonor:0,decodedDonor:0,cleanOld:0,cleanNoisy:0,correctDecodedOldFail:0,correctDecodedNoisyFail:0,rejections:0,delivered:0,donorDelivered:0,common:0,donorCommon:0,hardFull:0,learnedFull:0,donorFull:0,donorProtoFull:0,maxRadiusError:0,maxChordError:0,minCoordinate:0,lossOld:0,lossNoisy:0,lossDenoiseBefore:0,lossDenoiseAfter:0});
 const roots=[],cases=[],scores=[],pilot=[];
 for(let root=0;root<R;root++){
  const seed=20270401+104729*root,r=rng(seed),fit=rng(seed^0x85ebca6b),trfit=rng(seed^0x9e3779b9),denfit=rng(seed^0x165667b1),test=rng(seed^0xc2b2ae35),sh=rng(seed^0x27d4eb2f);
  const z=totals(),m=[],p=[],cue=[],mapping=[],rev=[];
  for(let b=0;b<B;b++){
   let mm;
   for(;;){mm={t:[perm(S,r),perm(S,r)],o:range(S).map(()=>0)};perm(S,r).slice(0,2).forEach(i=>mm.o[i]=1);if(new Set(range(S).map(s=>sym(mm,s))).size===S)break;z.rejections++}
   m.push(mm);const pp=perm(S,r);mapping.push(pp);rev.push(range(S).map(s=>pp.indexOf(s)));
   p.push(range(S).map(s=>range(H).map(j=>j===b?Math.sqrt(.4):j===B+b*S+s?Math.sqrt(.6):0)));
   const a=[],seen=new Set();while(a.length<S){const idx=perm(I-B,r).slice(0,K).sort((a,b)=>a-b),key=idx.join(",");if(seen.has(key))continue;seen.add(key);a.push(range(I).map(j=>j===b?Math.sqrt(.4):idx.includes(j-B)&&j>=B?Math.sqrt(.6/K):0))}cue.push(a);
  }
  const book=p.flat();
  function noise(x,r){const on=range(I-B).map(i=>i+B).filter(i=>x[i]>0),off=range(I-B).map(i=>i+B).filter(i=>x[i]===0),v=x.slice();v[on[r(K)]]=0;v[off[r(I-B-K)]]=Math.sqrt(.6/K);return v}
  const enc=zeros(H,I),head=zeros(1,H),old=[zeros(H,H),zeros(H,H)],tr=[zeros(H,H),zeros(H,H)];
  for(let ep=0;ep<16;ep++)for(let b=0;b<B;b++)for(let k=0;k<S;k++){
   const x=cue[b][k],s=mapping[b][k];update(enc,x,p[b][s]);update(enc,noise(x,fit),p[b][s]);update(head,p[b][k],[2*m[b].o[k]-1]);
  }
  for(let ep=0;ep<16;ep++)for(let b=0;b<B;b++)for(let s=0;s<S;s++){
   const h=f(enc,noise(cue[b][rev[b][s]],trfit));
   for(let a=0;a<2;a++){const y=p[b][m[b].t[a][s]];update(old[a],p[b][s],y);update(old[a],p[b][s],y);update(tr[a],p[b][s],y);update(tr[a],h,y)}
  }
  function tloss(t){let v=0;for(let b=0;b<B;b++)for(let s=0;s<S;s++)for(let a=0;a<2;a++)v+=dist(mv(t[a],p[b][s]),p[b][m[b].t[a][s]])**2;return v/(B*S*2)}
  z.lossOld=tloss(old);z.lossNoisy=tloss(tr);
  const U=zeros(H,rank),V=range(rank).map(()=>range(H).map(()=>(denfit(101)-50)/1000));
  function rawD(x){const a=mv(V,x),b=mv(U,a);return x.map((v,i)=>v+b[i])}
  function fitD(x,y){const a=mv(V,x),b=mv(U,a),e=x.map((v,i)=>y[i]-v-b[i]),g=range(rank).map(j=>U.reduce((s,row,i)=>s+row[j]*e[i],0));for(let i=0;i<H;i++)for(let j=0;j<rank;j++)U[i][j]+=.05*e[i]*a[j];for(let j=0;j<rank;j++)for(let i=0;i<H;i++)V[j][i]+=.05*g[j]*x[i]}
  const hard=x=>book[nearest(x,book)],learn=x=>unit(rawD(x).map(v=>Math.max(0,v)));
  const dl=[];const calibration=rng(seed^0x94d049bb);
  for(let b=0;b<B;b++)for(let s=0;s<S;s++){const h=f(enc,noise(cue[b][rev[b][s]],calibration));dl.push([h,p[b][s]]);for(let a=0;a<2;a++)dl.push([f(tr[a],h),p[b][m[b].t[a][s]]])}
  const dloss=()=>dl.reduce((s,[x,y])=>s+dist(rawD(x),y)**2,0)/dl.length;
  z.lossDenoiseBefore=dloss();
  for(let ep=0;ep<32;ep++)for(let b=0;b<B;b++)for(let s=0;s<S;s++){
   const h=f(enc,noise(cue[b][rev[b][s]],denfit));fitD(p[b][s],p[b][s]);fitD(h,p[b][s]);for(let a=0;a<2;a++)fitD(f(tr[a],h),p[b][m[b].t[a][s]]);
  }
  z.lossDenoiseAfter=dloss();
  function logits(x,t,project){const states=[x],out=[];for(let j=0;j<L;j++){const v=states[j];out.push(dot(head[0],v));if(2*j+1<L){for(let a=0;a<2;a++){const u=f(t[a],v);states.push(project?project(u):u)}}}return out}
  const independent=x=>word.map(w=>{let v=x;for(const a of w)v=f(tr[a],v);return dot(head[0],v)});
  for(let b=0;b<B;b++)for(let k=0;k<S;k++)for(let q=0;q<Q;q++){
   const dk=(k+1)%S,s=mapping[b][k],ds=mapping[b][dk],ys=sym(m[b],s),yd=sym(m[b],ds),x=noise(cue[b][k],test),dx=noise(cue[b][dk],test),h=f(enc,x),d=f(enc,dx),hi=nearest(h,book),di=nearest(d,book),hp=book[hi],dp=book[di],lp=learn(h);
   const gs=mapping[b][nearest(x,cue[b])],gds=mapping[b][nearest(dx,cue[b])],gy=sym(m[b],gs),gdy=sym(m[b],gds),decoded=+(hi===b*S+s),decodedD=+(di===b*S+ds);
   const others=range(S).map(j=>b*S+j).filter(j=>j!==hi),shamIds=range(4).map(()=>others[sh(others.length)]),cand=[hp,lp,...shamIds.map(i=>book[i])],full=cand.map(v=>dist(h,v)),common=Math.min(...full),eq=cand.map(v=>arc(h,v,common)),donFull=[dist(h,d),dist(h,dp)],donCommon=Math.min(...donFull),donEq=[arc(h,d,donCommon),arc(h,dp,donCommon)];
   const geom=[h,...cand,...eq,d,dp,...donEq],radius=norm(h),radii=geom.map(norm),doses=geom.map(v=>dist(h,v)),radErr=Math.max(...radii.map(v=>Math.abs(v-radius))),chErr=Math.max(...doses.slice(7,13).map(v=>Math.abs(v-(common<=1e-12?0:common))),...doses.slice(15,17).map(v=>Math.abs(v-(donCommon<=1e-12?0:donCommon)))),minCoord=Math.min(...geom.flat());
   assert(geom.length===17&&radErr<=1e-8&&chErr<=1e-8&&minCoord>=-1e-12,"delivery");
   const logs=[logits(h,old),logits(h,tr),logits(hp,tr),logits(lp,tr),logits(hp,tr,hard),logits(lp,tr,learn),...eq.map(v=>logits(v,tr)),logits(d,tr),logits(dp,tr),...donEq.map(v=>logits(v,tr))];
   assert(logs.length===A&&logs[1].every((v,i)=>v===independent(h)[i])&&ys!==yd,"head parity");
   const out=logs.map(mask),clean=f(enc,cue[b][k]),co=mask(logits(clean,old)),cn=mask(logits(clean,tr));
   for(let j=0;j<A;j++){const target=j<12?ys:yd;z.hits[j]+=+(out[j]===target);z.bits[j]+=L-pop(out[j]^target);for(let a=0;a<4;a++){const pm=(1<<((1<<(a+1))-1))-1;z.prefix[j][a]+=+((out[j]&pm)===(target&pm))}
    if(j<12){z.recover[j]+=+(out[1]!==ys&&out[j]===ys);z.corrupt[j]+=+(out[1]===ys&&out[j]!==ys)}}
   z.cases++;z.graph+=+(gy===ys);z.graphDonor+=+(gdy===yd);z.ceiling++;z.decoded+=decoded;z.decodedDonor+=decodedD;z.cleanOld+=+(co===ys);z.cleanNoisy+=+(cn===ys);z.correctDecodedOldFail+=+(decoded&&out[0]!==ys);z.correctDecodedNoisyFail+=+(decoded&&out[1]!==ys);
   z.delivered+=+(common>1e-12);z.donorDelivered+=+(donCommon>1e-12);z.common+=common;z.donorCommon+=donCommon;z.hardFull+=full[0];z.learnedFull+=full[1];z.donorFull+=donFull[0];z.donorProtoFull+=donFull[1];z.maxRadiusError=Math.max(z.maxRadiusError,radErr);z.maxChordError=Math.max(z.maxChordError,chErr);z.minCoordinate=Math.min(z.minCoordinate,minCoord);
   cases.push([root,b,k,q,s,ds,ys,yd,hi,di,gs,gds,gy,gdy,co,cn,shamIds,out,radius,common,donCommon,radii,doses,minCoord]);
   for(const a of logs)for(const v of a)scores.push(v);
  }
  const sham=[];for(let i=8;i<12;i++)for(let j=i+1;j<12;j++)sham.push(`${z.hits[i]-z.hits[j]}/${n}`);
  pilot.push({unit_id:`ram04-dev-${seed}`,paired_effect:`${z.hits[7]-z.hits[6]}/${n}`,sham_effects:sham});roots.push({root,seed,...z});
 }
 const total=totals();for(const z of roots){for(const k of Object.keys(total)){if(k==="prefix"){for(let i=0;i<A;i++)for(let j=0;j<4;j++)total[k][i][j]+=z[k][i][j]}else if(Array.isArray(total[k])){for(let i=0;i<A;i++)total[k][i]+=z[k][i]}else if(k.startsWith("max"))total[k]=Math.max(total[k],z[k]);else if(k==="minCoordinate")total[k]=Math.min(total[k],z[k]);else total[k]+=z[k]}}
 assert(total.cases===R*n&&scores.length===R*n*A*L,"coverage");
 const spec={schema_version:1,experiment_id:"RAM-BPD-04",independent_unit:"independently generated synthetic world and fitted models",alpha:"0.05",scientific_min_effect:"0.08",target_effect:"0.20",measurement_resolution:"1/64",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:1,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:true,pilot};
 return {receipt:{evidence:"TRAINED_SYNTHETIC_DEVELOPMENT_ONLY",worlds:R,queries:R*n,words:L,baseParameters:H*I+2*H*H+H,correctionParameters:2*H*rank,arms:names,case_fields:["root","bridge","cue","rep","state","donorState","targetMask","donorMask","decodedIndex","decodedDonorIndex","graphState","graphDonorState","graphMask","graphDonorMask","cleanOldMask","cleanNoisyMask","shamPrototypeIndices","predMasks","radius","commonChord","donorCommonChord","radii","chords","minCoordinate"],geometryOrder:"native, hard, learned, four sham prototypes, six equal-dose repairs, full donor, full donor prototype, two equal-dose donor states",totals:total,roots,cases},spec,scores};
}
function encode(a){const b=new Uint8Array(a.length*8),v=new DataView(b.buffer);for(let i=0;i<a.length;i++)v.setFloat64(i*8,a[i],true);const chars="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";let o="";for(let i=0;i<b.length;i+=3){const x=(b[i]<<16)|((b[i+1]||0)<<8)|(b[i+2]||0);o+=chars[(x>>>18)&63]+chars[(x>>>12)&63]+(i+1<b.length?chars[(x>>>6)&63]:"=")+(i+2<b.length?chars[x&63]:"=")}return o}
const a=run(),b=run();if(JSON.stringify(a)!==JSON.stringify(b))throw Error("deterministic replay failed");console.log(JSON.stringify({receipt:a.receipt,spec:a.spec,scoreShards:Array.from({length:16},(_,i)=>encode(a.scores.slice(i*61440,(i+1)*61440)))}));
