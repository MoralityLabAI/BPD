function run(){
  const R=64,B=4,S=4,H=20,I=32,K=4,Q=4,n=B*S*Q,A=9,L=15;
  const range=k=>Array.from({length:k},(_,i)=>i),assert=(p,m)=>{if(!p)throw Error(m)};
  const rng=seed=>{let x=seed>>>0;return k=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)%k}};
  const perm=(k,r)=>{const a=range(k);for(let i=k-1;i>0;i--){const j=r(i+1);[a[i],a[j]]=[a[j],a[i]]}return a};
  function dot(a,b){let v=0;for(let i=0;i<a.length;i++)v+=a[i]*b[i];return v}
  function norm(a){return Math.sqrt(dot(a,a))}
  function dist(a,b){let v=0;for(let i=0;i<a.length;i++)v+=(a[i]-b[i])**2;return Math.sqrt(v)}
  const e0=range(H).map(i=>+(i===0));
  const unit=a=>{const v=norm(a);return v>1e-14?a.map(x=>x/v):e0.slice()};
  const zeros=(d,k)=>range(d).map(()=>Array(k).fill(0));
  const mv=(w,x)=>w.map(a=>dot(a,x));
  function update(w,x,y){const p=mv(w,x);for(let i=0;i<w.length;i++){let t=.18*(y[i]-p[i]);for(let j=0;j<x.length;j++)w[i][j]+=t*x[j]}}
  const f=(w,x)=>unit(mv(w,x).map(v=>Math.max(0,v)));
  const argmax=a=>a.reduce((j,v,i)=>v>a[j]?i:j,0);
  const mask=a=>a.reduce((v,x,i)=>v|((x>=0?1:0)<<i),0);
  function pop(x){let k=0;while(x){x&=x-1;k++}return k}
  const word=range(L).map(i=>{let a=[];while(i>0){a.unshift((i-1)%2);i=Math.floor((i-1)/2)}return a});
  const sym=(m,s)=>word.reduce((z,w,j)=>{let x=s;for(const a of w)x=m.t[a][x];return z|(m.o[x]<<j)},0);
  function arc(r,v,chord){const d=dist(r,v);if(chord<=1e-12)return r.slice();if(Math.abs(d-chord)<1e-13)return v.slice();const theta=2*Math.asin(Math.min(1,d/2)),phi=2*Math.asin(Math.min(1,chord/2)),den=Math.sin(theta);return r.map((x,i)=>(Math.sin(theta-phi)*x+Math.sin(phi)*v[i])/den)}
  const names=["native","fullDonor","fullPrototype","equalDonor","equalPrototype","sham0","sham1","sham2","sham3"];
  const totals=()=>({cases:0,signatureHits:Object.fromEntries(names.map(k=>[k,0])),bitHits:Object.fromEntries(names.map(k=>[k,0])),graph:0,graphDonor:0,ceiling:0,identity:0,decoded:0,encoderState:0,donorState:0,graphState:0,cleanNative:0,delivered:0,nearZero:0,dose:0,fullDose:0,doseFraction:0,maxRadiusError:0,maxChordError:0,minCoordinate:0,recoveries:0,corruptions:0,prototypeRecoveries:0,prototypeCorruptions:0,rejections:0,encoderLossBefore:0,encoderLossAfter:0,actionLossBefore:0,actionLossAfter:0,headLossBefore:0,headLossAfter:0});
  const roots=[],cases=[],pilot=[],scores=[];
  for(let root=0;root<R;root++){
    const seed=20270301+104729*root,r=rng(seed),fit=rng(seed^0x85ebca6b),test=rng(seed^0xc2b2ae35),sh=rng(seed^0x27d4eb2f);
    const z=totals(),m=[],p=[],cue=[],mapping=[];
    for(let b=0;b<B;b++){
      let mm;
      for(;;){mm={t:[perm(S,r),perm(S,r)],o:range(S).map(()=>0)};perm(S,r).slice(0,2).forEach(i=>mm.o[i]=1);if(new Set(range(S).map(s=>sym(mm,s))).size===S)break;z.rejections++}
      m.push(mm);mapping.push(perm(S,r));
      p.push(range(S).map(s=>range(H).map(j=>j===b?Math.sqrt(.4):j===B+b*S+s?Math.sqrt(.6):0)));
      const a=[],seen=new Set();while(a.length<S){const idx=perm(I-B,r).slice(0,K).sort((a,b)=>a-b),key=idx.join(",");if(seen.has(key))continue;seen.add(key);a.push(range(I).map(j=>j===b?Math.sqrt(.4):idx.includes(j-B)&&j>=B?Math.sqrt(.6/K):0))}cue.push(a);
    }
    function noise(x,r){const on=range(I-B).map(i=>i+B).filter(i=>x[i]>0),off=range(I-B).map(i=>i+B).filter(i=>x[i]===0),v=x.slice();v[on[r(K)]]=0;v[off[r(I-B-K)]]=Math.sqrt(.6/K);return v}
    const enc=zeros(H,I),tr=[zeros(H,H),zeros(H,H)],head=zeros(1,H);
    function losses(){let e=0,t=0,h=0;for(let b=0;b<B;b++)for(let s=0;s<S;s++){e+=dist(mv(enc,cue[b][s]),p[b][mapping[b][s]])**2;for(let a=0;a<2;a++)t+=dist(mv(tr[a],p[b][s]),p[b][m[b].t[a][s]])**2;h+=(dot(head[0],p[b][s])-(2*m[b].o[s]-1))**2}return [e/(B*S),t/(2*B*S),h/(B*S)]}
    [z.encoderLossBefore,z.actionLossBefore,z.headLossBefore]=losses();
    for(let ep=0;ep<16;ep++)for(let b=0;b<B;b++)for(let s=0;s<S;s++){
      const x=cue[b][s],y=p[b][mapping[b][s]];update(enc,x,y);update(enc,noise(x,fit),y);
      for(let a=0;a<2;a++)update(tr[a],p[b][s],p[b][m[b].t[a][s]]);
      update(head,p[b][s],[2*m[b].o[s]-1]);
    }
    [z.encoderLossAfter,z.actionLossAfter,z.headLossAfter]=losses();
    function logits(x){const states=[x],out=[];for(let j=0;j<L;j++){const v=states[j];out.push(dot(head[0],v));if(2*j+1<L){states.push(f(tr[0],v));states.push(f(tr[1],v))}}return out}
    function independent(x){return word.map(w=>{let v=x;for(const a of w)v=f(tr[a],v);return dot(head[0],v)})}
    const nearest=(x,book)=>argmax(book.map(v=>dot(v,x)));
    for(let b=0;b<B;b++)for(let k=0;k<S;k++)for(let q=0;q<Q;q++){
      const dkey=(k+1)%S,s=mapping[b][k],ds=mapping[b][dkey],ys=sym(m[b],s),yd=sym(m[b],ds);
      const x=noise(cue[b][k],test),dx=noise(cue[b][dkey],test),h=f(enc,x),d=f(enc,dx);
      const hs=nearest(h,p[b]),dstate=nearest(d,p[b]),proto=p[b][dstate],g=nearest(x,cue[b]),gd=nearest(dx,cue[b]),gstate=mapping[b][g],gdstate=mapping[b][gd];
      const candidates=range(S).filter(i=>i!==k&&i!==dkey),sk=range(4).map(()=>candidates[sh(candidates.length)]),sv=sk.map(i=>f(enc,noise(cue[b][i],sh)));
      const all=[d,proto,...sv],full=dist(h,d),chord=Math.min(...all.map(v=>dist(h,v))),vs=[h,d,proto,...all.map(v=>arc(h,v,chord))];
      const radius=norm(h),radii=vs.map(norm),doses=vs.map(v=>dist(h,v)),radiusError=Math.max(...radii.map(v=>Math.abs(v-radius))),chordError=Math.max(...doses.slice(3).map(v=>Math.abs(v-(chord<=1e-12?0:chord)))),minCoord=Math.min(...vs.flat());
      assert(vs.length===A&&radiusError<=1e-8&&chordError<=1e-8&&minCoord>=-1e-12,"physical delivery");
      const logs=vs.map(logits),out=logs.map(mask);
      assert(logs[0].every((v,i)=>v===independent(h)[i]),"head parity");
      assert(ys!==yd,"signature collision");
      const gy=sym(m[b],gstate),gdy=sym(m[b],gdstate),iden=sym(m[b],0),dec=sym(m[b],hs),clean=mask(logits(f(enc,cue[b][k])));
      for(let j=0;j<A;j++){let target=j===0?ys:yd;z.signatureHits[names[j]]+=+(out[j]===target);z.bitHits[names[j]]+=L-pop(out[j]^target)}
      z.cases++;z.graph+=+(gy===ys);z.graphDonor+=+(gdy===yd);z.ceiling++;z.identity+=+(iden===ys);z.decoded+=+(dec===ys);z.encoderState+=+(hs===s);z.donorState+=+(dstate===ds);z.graphState+=+(gstate===s);z.cleanNative+=+(clean===ys);z.delivered+=+(chord>1e-12);z.nearZero+=+(chord<=1e-12);z.dose+=chord;z.fullDose+=full;z.doseFraction+=full>1e-12?chord/full:0;z.maxRadiusError=Math.max(z.maxRadiusError,radiusError);z.maxChordError=Math.max(z.maxChordError,chordError);z.minCoordinate=Math.min(z.minCoordinate,minCoord);
      z.recoveries+=+(out[0]!==ys&&out[3]===ys);z.corruptions+=+(out[0]===ys&&out[3]!==ys);z.prototypeRecoveries+=+(out[0]!==ys&&out[4]===ys);z.prototypeCorruptions+=+(out[0]===ys&&out[4]!==ys);
      cases.push([root,b,k,q,s,ds,ys,yd,hs,dstate,gstate,gdstate,gy,gdy,iden,dec,clean,sk,out,radius,full,chord,radii,doses,minCoord]);
      for(const row of logs)for(const v of row)scores.push(v);
    }
    const t=z.signatureHits,sham=range(4).map(i=>t["sham"+i]),diff=[];for(let i=0;i<4;i++)for(let j=i+1;j<4;j++)diff.push(`${sham[i]-sham[j]}/${n}`);
    pilot.push({unit_id:`ram03-dev-${seed}`,paired_effect:`${t.equalDonor-t.equalPrototype}/${n}`,sham_effects:diff});
    roots.push({root,seed,...z});
  }
  const total=totals();for(const z of roots){for(const k of Object.keys(total)){if(k==="signatureHits"||k==="bitHits"){for(const a of names)total[k][a]+=z[k][a]}else if(k.startsWith("max"))total[k]=Math.max(total[k],z[k]);else if(k==="minCoordinate")total[k]=Math.min(total[k],z[k]);else total[k]+=z[k]}}
  assert(total.cases===R*n&&scores.length===R*n*A*L,"coverage");
  const spec={schema_version:1,experiment_id:"RAM-BPD-03",independent_unit:"independently generated synthetic world and fitted model",alpha:"0.05",scientific_min_effect:"0.08",target_effect:"0.20",measurement_resolution:"1/64",sham_quantile:"0.95",sham_confidence:"0.95",planned_comparisons:1,confirm_units_planned:64,pilot_from_development_only:true,heldout_sealed:false,units_independent:true,pilot};
  return {receipt:{evidence:"TRAINED_SYNTHETIC_DEVELOPMENT_ONLY",worlds:R,queries:R*n,words:L,parameters:H*I+2*H*H+H,arms:names,case_fields:["root","bridge","cue","rep","state","donorState","targetMask","donorMask","decodedState","decodedDonorState","graphState","graphDonorState","graphMask","graphDonorMask","identityMask","decodedMask","cleanMask","shamCueIds","predMasks","radius","fullChord","commonChord","radii","chords","minCoordinate"],totals:total,roots,cases},spec,scores};
}
function encode(a){const b=new Uint8Array(a.length*8),v=new DataView(b.buffer);for(let i=0;i<a.length;i++)v.setFloat64(i*8,a[i],true);const chars="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";let o="";for(let i=0;i<b.length;i+=3){const x=(b[i]<<16)|((b[i+1]||0)<<8)|(b[i+2]||0);o+=chars[(x>>>18)&63]+chars[(x>>>12)&63]+(i+1<b.length?chars[(x>>>6)&63]:"=")+(i+2<b.length?chars[x&63]:"=")}return o}
const a=run(),b=run();if(JSON.stringify(a)!==JSON.stringify(b))throw Error("deterministic replay failed");console.log(JSON.stringify({receipt:a.receipt,spec:a.spec,scoreShards:Array.from({length:16},(_,i)=>encode(a.scores.slice(i*34560,(i+1)*34560)))}));
