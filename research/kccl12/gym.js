"use strict";
function run(start=0,end=64){
 const D=36,S=6,MAX=56,CAP=1200,MAXR=10,Q=32,DIAG=8,PH=[4,6,8,10,4,10],EPS=.02;
 const ARMS=["batch_mixed","greedy_mixed","batch_uniform8","batch_flat","fixed_svd","raw","offline_svd"];
 const TYPES=[0,4,8,16,8,16],BASE=25,bitlen=x=>x.toString(2).length;
 let checks=0;
 function check(c,m){if(!c)throw Error(m);checks++}
 function rng(s){s>>>=0;return ()=>{s^=s<<13;s^=s>>>17;s^=s<<5;return s>>>0}}
 const range=n=>Array.from({length:n},(_,i)=>i),zero=n=>Array(n).fill(0),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),norm=a=>Math.sqrt(dot(a,a)),mul=(a,s)=>a.map(x=>x*s),sub=(a,b)=>a.map((x,i)=>x-b[i]),add=(a,b)=>a.map((x,i)=>x+b[i]),signed=(r,n)=>r()%(2*n+1)-n;
 function inverse(A){let n=A.length,M=A.map((a,i)=>[...a,...range(n).map(j=>+(i===j))]);for(let i=0;i<n;i++){let p=i;for(let j=i+1;j<n;j++)if(Math.abs(M[j][i])>Math.abs(M[p][i]))p=j;[M[i],M[p]]=[M[p],M[i]];let v=M[i][i];check(Math.abs(v)>1e-10,"basis solve");M[i]=M[i].map(x=>x/v);for(let j=0;j<n;j++)if(j!==i)M[j]=sub(M[j],mul(M[i],M[j][i]))}return M.map(a=>a.slice(n))}
 function quant(x,b){let lim=2**(b-1)-1,m=Math.max(...x.map(Math.abs)),e=m?Math.ceil(Math.log2(m/lim)):0;check(e>=-120&&e<=120,"scale exponent");let q=x.map(v=>Math.max(-lim,Math.min(lim,Math.round(v/2**e))));return {e,q}}
 const val=b=>mul(b.q,2**b.e);
 function projector(B){const A=B.map(val),P=A.length?inverse(A.map(a=>A.map(b=>dot(a,b)))):[];return {A,P}}
 function coeff(P,w){let d=P.A.map(a=>dot(a,w));return P.P.map(a=>dot(a,d))}
 function residual(P,w){let c=coeff(P,w);return P.A.reduce((r,a,i)=>sub(r,mul(a,c[i])),w.slice())}
 function extend(B,w){if(B.length>=MAXR)return null;let r=residual(projector(B),w),n=norm(r);if(n<=EPS*norm(w)||n<1e-10)return null;return [...B,quant(mul(r,1/n),8)]}
 function sqrtCeil(n){if(n===0n)return 0n;let x=1n<<BigInt(Math.ceil(bitlen(n)/2));while(true){let y=(x+n/x)>>1n;if(y>=x)break;x=y}return x*x===n?x:x+1n}
 function material(B,h){if(h.t>=4){let e=Math.min(0,h.e),m=h.q.map(v=>BigInt(v)<<BigInt(h.e-e));return {e,m}}
  let e=Math.min(0,...B.map(b=>b.e+h.e)),m=Array(D).fill(0n);for(let i=0;i<B.length;i++){let k=BigInt(h.q[i]||0)<<BigInt(B[i].e+h.e-e);for(let j=0;j<D;j++)m[j]+=k*BigInt(B[i].q[j])}return {e,m}
 }
 function equal(a,b){let e=Math.min(a.e,b.e);return a.m.every((v,i)=>(v<<BigInt(a.e-e))===(b.m[i]<<BigInt(b.e-e)))}
 function sqInt(a){return a.reduce((s,v)=>s+BigInt(v)*BigInt(v),0n)}
 function bound(B,h,w){let v=material(B,h),scale=1n<<BigInt(-v.e),err=v.m.map((a,i)=>a-BigInt(w[i])*scale),e2=sqInt(err),b=(sqrtCeil(e2)+scale-1n)/scale;
  check(b*b*scale*scale>=e2&&b<2n**32n,"integer bound");return Number(b)
 }
 function acceptable(h,w){return 256n*BigInt(h.b)**2n<=sqInt(w)}
 function hsize(h,r){return 5+Math.ceil((h.t>=4?D:r)*TYPES[h.t]/8)}
 function size(s){return BASE+(D+1)*s.B.length+s.H.reduce((n,h)=>n+(h?hsize(h,s.B.length):0),0)}
 function put(a,off,n,v){for(let j=0;j<n;j++)if((v>>>j)&1)a[(off+j)>>3]|=1<<((off+j)&7)}
 function get(a,off,n){let v=0;for(let j=0;j<n;j++)v|=((a[(off+j)>>3]>>((off+j)&7))&1)<<j;return v}
 function encode(s){let a=new Uint8Array(size(s)),dv=new DataView(a.buffer),at=BASE;a[0]=0x12;a[1]=s.B.length;a[2]=s.n;a[3]=0;
  for(let i=0;i<MAX;i++)put(a,32+3*i,3,s.H[i]?.t||0);
  for(let b of s.B){dv.setInt8(at++,b.e);for(let q of b.q)dv.setInt8(at++,q)}
  for(let h of s.H)if(h){dv.setInt8(at++,h.e);dv.setUint32(at,h.b,true);at+=4;let n=h.t>=4?D:s.B.length,b=TYPES[h.t];for(let i=0;i<n;i++)put(a,8*at+i*b,b,(h.q[i]||0)&(2**b-1));at+=Math.ceil(n*b/8)}
  check(at===a.length,"encode length");return a
 }
 function decode(a){let dv=new DataView(a.buffer,a.byteOffset,a.byteLength),r=a[1],n=a[2],at=BASE;check(a[0]===0x12&&a[3]===0&&n<=MAX&&r<=MAXR,"header");let B=[],H=Array(MAX).fill(null);
  for(let i=0;i<r;i++){let e=dv.getInt8(at++),q=range(D).map(()=>dv.getInt8(at++));B.push({e,q})}
  for(let i=0;i<MAX;i++){let t=get(a,32+3*i,3);check(t<=5&&(i<n||t===0),"tag");if(!t)continue;let e=dv.getInt8(at++),b=dv.getUint32(at,true);at+=4;let count=t>=4?D:r,k=TYPES[t],q=range(count).map(j=>{let v=get(a,8*at+j*k,k);return v>=2**(k-1)?v-2**k:v});at+=Math.ceil(count*k/8);H[i]={t,e,b,q}}
  check(at===a.length,"decode length");return {B,H,n}
 }
 function candidate(B,P,w,types){let c=coeff(P,w),choices=[];for(let t of types){if(t<4&&!B.length)continue;let h={t,...quant(t>=4?w:c,TYPES[t])};h.b=bound(B,h,w);if(acceptable(h,w))choices.push(h)}
  choices.sort((a,b)=>hsize(a,B.length)-hsize(b,B.length)||a.b-b.b||a.t-b.t);return choices[0]||null
 }
 function fitPrior(ws,kind,k){ // deterministic QR or covariance power/Jacobi eigenspace
  if(kind==="qr"){let A=[];for(let w of ws){let r=w.slice();for(let b of A)r=sub(r,mul(b,dot(b,r)));let n=norm(r);if(n>1e-7*norm(w))A.push(mul(r,1/n));if(A.length===k)break}return A.map(v=>quant(v,8))}
  let C=range(D).map(i=>range(D).map(j=>ws.reduce((s,w)=>s+w[i]*w[j],0))),V=range(D).map(i=>range(D).map(j=>+(i===j)));
  for(let sweep=0;sweep<24;sweep++)for(let i=0;i<D;i++)for(let j=i+1;j<D;j++){
   if(Math.abs(C[i][j])<1e-10)continue;let a=.5*Math.atan2(2*C[i][j],C[j][j]-C[i][i]),c=Math.cos(a),s=Math.sin(a),ii=C[i][i],jj=C[j][j],ij=C[i][j];C[i][i]=c*c*ii-2*s*c*ij+s*s*jj;C[j][j]=s*s*ii+2*s*c*ij+c*c*jj;C[i][j]=C[j][i]=0;
   for(let h=0;h<D;h++){if(h!==i&&h!==j){let x=C[h][i],y=C[h][j];C[h][i]=C[i][h]=c*x-s*y;C[h][j]=C[j][h]=s*x+c*y}let x=V[h][i],y=V[h][j];V[h][i]=c*x-s*y;V[h][j]=s*x+c*y}
  }
  let ord=range(D).sort((a,b)=>C[b][b]-C[a][a]).slice(0,k);return ord.map(j=>quant(V.map(v=>v[j]),8))
 }
 function proposal(old,B,offers,types){let H=old.H.slice(),s={B,H,n:old.n+offers.length};if(size(s)>CAP)return null;let P=projector(B),c=offers.map(o=>({id:o.id,h:candidate(B,P,o.w,types)})).filter(v=>v.h).sort((a,b)=>hsize(a.h,B.length)-hsize(b.h,B.length)||a.id-b.id);
  let served=0;for(let {id,h} of c){if(size(s)+hsize(h,B.length)>CAP)continue;s.H[id]=h;served++}return {s,served,bytes:size(s)}
 }
 function better(a,b){return a&&( !b||a.served>b.served||a.served===b.served&&(a.bytes<b.bytes||a.bytes===b.bytes&&a.s.B.length<b.s.B.length))}
 function choose(old,offers,arm){let types=arm==="raw"?[4,5]:arm==="batch_uniform8"?[2,4,5]:arm==="batch_flat"?[1,2,3]:[1,2,3,4,5],trials=1;
  let best=proposal(old,old.B,offers,types);check(best!==null,"existing storage feasible");if(!arm.startsWith("batch")&&arm!=="greedy_mixed")return {...best,trials};
  if(arm==="greedy_mixed"){let B=old.B;for(let j=0;j<2;j++){let next=best;for(let o of offers){let C=extend(B,o.w);if(!C)continue;trials++;let z=proposal(old,C,offers,types);if(better(z,next))next=z}if(next===best)break;best=next;B=best.s.B}return {...best,trials}}
  for(let i=0;i<offers.length;i++){let C=extend(old.B,offers[i].w);if(!C)continue;trials++;let z=proposal(old,C,offers,types);if(better(z,best))best=z;
   for(let j=i+1;j<offers.length;j++){let A=extend(C,offers[j].w);if(!A)continue;trials++;let z=proposal(old,A,offers,types);if(better(z,best))best=z}}
  return {...best,trials}
 }
 function query(m,e,x){return m.reduce((s,v,i)=>s+v*BigInt(x[i]),0n)}
 function scoring(s,offers){let out={correct:0,den:offers.length*Q,served:0,certified:0,violations:0,flips:0,types:zero(6),maxRelativeBound:0,materialMacs:0,queryMacs:0};
  for(let o of offers){let h=s.H[o.id];if(!h)continue;out.served++;out.types[h.t]++;let w=material(s.B,h);check(acceptable(h,o.w)&&bound(s.B,h,o.w)<=h.b,"anchor certificate");out.maxRelativeBound=Math.max(out.maxRelativeBound,h.b/norm(o.w));out.materialMacs+=h.t>=4?0:D*s.B.length;out.queryMacs+=D*Q;
   for(let q of o.q){let a=query(w.m,w.e,q.x),b=query(o.w.map(BigInt),0,q.x),ok=(a>=0n)===(b>=0n),lim=BigInt(h.b)**2n*q.norm2*(1n<<BigInt(-2*w.e)),cert=a*a>lim;out.correct+=+ok;out.flips+=+!ok;out.certified+=+cert;out.violations+=+(cert&&!ok);check(!cert||ok,"exact pointwise certificate")}
  }return out
 }
 function diagnostic(B,offers,r){let pairs=[],single=[];const P0=projector(B);
  function trial(C){let P=projector(C),H=Array(MAX).fill(null),n=0;for(let o of offers){let h=candidate(C,P,o.w,[2]);if(h){H[o.id]=h;n++}}return {B:C,H,n,eligible:n}}
  for(let i=0;i<offers.length;i++){let C=extend(B,offers[i].w);if(!C)continue;let s=trial(C);single.push({i,C,n:s.eligible});for(let j=i+1;j<offers.length;j++){let A=extend(C,offers[j].w);if(A)pairs.push({i,j,state:trial(A)})}}
  if(!pairs.length){let z=trial(B),v=scoring(z,offers);return {dose:0,counts:Array(6).fill(v.correct),eligible:Array(6).fill(z.eligible),pairs:0}}
  let best=pairs.reduce((a,b)=>b.state.eligible>a.state.eligible?b:a);
  // Strong greedy chooses the best single donor with a valid partner, then the best registered pair containing it.
  let valid=single.filter(s=>pairs.some(p=>p.i===s.i||p.j===s.i)),first=valid.reduce((a,b)=>b.n>a.n?b:a),greedy=pairs.filter(p=>p.i===first.i||p.j===first.i).reduce((a,b)=>b.state.eligible>a.state.eligible?b:a);
  let chosen=[best,greedy,...range(4).map(()=>pairs[r()%pairs.length])];
  return {dose:2,pairs:pairs.length,counts:chosen.map(v=>scoring(v.state,offers).correct),eligible:chosen.map(v=>v.state.eligible),selected:chosen.map(v=>[v.i,v.j])}
 }
 let rows=[];
 for(let root=start;root<end;root++){
  let seed=(Math.imul(root+1,0x9e3779b9)^0x4b433132)>>>0,r=rng(seed),qr=rng(seed^0x1a34ff82),dr=rng(seed^0x6134be12),sr=rng(seed^0x12345678);
  let family=range(10).map(()=>range(D).map(()=>signed(r,127)));
  // Acquired matrices are integer-valued labels on all 36 observed coordinate pairs.
  function offer(id,k,rr,qq,c0=null){let c=c0||range(k).map(()=>signed(rr,7));if(c.every(x=>x===0))c[0]=1;let teacher=range(D).map(j=>c.reduce((s,v,i)=>s+v*family[i][j],0));let w=teacher.slice();check(norm(w)>0,"nonzero acquired rule");let q=range(Q).map(()=>{let a=range(S).map(()=>signed(qq,7)),b=range(S).map(()=>signed(qq,7));if(!norm(a))a[0]=1;if(!norm(b))b[0]=1;return {x:a.flatMap(v=>b.map(w=>v*w)),norm2:sqInt(a)*sqInt(b)}});return {id,w,q}}
  let prior=range(8).map(i=>offer(i,4,r,qr,i<4?range(4).map(j=>+(j===i)):null)),stream=PH.map((k,j)=>range(8).map(i=>offer(8+j*8+i,k,r,qr))),all=[...prior,...stream.flat()];
  let B0=fitPrior(prior.map(o=>o.w),"qr",4),S0=fitPrior(prior.map(o=>o.w),"svd",4),Sfull=fitPrior(all.map(o=>o.w),"svd",10);
  check(B0.length===4,"prior rank");
  let state={},initial={},phases=[];
  for(let arm of ARMS){let B=arm==="raw"?[]:arm==="fixed_svd"?S0:arm==="offline_svd"?Sfull:B0;let t=proposal({B,H:Array(MAX).fill(null),n:0},B,prior,arm==="raw"?[4,5]:arm==="batch_uniform8"?[2,4,5]:arm==="batch_flat"?[1,2,3]:[1,2,3,4,5]);let bytes=encode(t.s);check(bytes.length<=CAP,"prior cap");state[arm]=bytes;initial[arm]={bytes:bytes.length,rank:B.length,...scoring(t.s,prior)}}
  for(let j=0;j<PH.length;j++){let offers=stream[j],rec={phase:j,rankFamily:PH[j],arms:{}};
   for(let arm of ARMS){let old=decode(state[arm]),z=choose(old,offers,arm),a=encode(z.s),s=decode(a);check(a.length===z.bytes&&a.length<=CAP&&encode(s).every((v,i)=>v===a[i]),"codec parity");
    let preserved=0;for(let id=0;id<old.n;id++)if(old.H[id]){check(s.H[id]&&s.H[id].b===old.H[id].b&&equal(material(old.B,old.H[id]),material(s.B,s.H[id])),"exact old prediction preservation");preserved++}
    const e=scoring(s,offers);check(e.served===z.served,"service");state[arm]=a;rec.arms[arm]={...e,bytes:a.length,rank:s.B.length,preserved,trials:z.trials,stored:s.H.filter(Boolean).length}
   }phases.push(rec)}
  let common=fitPrior([...prior,...stream[0],...stream[1]].map(o=>o.w),"qr",6);check(common.length===6,"diagnostic base rank");
  let primary={den:DIAG*8*Q,counts:zero(6),batches:[]};
  for(let j=0;j<DIAG;j++){let offers=range(8).map(i=>offer(i,10,dr,dr)),a=diagnostic(common,offers,sr);primary.batches.push(a);a.counts.forEach((v,i)=>primary.counts[i]+=v)}
  let final={};for(let arm of ARMS){let s=decode(state[arm]);final[arm]={bytes:state[arm].length,rank:s.B.length,stored:s.H.filter(Boolean).length,serializedHex:Array.from(state[arm]).map(v=>v.toString(16).padStart(2,"0")).join(""),...scoring(s,all)}}
  rows.push({root,seed,initial,phases,final,primary,labels:MAX*D,diagnosticLabels:DIAG*8*D})
 }
 return {schema:"KCCL-12/development-v1",start,end,config:{D,MAX,CAP,MAXR,Q,DIAG,PH},checks,rows}
}
if(typeof process!=="undefined")console.log(JSON.stringify(run(Number(process.argv[2]??0),Number(process.argv[3]??64))));
