"use strict";
function buildKernel(){
  const abs=n=>n<0n?-n:n;
  function gcd(a,b){a=abs(a);b=abs(b);while(b)[a,b]=[b,a%b];return a}
  function Q(n,d=1n){n=BigInt(n);d=BigInt(d);if(!d)throw Error("zero denominator");if(d<0n){n=-n;d=-d}let g=gcd(n,d);return [n/g,d/g]}
  const q=x=>Array.isArray(x)?Q(...x):Q(x), z=()=>Q(0), one=()=>Q(1), add=(a,b)=>Q(a[0]*b[1]+b[0]*a[1],a[1]*b[1]), neg=a=>Q(-a[0],a[1]), sub=(a,b)=>add(a,neg(b)), mul=(a,b)=>Q(a[0]*b[0],a[1]*b[1]), div=(a,b)=>Q(a[0]*b[1],a[1]*b[0]), ab=a=>Q(abs(a[0]),a[1]), cmp=(a,b)=>{let t=a[0]*b[1]-b[0]*a[1];return t<0n?-1:t>0n?1:0}, sum=a=>a.reduce(add,z()), dot=(a,b)=>sum(a.map((x,i)=>mul(x,b[i]))), fmt=a=>a[1]===1n?String(a[0]):a.join("/");
  const range=n=>Array.from({length:n},(_,i)=>i);
  function inverse(A){
    let k=A.length, X=A.map((row,i)=>[...row,...range(k).map(j=>Q(+(i===j)))]);
    for(let j=0;j<k;j++){
      let p=X.findIndex((row,i)=>i>=j&&row[j][0]!==0n);
      if(p<0)throw Error("singular probe design");
      [X[j],X[p]]=[X[p],X[j]];
      const v=X[j][j];X[j]=X[j].map(x=>div(x,v));
      for(let i=0;i<k;i++)if(i!==j){const v=X[i][j];X[i]=X[i].map((x,h)=>sub(x,mul(v,X[j][h])))}
    }
    return X.map(row=>row.slice(k));
  }
  function model(D,S,eps,rho){
    let d=D.length,k=S.length;
    if(!d||!k||D.some(row=>row.length!==k)||eps.length!==k||rho.length!==d||new Set(S).size!==k||S.some(i=>!Number.isInteger(i)||i<0||i>=d))throw Error("invalid design");
    D=D.map(row=>row.map(q));eps=eps.map(q);rho=rho.map(q);
    if([...eps,...rho].some(a=>a[0]<0n))throw Error("negative uncertainty");
    let B=inverse(S.map(i=>D[i])),T=D.map(row=>range(k).map(j=>dot(row,B.map(a=>a[j]))));
    return {D,S:[...S],eps,rho,T,B,d,k};
  }
  function center(m,y){if(y.length!==m.k)throw Error("bad observations");y=y.map(q);return m.T.map(row=>dot(row,y))}
  function support(m,w){
    if(w.length!==m.d)throw Error("bad query");
    w=w.map(q);
    const t=range(m.k).map(j=>dot(w,m.T.map(a=>a[j])));
    const u=w.slice();m.S.forEach((i,j)=>u[i]=sub(u[i],t[j]));
    let radius=add(dot(t.map(ab),m.eps),dot(u.map(ab),m.rho));
    let split=add(dot(t.map(ab),m.eps.map((e,j)=>add(e,m.rho[m.S[j]]))),dot(w.map(ab),m.rho));
    return {t,u,radius,split};
  }
  function dyadic(n,e){if(!Number.isSafeInteger(e)||Math.abs(e)>256)throw Error("invalid exponent");return e>=0?Q(BigInt(n)<<BigInt(e)):Q(n,1n<<BigInt(-e))}
  function certify(m,w,N,e,bq,bc){
    if(w.length!==m.d||N.length!==m.d)throw Error("bad query or decoded vector");
    w=w.map(q);bq=q(bq);bc=q(bc);if(bq[0]<0n||bc[0]<0n)throw Error("negative storage bound");
    let pred=dot(w,N.map(n=>dyadic(n,e))), radius=support(m,w).radius, margin=sub(ab(pred),radius), b=add(bq,bc);
    let norm2=dot(w,w), threshold=mul(mul(b,b),norm2);
    return {pred,radius,margin,certified:margin[0]>0n&&cmp(mul(margin,margin),threshold)>0,sign:pred[0]>=0n};
  }
  function squaredError(a,b){if(a.length!==b.length)throw Error("dimension mismatch");return sum(a.map((x,i)=>{let t=sub(q(x),q(b[i]));return mul(t,t)}))}
  function checkBound(a,b,r){r=q(r);return r[0]>=0n&&cmp(squaredError(a,b),mul(r,r))<=0}
  return {Q,q,z,one,add,sub,mul,div,ab,neg,cmp,sum,dot,fmt,range,inverse,model,center,support,dyadic,certify,squaredError,checkBound};
}

function finiteTests(K){
  const {Q,q,add,sub,mul,neg,cmp,dot,fmt,range,model,center,support,certify,checkBound}=K;
  let assertions=0, cornerChecks=0, supportCases=0, tightImprovement=0, certifiedCases=0, certifiedCornerChecks=0;
  function check(x,msg){if(!x)throw Error(msg);assertions++}
  function eq(a,b,msg){check(cmp(a,b)===0,msg)}
  function corners(n){return range(2**n).map(bits=>range(n).map(i=>(bits>>i)&1?1:-1))}
  function queries(d){return range(3**d).map(n=>range(d).map(i=>Math.floor(n/3**i)%3-1))}
  function worlds(m,y){
    return corners(m.d+m.k).map(v=>{
      let r=m.rho.map((a,i)=>mul(a,Q(v[i]))), eta=m.eps.map((a,j)=>mul(a,Q(v[m.d+j])));
      let h=y.map((a,j)=>sub(sub(q(a),r[m.S[j]]),eta[j]));
      let c=m.B.map(row=>dot(row,h));
      let truth=m.D.map((row,i)=>add(dot(row,c),r[i]));
      m.S.forEach((i,j)=>eq(add(truth[i],eta[j]),q(y[j]),"observation identity"));
      return truth;
    });
  }
  const cases=[
    {D:[[2,1],[1,2],[1,-1],[3,0]],S:[0,1],eps:[1,2],rho:[2,1,3,1],y:[7,-4]},
    {D:[[1,2],[3,-1],[2,0],[-1,3]],S:[2,0],eps:[0,[1,2]],rho:[[1,2],2,1,[3,2]],y:[5,7]},
    {D:[[1,0],[0,1],[2,-1],[1,1]],S:[0,1],eps:[0,0],rho:[1,2,2,1],y:[24,-18]}
  ];
  for(let a of cases){
    let m=model(a.D,a.S,a.eps,a.rho),c=center(m,a.y),W=worlds(m,a.y);
    const N=c.map(v=>{let x=mul(v,Q(2));return x[0]/x[1]}), first=N.map(n=>K.dyadic(n,-1)), second=N.map((n,i)=>n+BigInt(i===0?1:0)), stored=second.map(n=>K.dyadic(n,-1));
    check(checkBound(c,first,Q(1)),"quantization bound");
    check(checkBound(first,stored,Q(1,2)),"consolidation bound");
    check(!checkBound(first,stored,Q(0)),"reject false consolidation");
    for(let w of queries(m.d)){
      w=w.map(q);let s=support(m,w),v=dot(w,c),lo=null,hi=null;supportCases++;
      check(cmp(s.radius,s.split)<=0,"tight versus split");
      if(cmp(s.radius,s.split)<0)tightImprovement++;
      let cert=certify(m,w,second,-1,Q(1),Q(1,2));
      if(cert.certified)certifiedCases++;
      for(let truth of W){
        let d=sub(dot(w,truth),v);
        if(lo===null||cmp(d,lo)<0)lo=d;if(hi===null||cmp(d,hi)>0)hi=d;
        check(cmp(K.ab(d),s.radius)<=0,"support soundness");cornerChecks++;
        if(cert.certified){check((dot(w,truth)[0]>=0n)===cert.sign,"stored sign");certifiedCornerChecks++}
      }
      eq(lo,neg(s.radius),"lower endpoint attained");eq(hi,s.radius,"upper endpoint attained");
    }
    for(let j=0;j<m.k;j++){let w=range(m.d).map(i=>+(i===m.S[j]));eq(support(m,w).radius,m.eps[j],"observed coordinate cancels residual")}
  }
  let rejected=0;
  for(let f of [
    ()=>model([[1,2],[2,4]],[0,1],[0,0],[0,0]),
    ()=>model([[1],[2]],[0],[-1],[0,0]),
    ()=>model([[1,0],[0,1]],[0,0],[0,0],[0,0]),
    ()=>model([[1],[2]],[2],[0],[0,0]),
    ()=>certify(model([[1]],[0],[0],[0]),[1],[0],0,0,0)
  ].slice(0,4)){try{f()}catch(e){rejected++}}
  check(rejected===4,"invalid design rejection");
  let m=model([[1],[2]],[0],[1],[3,4]);
  check(!certify(m,[1,0],[1,0],0,0,0).certified,"strict boundary");
  check(!certify(m,[0,0],[1,0],0,0,0).certified,"zero query conservative");
  let w=[1,0], s=support(m,w);
  eq(s.radius,Q(1),"observed radius");eq(s.split,Q(7),"naive split");
  return {schema:"KCCL-13/exact-finite-v1",engine:"V8 Code Mode JavaScript",assertions,supportCases,cornerChecks,tightImprovement,certifiedCases,certifiedCornerChecks,invalidDesignsRejected:rejected,example:{exact:fmt(s.radius),split:fmt(s.split)},status:"PASS",independentDevelopmentWorlds:0,confirmation:"NOT_RUN"};
}

if(typeof module!=="undefined"){module.exports={buildKernel,finiteTests};if(require.main===module)console.log(JSON.stringify(finiteTests(buildKernel()),null,2));}
