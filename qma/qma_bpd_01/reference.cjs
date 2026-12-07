// QMA-BPD-01. Node 18+, no dependencies.
function run(){
const gcd=(a,b)=>{a=a<0n?-a:a;b=b<0n?-b:b;while(b)[a,b]=[b,a%b];return a};
const Q=(a,b=1)=>{a=BigInt(a);b=BigInt(b);if(!b)throw Error("zero denominator");if(b<0n){a=-a;b=-b}const d=gcd(a,b);return [a/d,b/d]};
const add=(a,b)=>Q(a[0]*b[1]+b[0]*a[1],a[1]*b[1]),sub=(a,b)=>add(a,[-b[0],b[1]]),mul=(a,b)=>Q(a[0]*b[0],a[1]*b[1]),div=(a,b)=>Q(a[0]*b[1],a[1]*b[0]),le=(a,b)=>a[0]*b[1]<=b[0]*a[1],eq=(a,b)=>a[0]===b[0]&&a[1]===b[1],abs=a=>a[0]<0n?[-a[0],a[1]]:a;
const sum=a=>a.reduce(add,Q(0)),dot=(a,b)=>sum(a.map((x,i)=>mul(x,b[i]))),plus=(a,b)=>a.map((x,i)=>add(x,b[i])),minus=(a,b)=>a.map((x,i)=>sub(x,b[i])),scale=(a,k)=>a.map(x=>mul(x,k)),tr=A=>A[0].map((_,i)=>A.map(r=>r[i])),mv=(A,x)=>A.map(r=>dot(r,x)),energy=x=>sum(x.map(v=>dot(v,v))),basis=(n,j)=>Array.from({length:n},(_,i)=>Q(i===j?1:0)),zeros=n=>Array.from({length:n},()=>Q(0));
const forward=(A,z,T)=>{const x=[z];for(let t=0;t<T;t++)x.push(mv(A,x[t]));return x};
const adjoint=(A,x)=>{const g=[...x],At=tr(A);for(let t=x.length-2;t>=0;t--)g[t]=plus(x[t],mv(At,g[t+1]));return g};
const B=(A,x)=>x.map((v,t)=>t?minus(v,mv(A,x[t-1])):v),Bt=(A,x)=>x.map((v,t)=>t<x.length-1?minus(v,mv(tr(A),x[t+1])):v);
const checks={},check=(name,ok)=>{if(!ok)throw Error(name);checks[name]=(checks[name]||0)+1},same=(x,y)=>x.every((v,i)=>v.every((a,j)=>eq(a,y[i][j])));
const had=(i,j)=>{let k=i&j,p=0;while(k){p^=k&1;k>>=1}return p?-1:1};
let roots=0,yes=0,no=0,cyclicShort=0,cyclicPass=0;
for(const family of ["yes_spectral","no_spectral","no_nonnormal"]){
 for(let seed=0;seed<24;seed++){
  const n=seed%2?4:2,T=[4,8,12,16][Math.floor(seed/2)%4];
  const diag=Array.from({length:n},(_,i)=>Q(family==="yes_spectral"&&i===seed%n?12+(seed%3):1+((seed+i*3)%5),8));
  let A=Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>sum(diag.map((v,k)=>mul(v,Q(had(i,k)*had(j,k),n))))));
  if(family==="no_nonnormal")A=Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>Q(i===j?1+seed%2:i+1===j?(seed%3===0?-3:3):0,8)));
  const contract=family!=="yes_spectral";
  if(contract)check("certified_contraction",family==="no_nonnormal"?[A,tr(A)].every(M=>M.every(row=>le(sum(row.map(abs)),Q(5,8)))):diag.every(v=>le(v,Q(5,8))));
  const histories=Array.from({length:n},(_,j)=>forward(A,basis(n,j),T));let idx=0;for(let j=1;j<n;j++)if(le(energy(histories[idx]),energy(histories[j])))idx=j;
  const x=histories[idx],z=x[0],g=adjoint(A,x),S=energy(x),b=[z,...Array.from({length:T},()=>zeros(n))];
  check("forward_system",same(B(A,x),b));check("adjoint_system",same(Bt(A,g),x));check("gramian_scalar",eq(dot(z,g[0]),S));
  let direct=zeros(n);for(let t=0;t<=T;t++){let v=x[t];for(let k=0;k<t;k++)v=mv(tr(A),v);direct=plus(direct,v)}
  check("independent_gramian",same([direct],[g[0]]));
  const Kg=(v,s)=>{const p=dot(z,v[0]);return B(A,Bt(A,v)).map((w,t)=>t===0?minus(w,scale(z,div(p,s))):w)};
  if(!contract){
   yes++;check("yes_label",le(Q(2),S));check("exact_kernel",eq(energy(Kg(g,S)),Q(0)));
   const gamma=dot(z,x[T]);if(le(Q(2),gamma)){cyclicPass++;check("cyclic_closure",same([scale(z,div(dot(z,x[T]),gamma))],[z]))}else{cyclicShort++;const xx=forward(A,z,T+8),gg=dot(z,xx[T+8]);check("extended_cyclic_label",le(Q(2),gg));check("cyclic_closure",same([scale(z,div(dot(z,xx[T+8]),gg))],[z]))}
   check("wrong_label_nonzero",!eq(energy(Kg(g,add(S,Q(1,16)))),Q(0)));
  }else{
   no++;check("no_label_bound",le(S,Q(9,5)));check("no_kernel_residual_on_adjoint",le(mul(Q(1,8100),energy(g)),energy(Kg(g,Q(2)))));
   const e=x.map((v,t)=>v.map((_,i)=>Q(((t+3*i+seed)%7)-3,16))),gh=g.map((v,t)=>plus(v,e[t])),r=Bt(A,gh).map((v,t)=>minus(v,x[t]));
   check("adjoint_residual_bound",le(energy(e),mul(Q(9),energy(r))));
  }
  const D=Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>Q(((seed+i*3+j*5)%9)-4,16))),dz=Array.from({length:n},(_,i)=>Q(((seed+i)%5)-2,8)),dx=[dz];for(let t=0;t<T;t++)dx.push(plus(mv(A,dx[t]),mv(D,x[t])));
  const jvp=sum(x.map((v,t)=>dot(v,dx[t]))),vjp=add(dot(g[0],dz),sum(x.slice(0,-1).map((v,t)=>dot(g[t+1],mv(D,v)))));
  check("directional_derivative_exact",eq(jvp,vjp));roots++;
 }
}
return {experiment:"QMA-BPD-01",arithmetic:"exact BigInt rational",roots,yes,no,cyclicPass,cyclicShort,checks,total_checks:Object.values(checks).reduce((a,b)=>a+b,0),scope:"finite real dyadic matrices; no quantum circuit or learned model execution"};
}
console.log(JSON.stringify(run(),null,2));
