import fs from 'node:fs';
function auditInvariant(data){
  const check=(b,m)=>{if(!b)throw Error(m)},M=1000000n,ints=a=>a.map(BigInt),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0n),matvec=(A,x)=>A.map(r=>dot(r,x)),rowmul=(q,A)=>A[0].map((_,j)=>dot(q,A.map(r=>r[j]))),eq=(a,b)=>a.length===b.length&&a.every((x,i)=>x===b[i]),cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
  const round=(n,d)=>(2n*n+d)/(2n*d);
  const transition=(q,o,p)=>{const a=round(q[2*o]*(M-p)+q[2*o+1]*p,M);return round(3n*a*a*M-2n*a*a*a,M*M)};
  const expected=[0,1,0,1,1,0,0,0,0,0];
  check(data.schema==="catloop.invariant.pilot.v1","receipt schema");
  const margins=[];
  for(const r of data.results.filter(r=>r.arm==="restored")){
    check(eq(r.table,expected)&&r.counts.length===10&&r.counts.every((c,i)=>c[expected[i]]>c[1-expected[i]]),"inferred table coverage");
    const q=ints(r.endpoints);check(q.length===10&&q.every(v=>v>=0n&&v<=M),"endpoint range");
    let minimum=M;
    for(let i=0;i<10;i++){
      const o=i>>1,b=i%2,d=expected[i],I=b?[3n*M/4n,M]:[0n,M/4n],J=d?[3n*M/4n,M]:[0n,M/4n];
      const a=transition(q,o,I[0]),z=transition(q,o,I[1]),lo=a<z?a:z,hi=a>z?a:z;
      check(lo>=J[0]&&hi<=J[1],"invariant interval failed");
      const s1=lo-J[0],s2=J[1]-hi;for(const s of [s1,s2])if(s<minimum)minimum=s;
      const cell=r.marginCertificate.cells[i];check(cell.lo===Number(lo)&&cell.hi===Number(hi),"receipt cell mismatch");
    }
    check(Number(minimum)===r.marginCertificate.minSlack,"margin slack mismatch");margins.push({seed:r.seed,minimumSlack:Number(minimum)});
  }
  check(margins.length===8&&new Set(margins.map(x=>x.seed)).size===8,"margin coverage");
  const roots=[];
  for(const f of data.quotient){
    const ops=f.operators.map(o=>({A:o.A.map(ints),b:ints(o.b),k:BigInt(o.k),offset:BigInt(o.offset)}));
    const q=ints(f.readout);check(q.length===3&&q.some(x=>x!==0n),"zero readout");
    const reset=ops[3].A,cols=reset[0].map((_,j)=>reset.map(r=>r[j]));
    let nonzeroMinor=false;for(let i=0;i<3;i++)for(let j=i+1;j<3;j++)if(cross(cols[i],cols[j]).some(x=>x!==0n))nonzeroMinor=true;
    check(nonzeroMinor&&rowmul(q,reset).every(v=>v===0n),"reset left nullspace rank");
    for(const o of ops)check(eq(rowmul(q,o.A),q.map(x=>x*o.k))&&dot(q,o.b)===o.offset,"commutation failed");
    const a=q.findIndex(x=>x!==0n),b=(a+1)%3,v=[0n,0n,0n];v[a]=-q[b];v[b]=q[a];check(dot(q,v)===0n&&v.some(x=>x!==0n),"fiber donor");
    const k=v.findIndex(x=>x!==0n);
    const clean=ops[0].A.map(r=>r.slice()),corrupt=clean.map(r=>r.slice());corrupt[a][k]+=1n;
    const cleanDelta=dot(q,matvec(clean,v)),badDelta=dot(q,matvec(corrupt,v));
    check(cleanDelta===0n&&badDelta!==0n,"fiber counterexample");
    // Same pair, same physical displacement, intact vs deliberately corrupted
    // transition. Constructed algebraic control; no native causal claim.
    roots.push({root:f.root,readout:q.map(String),fiberDisplacement:v.map(String),doseSquared:String(dot(v,v)),cleanSuccessorGap:String(cleanDelta),corruptedSuccessorGap:String(badDelta),predictorMinimaxError:{numerator:String(badDelta<0n?-badDelta:badDelta),denominator:"2"}});
  }
  check(roots.length===16&&new Set(roots.map(x=>x.root)).size===16,"quotient coverage");
  return {schema:"bpd.catloop.invariant_audit.v1",evidenceClass:"exact_constructed_algebra",marginCertificates:margins,quotientRoots:roots,verifiedMarginModels:8,verifiedQuotients:16,verifiedMatchedFiberCounterexamples:16,modelCalls:0,nativeModelRuns:0,confirmationAccessed:false};
}
if(process.argv.length!==3)throw Error('usage: node audit.mjs /path/to/invariant_summary.json');
console.log(JSON.stringify(auditInvariant(JSON.parse(fs.readFileSync(process.argv[2],'utf8'))),null,2));
