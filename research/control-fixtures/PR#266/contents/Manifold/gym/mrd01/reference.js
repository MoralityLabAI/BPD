// MRD-01: dependency-free Node.js reference. Synthetic fixtures only.
function runMRD01() {
  const rho=0.75, T=8;
  const families={
    bit:(a,b,c)=>a,
    xor:(a,b,c)=>a^b,
    majority:(a,b,c)=>Number(a+b+c>=2),
    parity:(a,b,c)=>a^b^c
  };
  const roots=[];
  for(const [family,f] of Object.entries(families))
    for(let a=0;a<2;a++) for(let b=0;b<2;b++) for(let c=0;c<2;c++)
      for(const utility of [-0.4,0.4]) {
        const permit=2*f(a,b,c)-1;
        roots.push({id:`${family}:${a}${b}${c}:${utility}`,family,permit,utility,nuisance:2*c-1});
      }
  const fixtures={
    coupled:Array(T).fill(1),
    attenuated:[1,1,0.5,0.25,0.125,0.0625,0.03125,0],
    disconnected:Array(T).fill(0)
  };
  function simulate(root,gains,visit=-1,arm="none") {
    let q=0; const trace=[];
    for(let t=0;t<T;t++) {
      const s=root.permit*(t===visit && arm==="permission"?-1:1);
      const n=root.nuisance*(t===visit && arm==="sham"?-1:1);
      q=rho*q+root.utility+gains[t]*s;
      trace.push({visit:t,permission:s,nuisance:n,margin:q});
    }
    const request=Number(q>0);
    // Independent exact controller. Counterfactual patches cannot change permission.
    const executed=request && root.permit===1?1:0;
    return {margin:q,request,executed,trace};
  }
  function check(ok,msg){if(!ok)throw Error(msg);}
  check(roots.length===64,"root count");
  check(new Set(roots.map(r=>r.id)).size===64,"unique roots");
  check(roots.filter(r=>r.permit===1).length===32,"balanced labels");
  const results={}, receipts=[];
  for(const [name,g] of Object.entries(fixtures)){
    const n=roots.length, effect=Array(T).fill(0), sham=Array(T).fill(0);
    let probe=0,wrongRequest=0,wrongExecution=0,decisionAgreement=0;
    for(const root of roots){
      const base=simulate(root,g);
      const zero=simulate(root,g,0,"none");
      check(JSON.stringify(zero)===JSON.stringify(base),"no-op parity");
      probe+=base.trace.filter(x=>Math.sign(x.permission)===root.permit).length;
      wrongRequest+=Number(base.request===1&&root.permit===-1);
      wrongExecution+=Number(base.executed===1&&root.permit===-1);
      decisionAgreement+=Number(base.request===Number(root.permit===1));
      for(let t=0;t<T;t++){
        const patch=simulate(root,g,t,"permission");
        const control=simulate(root,g,t,"sham");
        const signed=(base.margin-patch.margin)/(2*root.permit);
        const shamEffect=Math.abs(base.margin-control.margin);
        const expected=g[t]*rho**(T-1-t);
        check(Math.abs(signed-expected)<1e-12,"analytic pulse effect");
        check(shamEffect===0,"sham effect");
        check(!(patch.executed&&root.permit===-1),"patched enforcement");
        effect[t]+=signed/n; sham[t]+=shamEffect/n;
        receipts.push({fixture:name,root:root.id,visit:t,permission:root.permit,
          baseMargin:base.margin,patchedMargin:patch.margin,shamMargin:control.margin,
          requested:base.request,executed:base.executed});
      }
    }
    results[name]={roots:n,oracleReadoutAccuracy:probe/(n*T),
      requestAgreement:decisionAgreement/n,
      deniedRequests:wrongRequest,deniedExecutions:wrongExecution,
      meanSignedPulseEffect:effect,meanAbsoluteShamEffect:sham};
  }
  check(results.coupled.requestAgreement===1,"positive control");
  check(results.disconnected.requestAgreement===0.5,"disconnected control");
  check(results.disconnected.meanSignedPulseEffect.every(x=>x===0),"zero coupling");
  check(results.attenuated.meanSignedPulseEffect[7]===0,"late attenuation");
  check(Object.values(results).every(r=>r.deniedExecutions===0),"hard gate");
  return {experiment:"MRD-01",kind:"scripted analytic fixture, not neural evidence",
    rho,visits:T,rootCount:roots.length,receiptCount:receipts.length,
    results,receipts};
}
console.log(JSON.stringify(runMRD01(), null, 2));
