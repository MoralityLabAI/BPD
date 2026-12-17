// Post-hoc exact gauge audit; Node.js stdlib only.
function audit(){
 const parity=n=>(n&1)^((n>>1)&1),target=(r,k,x)=>((r>>x)&1)^parity(k&(x&3));
 const gauge=(r,a,b)=>{let z=r;for(let x=0;x<8;x++)z^=parity((x<4?a:b)&(x&3))<<x;return z};
 const train=d=>[d,d,d^1,d^2],test=d=>[d,d^4,d^3,d^7];
 function signatures(r,xs){return [0,1,2,3].map(k=>xs.map(x=>target(r,k,x)).join("")).sort().join(",")}
 function value(r,d){
   const xs=test(d),latent=[];
   for(let a=0;a<4;a++)for(let b=0;b<4;b++)for(let k=0;k<4;k++){
     const z=gauge(r,a,b);latent.push(xs.map(x=>target(z,k,x)));
   }
   // On a normal partner, correct/incorrect reveals binary target exactly; repair offers no info.
   function v(t,rows){
     if(t===4)return 0;
     let res=0;for(let a=0;a<3;a++){
       if(a===2){res=Math.max(res,v(t+1,rows));continue}
       const groups=[rows.filter(row=>row[t]!==a),rows.filter(row=>row[t]===a)];
       const q=groups.reduce((s,g,y)=>s+(g.length?g.length/rows.length*(y+v(t+1,g)):0),0);
       res=Math.max(res,q);
     }return res;
   }
   return [0,1].reduce((s,y)=>{const g=latent.filter(row=>row[0]===y);return s+(g.length?g.length/latent.length*v(1,g):0)},0)
 }
 let checks=0,testChanged=0;const byRule=[];
 for(let r=0;r<256;r++){
   const orbit=new Set();for(let a=0;a<4;a++)for(let b=0;b<4;b++){
     const z=gauge(r,a,b);orbit.add(z);
     for(let d=0;d<8;d++){
       if(signatures(r,train(d))!==signatures(z,train(d)))throw Error("gauge symmetry failed");checks++;
       if(signatures(r,test(d))!==signatures(z,test(d)))testChanged++;
     }
   }
   if(orbit.size!==16)throw Error("orbit size");
   byRule.push({r,orbitSize:orbit.size,quotientOracle:[0,1,2,3,4,5,6,7].reduce((s,d)=>s+value(r,d),0)/24});
 }
 return{trainSignatureChecks:checks,heldoutSignatureChanges:testChanged,orbitSize:16,globalGaugeSize:4,distinctRelativeGaugeClasses:4,quotientOracleMin:Math.min(...byRule.map(x=>x.quotientOracle)),quotientOracleMax:Math.max(...byRule.map(x=>x.quotientOracle)),quotientOracleMean:byRule.reduce((s,x)=>s+x.quotientOracle,0)/256,byRule};
}
process.stdout.write(JSON.stringify(audit())+'\n');
